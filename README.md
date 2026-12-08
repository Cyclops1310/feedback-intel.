# Feedback Intelligence API

Takes raw customer feedback (reviews, support tickets) and returns:

- **topics**: multi-label, from `billing`, `delivery`, `app_bug`, `account`, `product_quality`, `support_experience`
- **sentiment**: `negative` / `neutral` / `positive`, with a probability for each
- **urgency**: a 0–1 triage score. **This is a hand-written heuristic, not a learned output** (see [Urgency](#urgency)).

The model is a MiniLM-L6 encoder that we fine-tune ourselves with two heads. It is exported to ONNX, quantized to
int8, and served by FastAPI with dynamic batching. Large CSVs go through a Redis Streams queue to separate worker
processes. No external LLM is called anywhere.

All numbers below are copied from `reports/` by `python scripts/update_readme.py`. Each report is produced by a
script in this repo, listed next to it.

---

## Architecture

```
OFFLINE  training/   prepare -> baseline -> train -> evaluate -> export_onnx -> quantize
                                                                                     |
                                          artifacts/ (model.int8.onnx, tokenizer.json, labels.json, model_card.json)
                                                                                     |
ONLINE   client -> FastAPI ── POST /v1/analyze ──> Batcher (asyncio queue) ──> InferenceEngine (ONNX, thread)
                          ├── POST /v1/jobs (CSV) ──> /data/uploads + XADD jobs ──> Redis ──> worker (XREADGROUP)
                          ├── GET  /v1/jobs/{id}[/results]                               └─> same InferenceEngine,
                          └── /healthz /readyz /metrics                                       writes results.jsonl
```

- `core/inference.py`: `InferenceEngine` is synchronous and has no framework imports. It is shared by the API and the
  worker, and each process loads its own ONNX session. It splits each batch into **groups of similar token length**
  and pads each group to its own longest text (never to 128). Then it applies sigmoid/softmax in numpy, per-topic
  thresholds, and urgency.
- `api/batcher.py`: waits for the first request, then collects until `MAX_BATCH` (32) items or `MAX_WAIT_MS` (5 ms),
  runs the batch in a 1-thread executor, and resolves each request's future. Backpressure: if `MAX_QUEUE` would be
  exceeded, the request gets `503` + `Retry-After`. On shutdown a sentinel goes into the queue, so everything
  accepted before it is still answered.
- `worker/main.py`: Redis Streams consumer group (at-least-once delivery). It streams the CSV in `WORKER_BATCH`
  chunks and never loads the whole file. On a crash, `XAUTOCLAIM` hands the job to another worker, which truncates
  the results file and redoes the job from scratch (idempotent). A running job periodically re-claims its own
  message (a heartbeat), so a slow job is not stolen. Bad input → `failed` + ACK, with no infinite retry. A Redis
  error is *not* bad input: the job stays un-ACKed and is retried, and the worker reconnects with backoff instead
  of exiting. (The first 100k-row benchmark caught this: redis-py's default 5 s socket timeout equals the
  `XREADGROUP` block time, which killed idle workers and failed jobs under load.)
- **Serving never imports torch.** `tests/test_no_torch.py` enforces this, and `scripts/check_image.py` checks the
  image.

<!-- IMAGE:START -->
- serving image `feedback-intel:latest`: **485 MB** (python:3.12-slim base, int8 model included)
- `torch` / `transformers` installed in image: no (checked by `scripts/check_image.py`)
- Python distributions installed: 34
<!-- IMAGE:END -->

## Model

**One shared encoder with two heads.** MiniLM-L6-H384 → mean-pool → `Linear→sigmoid` (6 topics) and
`Linear→softmax` (3 sentiments).

**Data.** No public dataset has both kinds of label, so each example carries one label type plus mask flags, and
the loss is `mask_t·BCE(topic) + λ·mask_s·CE(sentiment)`. Weighted sampling gives each task half the draws.
Mapping: [`training/label_map.yaml`](training/label_map.yaml).

| Source | Labels | Notes |
|---|---|---|
| [bitext customer-support](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) | intent → topic | short, templated, single-intent: the **easy** source |
| [customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) (EN) | tags + queue → topics (multi-label) | long, noisy, often multi-topic: the **hard** source |
| [amazon_reviews_multi_en](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) | 1–2★ neg, 3★ neutral, 4–5★ pos | 8k per star rating |

Text is deduplicated across all sources *before* splitting, then split 80/10/10, stratified. Per-topic thresholds
are tuned on val and stored in `labels.json`. The baseline gets the same threshold tuning, so the comparison is fair.

<!-- CARD:START -->
- version: `minilm-mt-2026.12.0-int8`
- base model: `nreimers/MiniLM-L6-H384-uncased`
- model files: `model.onnx` 86.2 MB, `model.int8.onnx` 21.8 MB
- ONNX vs PyTorch parity: max abs diff 3.0e-06
- training wall-clock time: 178 min on a laptop CPU (includes periods where the laptop slept)
<!-- CARD:END -->

## Evaluation (test set)

Full report: [`reports/eval.md`](reports/eval.md) (per-class P/R/F1, confusion matrices, thresholds).

<!-- EVAL:START -->
| Model | Topic macro-F1 | Topic micro-F1 | Sentiment macro-F1 | Sentiment acc |
|---|---|---|---|---|
| TF-IDF + LR | 0.9260 | 0.9451 | 0.6468 | 0.7268 |
| Fine-tuned MiniLM (PyTorch fp32) | 0.9096 | 0.9356 | 0.6994 | 0.7516 |
| ONNX fp32 | 0.9096 | 0.9356 | 0.6994 | 0.7516 |
| ONNX int8 | 0.9081 | 0.9350 | 0.6938 | 0.7451 |
<!-- EVAL:END -->

**Reading this table honestly:**
- **Sentiment: the fine-tuned model clearly beats the baseline**, mostly on the hard `neutral` class, where
  bag-of-words features can't express "good but…".
- **Topics: the TF-IDF baseline slightly wins.** Most topic data is templated bitext, where keywords give almost
  perfect separation for any model. On the messy `tickets` source, the two are close. The transformer is better on
  `account` and worse on `billing` and `product_quality`, the topic with the weakest labels.
- So for topics, the fine-tuned model's value is not a higher score on this test set. Its advantage is one shared
  model for both tasks, behind a single fast int8 serving path. A topic test set built from real, non-templated
  feedback would be the next thing to build.
- **ONNX fp32 matches PyTorch exactly, and int8 costs well under one F1 point** on every headline metric.

**By source.** The overall topic numbers are flattered by bitext's templated text. The `tickets` row is the honest
number for real-world, messy feedback:

<!-- EVAL_SOURCE:START -->
`bitext` is short, templated text (easy); `tickets` is long, noisy, multi-tag text (hard). Macro-F1 here averages only the topics that occur in that source.

| Source | TF-IDF + LR | Fine-tuned MiniLM (PyTorch fp32) | ONNX fp32 | ONNX int8 |
|---|---|---|---|---|
| bitext | 0.9960 | 0.9968 | 0.9968 | 0.9979 |
| tickets | 0.6308 | 0.6166 | 0.6166 | 0.6133 |

Per-class F1 on `tickets` only:

| Topic | support | TF-IDF + LR | Fine-tuned MiniLM (PyTorch fp32) | ONNX fp32 | ONNX int8 |
|---|---|---|---|---|---|
| billing | 234 | 0.8686 | 0.8299 | 0.8299 | 0.8392 |
| delivery | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| app_bug | 660 | 0.9299 | 0.9140 | 0.9140 | 0.9119 |
| account | 98 | 0.6358 | 0.6982 | 0.6982 | 0.6864 |
| product_quality | 213 | 0.7196 | 0.6410 | 0.6410 | 0.6291 |
<!-- EVAL_SOURCE:END -->

**int8 cost.** Dynamic int8 quantization makes the model file ~4× smaller and inference faster, at this cost:

<!-- EVAL_INT8:START -->
- topic macro-F1: -0.0015
- topic micro-F1: -0.0007
- sentiment macro-F1: -0.0056

- largest per-topic drop: `product_quality` (-0.0119 F1)
<!-- EVAL_INT8:END -->

### Known weaknesses (read before trusting the numbers)

- **`product_quality` labels are weak proxies.** They come from the tickets' `Hardware` tag and the
  "Returns and Exchanges" queue. No dataset here labels "the product is bad" directly, so expect low F1 and
  confusion with `delivery`.
- **`app_bug` only comes from tickets** (`Bug`/`Crash`/`Error` tags), which mostly describe B2B IT systems rather
  than consumer apps.
- **The ticket tags are noisy**, and unmapped tickets were dropped rather than used as negatives. The model has
  never seen a long, ticket-style message with no topic at all.
- **Neutral sentiment is the hardest class** (3★ reviews are often mixed), as the confusion matrix shows.
- **Domain shift.** Sentiment was learned from product reviews and topics from support messages. A support ticket's
  sentiment is never directly supervised.

## Serving performance

Re-run with `python -m bench.run_benchmark`. Variant definitions are in [`bench/variants.md`](bench/variants.md).

**How to read these numbers.** They come from a thin-and-light laptop (i5-1235U), not a server. Its sustained
speed swings by a large factor between runs (heat, power management, background apps), even on AC power with
sleep blocked. A run is rejected automatically if the machine sleeps or drops to battery. So **compare rows within
one table**: those variants ran back-to-back under the same conditions. Don't compare absolute numbers across
reruns. The ranking (int8 > fp32 > PyTorch; bucketed batching > no batching > naive batching) held in every run.

<!-- BENCH:START -->
- load: k6, 32 closed-loop virtual users, 30s per variant, 1 text per request, texts sampled from the test set (`bench/payload.json`)
- server: 1 uvicorn process, 6 intra-op threads, MAX_BATCH=32, MAX_WAIT_MS=5
- machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 12 logical CPUs, 8 GB RAM, Windows, on AC power; k6 runs on the same machine and competes for CPU
- RSS: peak resident memory of the server process during the run

| Variant | Batching | p50 ms | p95 ms | p99 ms | req/s | RSS MB | errors |
|---|---|---|---|---|---|---|---|
| PyTorch | off | 1313.6 | 1550.9 | 1604.8 | 24.0 | 616 | 0.00% |
| ONNX fp32 | off | 774.9 | 949.3 | 997.7 | 41.7 | 206 | 0.00% |
| ONNX int8 | off | 588.8 | 716.3 | 758.7 | 55.2 | 143 | 0.00% |
| ONNX int8 | on, pad-to-longest | 1080.5 | 1408.8 | 1631.5 | 30.5 | 220 | 0.00% |
| ONNX int8 | on, length-bucketed | 478.4 | 693.6 | 1715.3 | 66.5 | 177 | 0.00% |
<!-- BENCH:END -->

### Bulk worker throughput

Re-run with `python -m bench.worker_throughput`.

<!-- WORKER:START -->
- 100,000 rows of test-set text split into 4 CSV jobs, WORKER_BATCH=64, ONNX int8, Redis 7 in Docker
- the CPU budget is fixed at 12 threads, divided evenly between the workers
- machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 12 logical CPUs

| Workers | Threads/worker | Rows | Wall s | Rows/s |
|---|---|---|---|---|
| 1 | 12 | 100,000 | 861.0 | 116 |
| 3 | 4 | 100,000 | 633.1 | 158 |
<!-- WORKER:END -->

## Urgency

```
urgency = clamp( 0.5 · P(negative)
               + 0.3 · max_t( topic_weight[t] · P(t) )
               + 0.3 · keyword_hit ,  0, 1)
```

The weights, per-topic weights and keyword list are in [`core/urgency.yaml`](core/urgency.yaml). The score is
deterministic and explainable, and it is **not trained or validated against labelled urgency data**, because none
exists in these datasets. Treat it as a ranking aid for triage, not a calibrated probability.

## API

| Method | Path | |
|---|---|---|
| POST | `/v1/analyze` | `{"texts": [...]}`, 1–32 items, each ≤ 5,000 chars; results come back in input order |
| POST | `/v1/jobs` | multipart CSV (≤ `MAX_UPLOAD_MB`, needs a `text` column, optional `id`) → `202 {"job_id"}` |
| GET | `/v1/jobs/{id}` | `{status: queued\|running\|done\|failed, processed, total, error}` |
| GET | `/v1/jobs/{id}/results` | streamed JSONL (`409` until done) |
| GET | `/healthz`, `/readyz`, `/metrics` | liveness · model loaded + Redis ping · Prometheus |

```bash
curl -s localhost:8000/v1/analyze -H 'content-type: application/json' \
  -d '{"texts": ["I was charged twice and nobody answers my emails", "Arrived early, works great"]}'

curl -s -F file=@feedback.csv localhost:8000/v1/jobs          # -> {"job_id": "..."}
curl -s localhost:8000/v1/jobs/<job_id>
curl -s localhost:8000/v1/jobs/<job_id>/results > results.jsonl
```

Every response and every result line carries `model_version`.

## How to run

**Serve (Docker).** This needs `artifacts/` from training.

```bash
docker compose up --build                   # api :8000, worker, redis
docker compose up --scale worker=3          # horizontal scale-out of the bulk path
```

**Local dev**

```bash
pip install -r requirements-dev.txt
pytest                                      # engine mocked for API, fakeredis for worker, tiny real ONNX for inference
uvicorn api.main:app                        # needs REDIS_URL for /v1/jobs and /readyz
python -m worker.main
```

**Train → artifacts → reports** (CPU is fine, but slow)

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-train.txt
python -m training.prepare
python -m training.baseline
python -m training.train --threads 12
python -m training.evaluate --backend torch      # tunes thresholds -> artifacts/labels.json
python -m training.export_onnx                   # model.onnx + parity check (< 1e-4)
python -m training.quantize                      # model.int8.onnx + re-eval of both ONNX variants
python scripts/check_image.py
python -m bench.run_benchmark
python -m bench.worker_throughput
python scripts/update_readme.py
```

If you have an expired Hugging Face token saved locally, public downloads fail with 401. Set
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` for the training commands.

## Configuration

Environment variables, read by [`core/config.py`](core/config.py): `ARTIFACTS_DIR`, `MODEL_FILE=model.int8.onnx`,
`MAX_SEQ_LEN=128`, `ORT_THREADS`, `ORT_SPINNING=false`, `BUCKET_RATIO=1.5` (0 = off), `BATCHING_ENABLED=true`, `MAX_BATCH=32`, `MAX_WAIT_MS=5`, `MAX_QUEUE=1000`,
`WORKER_BATCH=64`, `REDIS_URL`, `DATA_DIR=/data`, `MAX_UPLOAD_MB=20`, `JOB_TTL_HOURS=24`, `CLAIM_IDLE_MS=60000`.

## Design notes

- **Mean-pooling, not [CLS].** MiniLM was not trained with a next-sentence objective, so its [CLS] vector is
  weak before fine-tuning.
- **Length-bucketed batches at serving time (`BUCKET_RATIO`).** The first benchmark run showed that naive dynamic
  batching *lowered* throughput. Feedback length is very skewed, so padding a batch of 32 to its longest text wasted
  most of the compute, and attention cost grows faster than linearly with length. The engine now sorts each batch by
  token length and splits it into groups whose lengths are within 1.5× (+8 tokens) of each other. The benchmark
  keeps both rows (`pad-to-longest` vs `length-bucketed`) so the effect stays visible. This also matters for the
  worker, whose 64-row chunks are random-length CSV rows.
- **On CPU, batching only pays off once it is bucketed.** ONNX Runtime already spreads a single short sequence
  across all threads, so batching has much less idle hardware to fill than on a GPU. Naive batching lost throughput
  to padding. Bucketed batching beats no batching, but only modestly (see the table). The gain comes from fewer
  engine calls and less per-call overhead under load.
- **ONNX Runtime thread spinning is off (`ORT_SPINNING=false`).** By default ORT's intra-op threads spin-wait
  between ops. On this hybrid laptop CPU (performance + efficiency cores, shared with Docker and a desktop
  session), the bulk worker spent most of its CPU spinning instead of computing. Measured by
  `python -m bench.ort_spinning`:

<!-- SPIN:START -->
- InferenceEngine (int8), batches of 64 test-set rows, 1280 rows per measurement
- machine: Intel64 Family 6 Model 154 Stepping 4, GenuineIntel, 12 logical CPUs

| intra-op threads | spinning | rows/s |
|---|---|---|
| 12 | on | 18 |
| 12 | off | 83 |
| 6 | on | 71 |
| 6 | off | 83 |
<!-- SPIN:END -->

  For the API's single-request calls, spinning made only a small difference in a separate A/B test on this
  laptop, within run-to-run noise. So one default (off) is used for both processes. On dedicated, homogeneous
  server cores, spinning can help, so it stays configurable.
- **One inference thread per process.** ONNX Runtime already parallelises inside a batch. Running two batches at
  once on the same cores only adds contention, so the batcher keeps a single in-flight batch and lets the queue grow.
- **Length-bucketed training batches** (`BucketedWeightedSampler`). On a laptop CPU, padding every batch to its
  longest ticket made each step ~3× slower.
- **Quantization pre-processing skips symbolic shape inference.** It fails on the `Min(512, seq)` position-id slice
  of the dynamic-sequence graph, and dynamic quantization doesn't need it.
- **Extra serving dependencies beyond the spec list:** `python-multipart` (required by FastAPI for file uploads) and
  `PyYAML` (to read `core/urgency.yaml`).
