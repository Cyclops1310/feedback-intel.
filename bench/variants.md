# Benchmark variants

Every variant runs the **same FastAPI app**, the same tokenizer, the same post-processing and the same k6 script
(`bench/k6_analyze.js`). Only the model runtime and the batching switch change.

| Variant | How it is started | What changes |
|---|---|---|
| PyTorch, batching off | `uvicorn bench.torch_app:app` | `TorchEngine` overrides only `_forward()` with the fp32 PyTorch checkpoint. Lives in `bench/` because serving must never import torch. |
| ONNX fp32, batching off | `MODEL_FILE=model.onnx BATCHING_ENABLED=false uvicorn api.main:app` | ONNX Runtime, `ORT_ENABLE_ALL`, fp32 weights |
| ONNX int8, batching off | `MODEL_FILE=model.int8.onnx BATCHING_ENABLED=false ...` | dynamic int8 quantized weights |
| ONNX int8, batching on, pad-to-longest | `BATCHING_ENABLED=true BUCKET_RATIO=0 ...` | naive dynamic batching: the whole batch is padded to its longest text |
| ONNX int8, batching on, length-bucketed | `BATCHING_ENABLED=true BUCKET_RATIO=1.5 MAX_BATCH=32 MAX_WAIT_MS=5 ...` | the production configuration: each batch is split into similar-length groups |

Why bucketing matters: request length is very skewed (median ~19 tokens, p90 ~87). A batch of 32 random texts
gets padded to the longest one, and attention cost grows faster than linearly with length. On the dev laptop that
made pad-to-longest batch-32 cost ~4x more per text than batch-1 (engine-level timing).

With batching off, each request still goes through a single-thread executor (`DirectRunner`). So concurrent
requests queue for the engine one at a time, and the comparison isolates the effect of *coalescing*, not of
thread-level parallelism.

Re-run everything:

```
python -m bench.run_benchmark --duration 30s --vus 32 --threads 6
python -m bench.worker_throughput --rows 100000 --jobs 4 --workers 1 3
```
