"""Multi-task fine-tune with masked loss, weighted task sampling and early stopping on val macro-F1."""
import argparse
import json
import math
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from training.common import CHECKPOINTS, SEED, load_split, topic_matrix, topics
from training.metrics import sentiment_metrics, topic_metrics
from training.model import MultiTaskModel, multitask_loss


class FeedbackDataset(Dataset):
    def __init__(self, df):
        self.text = df["text"].tolist()
        self.topics = topic_matrix(df)
        self.has_topic = df["has_topic"].to_numpy(np.float32)
        self.sent = df["sentiment"].to_numpy(np.int64)
        self.has_sent = df["has_sentiment"].to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, i):
        return self.text[i], self.topics[i], self.has_topic[i], self.sent[i], self.has_sent[i]


class BucketedWeightedSampler(Sampler[list[int]]):
    """Weighted draws (task balancing), then length-bucketed batches.

    Draw an epoch of indices with the task weights, cut it into pools of 50 batches,
    sort each pool by length and slice it into batches. Padding waste drops a lot
    (reviews/intents are short, tickets are long), which matters on CPU.
    """

    def __init__(self, weights: np.ndarray, lengths: np.ndarray, batch_size: int, seed: int, pool: int = 50):
        self.p = weights / weights.sum()
        self.lengths, self.bs, self.pool = lengths, batch_size, pool
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return math.ceil(len(self.p) / self.bs)

    def __iter__(self):
        draws = self.rng.choice(len(self.p), size=len(self.p), replace=True, p=self.p)
        batches = []
        step = self.bs * self.pool
        for s in range(0, len(draws), step):
            chunk = draws[s:s + step]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            batches += [chunk[i:i + self.bs].tolist() for i in range(0, len(chunk), self.bs)]
        self.rng.shuffle(batches)
        return iter(batches)


def make_collate(tokenizer, max_len: int):
    def collate(batch):
        text, top, ht, sent, hs = zip(*batch)
        # Pad to the longest item in the batch (same policy as serving).
        enc = tokenizer(list(text), truncation=True, max_length=max_len, padding="longest", return_tensors="pt")
        return (enc["input_ids"], enc["attention_mask"], torch.tensor(np.stack(top)), torch.tensor(ht),
                torch.tensor(sent), torch.tensor(hs))
    return collate


@torch.no_grad()
def predict_texts(model, tokenizer, texts: list[str], max_len: int, batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Probabilities in input order; runs length-sorted to minimise padding."""
    was_training = model.training
    model.eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    tp = np.zeros((len(texts), model.topic_head.out_features), np.float32)
    sp = np.zeros((len(texts), 3), np.float32)
    for s in range(0, len(texts), batch_size):
        idx = order[s:s + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=max_len, padding="longest",
                        return_tensors="pt")
        tl, sl = model(enc["input_ids"], enc["attention_mask"])
        tp[idx] = torch.sigmoid(tl).numpy()
        sp[idx] = torch.softmax(sl, -1).numpy()
    model.train(was_training)
    return tp, sp


def evaluate_val(model, tokenizer, ds: FeedbackDataset, names: list[str], max_len: int) -> dict:
    tp, sp = predict_texts(model, tokenizer, ds.text, max_len)
    t, s = ds.has_topic == 1, ds.has_sent == 1
    tm = topic_metrics(tp[t], ds.topics[t], names, {n: 0.5 for n in names})
    sm = sentiment_metrics(sp[s], ds.sent[s])
    return {"topic_macro_f1": tm["macro_f1"], "topic_micro_f1": tm["micro_f1"], "sentiment_macro_f1": sm["macro_f1"],
            "score": (tm["macro_f1"] + sm["macro_f1"]) / 2}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="nreimers/MiniLM-L6-H384-uncased")
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1.0, help="weight of the sentiment loss")
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--patience", type=int, default=4, help="evals without improvement before stopping")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = no cap")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    if args.threads:
        torch.set_num_threads(args.threads)
    names = topics()
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    collate = make_collate(tok, args.max_len)

    tr_df, va_df = load_split("train"), load_split("val")
    tr, va = FeedbackDataset(tr_df), FeedbackDataset(va_df)

    # Weighted sampling: each task gets half the draws regardless of dataset sizes.
    n_t, n_s = tr.has_topic.sum(), tr.has_sent.sum()
    weights = np.where(tr.has_topic == 1, 0.5 / n_t, 0.5 / n_s)
    lengths = tr_df["text"].str.len().to_numpy()
    sampler = BucketedWeightedSampler(weights, lengths, args.batch_size, SEED)
    train_loader = DataLoader(tr, batch_sampler=sampler, collate_fn=collate)

    model = MultiTaskModel(args.base_model, len(names))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * math.ceil(len(tr) / args.batch_size)
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

    CHECKPOINTS.mkdir(exist_ok=True)
    best, bad, step, history = -1.0, 0, 0, []
    t0 = time.time()
    model.train()
    done = False
    for epoch in range(args.epochs):
        for ids, mask, ty, ht, sy, hs in train_loader:
            tl, sl = model(ids, mask)
            loss = multitask_loss(tl, sl, ty, sy, ht, hs, args.lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if step % args.eval_every == 0 or step == total:
                m = evaluate_val(model, tok, va, names, args.max_len) | {"step": step, "elapsed_s": round(time.time() - t0)}
                history.append(m)
                print("VAL", json.dumps(m), flush=True)
                if m["score"] > best:
                    best, bad = m["score"], 0
                    torch.save(model.state_dict(), CHECKPOINTS / "best.pt")
                else:
                    bad += 1
                    if bad >= args.patience:
                        print("early stopping"); done = True
            if done or step >= total:
                done = True
                break
        if done:
            break

    tok.save_pretrained(CHECKPOINTS / "tokenizer")
    meta = {"base_model": args.base_model, "topics": names, "max_len": args.max_len, "args": vars(args),
            "best_val_score": best, "history": history, "train_seconds": round(time.time() - t0)}
    (CHECKPOINTS / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"best val score {best:.4f}")


if __name__ == "__main__":
    main()
