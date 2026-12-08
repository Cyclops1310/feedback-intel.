"""Export the best checkpoint to ONNX (dynamic batch/seq axes) and verify parity with PyTorch."""
import argparse
import datetime as dt
import json
import shutil
import sys

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

from training.common import ARTIFACTS, CHECKPOINTS, load_split
from training.model import MultiTaskModel

PARITY_TOL = 1e-4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=f"minilm-mt-{dt.date.today():%Y.%m}.0-int8")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    meta = json.loads((CHECKPOINTS / "train_meta.json").read_text())
    model = MultiTaskModel(meta["base_model"], len(meta["topics"]))
    model.load_state_dict(torch.load(CHECKPOINTS / "best.pt", map_location="cpu"))
    model.eval()
    tok = AutoTokenizer.from_pretrained(CHECKPOINTS / "tokenizer")

    ARTIFACTS.mkdir(exist_ok=True)
    out = ARTIFACTS / "model.onnx"
    dummy = tok(["export example", "a slightly longer example sentence"], padding=True, return_tensors="pt")
    torch.onnx.export(
        model, (dummy["input_ids"], dummy["attention_mask"]), str(out),
        input_names=["input_ids", "attention_mask"], output_names=["topic_logits", "sentiment_logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "topic_logits": {0: "batch"}, "sentiment_logits": {0: "batch"}},
        opset_version=args.opset, dynamo=False,
    )

    # Parity on real, variable-length test texts (exercises the dynamic axes).
    texts = load_split("test").sample(64, random_state=0)["text"].tolist()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for i in range(0, len(texts), 16):
        enc = tok(texts[i:i + 16], truncation=True, max_length=meta["max_len"], padding="longest", return_tensors="pt")
        with torch.no_grad():
            pt = [x.numpy() for x in model(enc["input_ids"], enc["attention_mask"])]
        ox = sess.run(None, {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()})
        max_diff = max(max_diff, *(float(np.abs(a - b).max()) for a, b in zip(pt, ox)))
    print(f"parity: max |torch - onnx| = {max_diff:.2e} (tol {PARITY_TOL:.0e})")

    shutil.copy(CHECKPOINTS / "tokenizer" / "tokenizer.json", ARTIFACTS / "tokenizer.json")
    card = {
        "version": args.version,
        "base_model": meta["base_model"],
        "max_seq_len": meta["max_len"],
        "parity_max_abs_diff": max_diff,
        "train_seconds": meta["train_seconds"],
        "best_val": max(meta["history"], key=lambda h: h["score"]) if meta["history"] else None,
        "metrics": {},
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (ARTIFACTS / "model_card.json").write_text(json.dumps(card, indent=2))
    if max_diff >= PARITY_TOL:
        sys.exit(f"parity check FAILED: {max_diff:.2e} >= {PARITY_TOL:.0e}")


if __name__ == "__main__":
    main()
