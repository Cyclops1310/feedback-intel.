"""Benchmark-only: the same API served by the PyTorch model, for the PyTorch-vs-ONNX comparison.

Lives in bench/ because serving code must never import torch.
  uvicorn bench.torch_app:app
"""
import json
import os

import numpy as np
import torch

from api.main import create_app
from core.config import get_settings
from core.inference import InferenceEngine
from training.common import CHECKPOINTS
from training.model import MultiTaskModel


class TorchEngine(InferenceEngine):
    def load_torch(self, artifacts_dir, max_seq_len: int = 128, threads: int = 0) -> "TorchEngine":
        from pathlib import Path

        self._load_meta(Path(artifacts_dir), max_seq_len)
        self.model_version = self.model_version.replace("-int8", "-pytorch")
        if threads:
            torch.set_num_threads(threads)
        meta = json.loads((CHECKPOINTS / "train_meta.json").read_text())
        self.model = MultiTaskModel(meta["base_model"], len(meta["topics"]))
        self.model.load_state_dict(torch.load(CHECKPOINTS / "best.pt", map_location="cpu"))
        self.model.eval()
        return self

    @property
    def loaded(self) -> bool:
        return getattr(self, "model", None) is not None

    @torch.inference_mode()
    def _forward(self, ids: np.ndarray, mask: np.ndarray):
        t, s = self.model(torch.from_numpy(ids), torch.from_numpy(mask))
        return t.numpy(), s.numpy()


_s = get_settings()
app = create_app(engine=TorchEngine().load_torch(_s.artifacts_dir, _s.max_seq_len, int(os.environ.get("ORT_THREADS", 0))))
