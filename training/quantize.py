"""Dynamic int8 quantization, then re-evaluate fp32 and int8 ONNX and record the cost in the model card."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from training.common import ARTIFACTS, REPORTS


def main() -> None:
    fp32, int8 = ARTIFACTS / "model.onnx", ARTIFACTS / "model.int8.onnx"
    # ORT's shape inference round-trips through temp files and fails on non-ASCII paths
    # (this repo lives under a Japanese folder name), so quantize in an ASCII temp dir.
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        shutil.copy(fp32, t / "model.onnx")
        # Graph cleanup + ONNX shape inference before quantizing. The symbolic pass chokes on the
        # Min(512, seq) position-id slice of the dynamic-seq graph, and dynamic quantization doesn't need it.
        quant_pre_process(str(t / "model.onnx"), str(t / "model.pre.onnx"), skip_symbolic_shape=True)
        quantize_dynamic(str(t / "model.pre.onnx"), str(t / "model.int8.onnx"), weight_type=QuantType.QInt8)
        shutil.copy(t / "model.int8.onnx", int8)

    # Evaluate both ONNX variants through the serving InferenceEngine, so the numbers
    # describe exactly what gets deployed.
    for model_file, name in (("model.onnx", "onnx_fp32"), ("model.int8.onnx", "onnx_int8")):
        subprocess.run([sys.executable, "-m", "training.evaluate", "--backend", "onnx",
                        "--model-file", model_file, "--name", name], check=True)

    card_path = ARTIFACTS / "model_card.json"
    card = json.loads(card_path.read_text())
    for name in ("baseline", "torch_fp32", "onnx_fp32", "onnx_int8"):
        p = REPORTS / f"metrics_{name}.json"
        if p.exists():
            m = json.loads(p.read_text())
            card["metrics"][name] = {"topic_macro_f1": round(m["topic"]["macro_f1"], 4),
                                     "topic_micro_f1": round(m["topic"]["micro_f1"], 4),
                                     "sentiment_macro_f1": round(m["sentiment"]["macro_f1"], 4)}
    card["size_mb"] = {f.name: round(f.stat().st_size / 2**20, 1) for f in (fp32, int8)}
    card_path.write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
