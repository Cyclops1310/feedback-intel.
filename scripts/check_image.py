"""Builds the serving image, asserts torch/transformers are absent, and records its size in reports/image_size.txt."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = "feedback-intel:latest"


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    sh("docker", "build", "-t", TAG, ".")
    size_bytes = int(sh("docker", "image", "inspect", TAG, "--format", "{{.Size}}"))
    probe = sh("docker", "run", "--rm", TAG, "python", "-c",
               "import importlib.util as u; print([m for m in ('torch', 'transformers') if u.find_spec(m)])")
    assert probe == "[]", f"serving image contains {probe}"
    py = sh("docker", "run", "--rm", TAG, "python", "-c",
            "import importlib.metadata as m; print(sum(1 for _ in m.distributions()))")
    text = (f"- serving image `{TAG}`: **{size_bytes / 2**20:.0f} MB** (python:3.12-slim base, int8 model included)\n"
            f"- `torch` / `transformers` installed in image: no (checked by `scripts/check_image.py`)\n"
            f"- Python distributions installed: {py}")
    (ROOT / "reports" / "image_size.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
