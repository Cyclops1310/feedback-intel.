import subprocess
import sys


def test_serving_never_imports_torch_or_transformers():
    # Fresh interpreter, so modules imported by other tests can't mask a violation.
    code = ("import sys, api.main, worker.main, core.inference; "
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in {'torch', 'transformers', 'training'}); "
            "print(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
