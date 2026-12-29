"""F082: run_nightly.sh syntax & dry-run preflight verification."""
import os
import subprocess


def test_nightly_script_syntax_and_exists():
    path = "ops/redmi9i/run_nightly.sh"
    assert os.path.exists(path)
    res = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
