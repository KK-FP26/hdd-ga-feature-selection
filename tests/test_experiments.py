"""Smoke test: the extension pipeline runs end to end on tiny settings and writes its JSON and plots."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_run_extension_smoke(tmp_path):
    cmd = [sys.executable, str(ROOT / "experiments" / "run_extension.py"), "--synthetic", "--n-seeds", "2",
           "--n-iters", "3", "--jobs", "1", "--out", str(tmp_path)]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, stdin=subprocess.DEVNULL)
    res = json.loads((tmp_path / "extension_synthetic.json").read_text())
    assert len(res["runs"]) == 2 * 4 * 2  # fitness x optimizers x seeds
    assert all(len(r["history"]) == 3 for r in res["runs"])
    assert set(res["summary"]) == {"paper", "classifier"}
    for name in ("convergence", "comparison", "selection_frequency", "timing"):
        assert (tmp_path / f"{name}_synthetic.png").stat().st_size > 0
