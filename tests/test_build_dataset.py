"""The dataset builder must preserve its paper-literal default and the failure-preservation options."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

duckdb = pytest.importorskip("duckdb")

ROOT = Path(__file__).resolve().parents[1]
CSV = """serial_number,model,date,failure,smart_5_raw,smart_9_raw
A,M,2015-01-01,1,,90000
B,M,2015-01-02,1,3,100
C,M,2015-01-03,0,0,200
D,M,2015-01-04,0,1,300
"""


def build(tmp_path: Path, *extra: str) -> dict:
    raw = tmp_path / "raw"
    (raw / "2015").mkdir(parents=True, exist_ok=True)
    (raw / "2015" / "2015-01-01.csv").write_text(CSV)
    out = tmp_path / "drives.parquet"
    cmd = [sys.executable, str(ROOT / "scripts" / "build_dataset.py"), "--raw", str(raw), "--out", str(out),
           "--min-coverage", "0", "--n-healthy", "2", *extra]
    subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, stdin=subprocess.DEVNULL)
    return json.loads(out.with_suffix(".meta.json").read_text())


def test_default_drops_blank_and_old_rows(tmp_path):
    meta = build(tmp_path)
    assert meta["n_failed"] == 1  # A has a blank and 90,000 h; B is clean
    assert meta["missing_values"].startswith("rows with any blank")
    assert meta["failed_retention"]["n_failed_in_period"] == 2


def test_preserve_failures_fills_blanks_and_keeps_old_rows(tmp_path):
    meta = build(tmp_path, "--preserve-failures")
    assert meta["n_failed"] == 2
    assert meta["preserve_failures"] is True
    assert "median" in meta["missing_values"]
    assert meta["outliers"] == "no power-on-hours cap"


def test_missing_median_keeps_failure_day_row(tmp_path):
    meta = build(tmp_path, "--missing", "median")
    assert meta["n_failed"] == 1  # A is still over the default 10-year cap
    meta = build(tmp_path, "--missing", "median", "--max-power-on-hours", "0")
    assert meta["n_failed"] == 2
    import pandas as pd

    df = pd.read_parquet(tmp_path / "drives.parquet")
    a = df[df["serial_number"] == "A"].iloc[0]
    assert a["smart_5_raw"] == pytest.approx(1.0)  # median of 3, 0, 1


def test_n_failed_cap_is_deterministic(tmp_path):
    meta1 = build(tmp_path, "--preserve-failures", "--n-failed", "1")
    assert meta1["n_failed"] == 1 and meta1["failed_retention"]["n_failed_capped"] == 1
    meta2 = build(tmp_path, "--preserve-failures", "--n-failed", "1")
    assert meta2["n_failed"] == 1
