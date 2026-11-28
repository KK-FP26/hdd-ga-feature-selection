"""Build data/processed/drives.parquet (one row per drive) from Backblaze Drive Stats.

    # once: download https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_2015.zip into data/raw/
    # and extract Jan-Sep:  bsdtar -xf data/raw/data_2015.zip -C data/raw --exclude '__MACOSX*' '2015/2015-0[1-9]-*'
    python scripts/build_dataset.py                       # defaults reproduce our main dataset
    python scripts/build_dataset.py --value both          # raw + normalized columns

Rules (each one is written into the data card, drives.meta.json):
  period       2015-01-01 .. 2015-09-30 (273 days), the paper's Q1-Q3 2015
  attributes   SMART attributes reported by >= `--min-coverage` of the failed-drive rows (45 exist in the files,
               several are almost never reported); value type `--value` (raw by default)
  clean rows   a row is usable only if every kept attribute is present (the paper removed records with blank
               fields) and power-on hours (smart_9_raw) <= 87,600 h = 10 years (the paper removed such records)
  failed       every drive with failure == 1, using its failure-day row (the last day it was operational)
  healthy      drives that never failed in the period; `--n-healthy` of them sampled at random, one random usable
               day each
Same seed, same table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

MAX_POWER_ON_HOURS = 87_600  # 10 years


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder with 2015/*.csv (or the cached 2015_q1q3.parquet)")
    ap.add_argument("--out", default="data/processed/drives.parquet")
    ap.add_argument("--n-healthy", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--value", choices=["raw", "normalized", "both"], default="raw")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2015-09-30")
    args = ap.parse_args()

    con = duckdb.connect()
    cache = Path(args.raw) / "2015_q1q3.parquet"
    src = f"read_parquet('{cache}')" if cache.exists() else f"read_csv('{args.raw}/2015/*.csv', union_by_name=true)"
    con.execute(
        f"CREATE TABLE t AS SELECT * FROM {src} WHERE date BETWEEN DATE '{args.start}' AND DATE '{args.end}'"
    )

    # 1. attributes: coverage among failure rows, by SMART id (raw and normalized are always reported together)
    raw_cols = [c for (c,) in con.execute("SELECT column_name FROM (DESCRIBE t) WHERE column_name LIKE 'smart_%_raw'").fetchall()]
    cov_sql = ", ".join(f'avg(({c} IS NOT NULL)::INT) AS "{c}"' for c in raw_cols)
    cov = con.execute(f"SELECT {cov_sql} FROM t WHERE failure = 1").fetchdf().iloc[0]
    ids = [c[len("smart_") : -len("_raw")] for c in raw_cols if cov[c] >= args.min_coverage]
    suffixes = {"raw": ["raw"], "normalized": ["normalized"], "both": ["raw", "normalized"]}[args.value]
    features = [f"smart_{i}_{s}" for i in ids for s in suffixes]
    print(f"{len(ids)} of {len(raw_cols)} SMART attributes reported by >= {args.min_coverage:.0%} of failures -> {len(features)} features")

    usable = " AND ".join(f"smart_{i}_raw IS NOT NULL" for i in ids) + f" AND smart_9_raw <= {MAX_POWER_ON_HOURS}"
    cols = ", ".join(["serial_number", "model", "date"] + features)

    # 2. failed drives: the failure-day row
    n_failed_all = con.execute("SELECT count(DISTINCT serial_number) FROM t WHERE failure = 1").fetchone()[0]
    failed = con.execute(f"SELECT {cols}, 1 AS label FROM t WHERE failure = 1 AND {usable} ORDER BY serial_number").fetchdf()
    failed = failed.drop_duplicates("serial_number", keep="last")

    # 3. healthy drives: never failed in the period, have at least one usable day
    healthy_ids = [s for (s,) in con.execute(
        f"""SELECT serial_number FROM t GROUP BY serial_number
            HAVING max(failure) = 0 AND sum(({usable})::INT) > 0 ORDER BY serial_number"""
    ).fetchall()]
    rng = np.random.default_rng(args.seed)
    chosen = sorted(rng.choice(healthy_ids, size=args.n_healthy, replace=False).tolist())
    con.register("chosen", pd.DataFrame({"serial_number": chosen}))
    rows = con.execute(
        f"SELECT {cols}, 0 AS label FROM t JOIN chosen USING (serial_number) WHERE {usable} ORDER BY serial_number, date"
    ).fetchdf()
    # rows are sorted by (serial, date): pick one random row inside each serial's block
    starts = np.flatnonzero(np.r_[True, rows["serial_number"].to_numpy()[1:] != rows["serial_number"].to_numpy()[:-1]])
    sizes = np.diff(np.r_[starts, len(rows)])
    healthy = rows.iloc[starts + rng.integers(0, sizes)].reset_index(drop=True)

    df = pd.concat([failed, healthy], ignore_index=True)
    df[features] = df[features].astype("float64")
    df["date"] = df["date"].astype(str)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    models = df.groupby("label")["model"].nunique().to_dict()
    top_models = df["model"].value_counts().head(10).to_dict()
    meta = {
        "source": "Backblaze Drive Stats (https://www.backblaze.com/drivestats), cite Backblaze",
        "period": [args.start, args.end],
        "n_days": int(con.execute("SELECT count(DISTINCT date) FROM t").fetchone()[0]),
        "n_drives_in_period": int(con.execute("SELECT count(DISTINCT serial_number) FROM t").fetchone()[0]),
        "n_failed_in_period": int(n_failed_all),
        "n_failed": int(len(failed)),
        "n_healthy": int(len(healthy)),
        "n_healthy_candidates": len(healthy_ids),
        "value_type": args.value,
        "min_coverage": args.min_coverage,
        "attribute_coverage_in_failures": {f"smart_{c[6:-4]}": round(float(cov[c]), 3) for c in raw_cols},
        "features": features,
        "row_rule": "failed: failure-day row; healthy: one random usable day",
        "missing_values": "rows with any blank kept attribute are unusable (dropped); no filling",
        "outliers": f"rows with smart_9_raw > {MAX_POWER_ON_HOURS} h dropped",
        "n_models": {"failed": int(models.get(1, 0)), "healthy": int(models.get(0, 0))},
        "top_models": top_models,
        "seed": args.seed,
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {len(failed)} failed + {len(healthy)} healthy = {len(df)} drives, {len(features)} features")
    print(f"failed drives dropped for blanks/outliers: {n_failed_all - len(failed)} of {n_failed_all}")


if __name__ == "__main__":
    main()
