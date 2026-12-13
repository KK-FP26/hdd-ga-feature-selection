"""Build data/processed/drives.parquet (one row per drive) from Backblaze Drive Stats.

    # once: download https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_2015.zip into data/raw/
    # and extract Jan-Sep:  bsdtar -xf data/raw/data_2015.zip -C data/raw --exclude '__MACOSX*' '2015/2015-0[1-9]-*'
    python scripts/build_dataset.py                       # paper-literal defaults (561 failed drives)
    python scripts/build_dataset.py --value both          # raw + normalized columns
    python scripts/build_dataset.py --preserve-failures \
        --out data/processed/drives_1000.parquet          # keep ~1,000 failed drives

Rules (each one is written into the data card, drives.meta.json):
  period       2015-01-01 .. 2015-09-30 (273 days), the paper's Q1-Q3 2015
  attributes   SMART attributes reported by >= `--min-coverage` of the failed-drive rows (45 exist in the files,
               several are almost never reported); value type `--value` (raw by default)
  clean rows   by default a row is usable only if every kept attribute is present (the paper removed records with
               blank fields) and power-on hours (smart_9_raw) <= 87,600 h = 10 years (the paper removed such
               records). `--missing` and `--max-power-on-hours` relax this for the failure-preservation study.
  failed       every drive with failure == 1, using its failure-day row (default) or the latest usable row on or
               before that day (`--failed-row last-usable`)
  healthy      drives that never failed in the period; `--n-healthy` of them sampled at random, one random usable
               day each
  `--n-failed` optionally caps the failed pool at N drives (deterministic, sampled with the seed).
Same seed, same table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

MAX_POWER_ON_HOURS = 87_600
MISSING_CHOICES = ("drop", "zero", "median")
FAILED_ROW_CHOICES = ("failure-day", "last-usable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder with 2015/*.csv (or the cached 2015_q1q3.parquet)")
    ap.add_argument("--out", default="data/processed/drives.parquet")
    ap.add_argument("--n-healthy", type=int, default=1500)
    ap.add_argument("--n-failed", type=int, default=None, help="cap the failed pool at N drives (seed-sampled)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--value", choices=["raw", "normalized", "both"], default="raw")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--top-k-attributes", type=int, default=None,
                    help="if set, keep the top K SMART IDs by failure coverage instead of --min-coverage")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2015-09-30")
    ap.add_argument("--missing", choices=MISSING_CHOICES, default="drop",
                    help="blank values in kept attributes: drop the row (paper), fill 0, or fill the column median")
    ap.add_argument("--max-power-on-hours", type=int, default=MAX_POWER_ON_HOURS,
                    help="drop rows above this limit; default 87600 hours (10 years), 10000 hour alternate, 0 disables")
    ap.add_argument("--failed-row", choices=FAILED_ROW_CHOICES, default="failure-day",
                    help="failed drive's row: its failure-day row, or the latest usable row on/before it")
    ap.add_argument("--preserve-failures", action="store_true",
                    help="preset for the 1,000-failure dataset: median fill, no hours cap, latest usable failed row")
    args = ap.parse_args()
    if args.preserve_failures:
        if args.missing == "drop":
            args.missing = "median"
        if args.max_power_on_hours == MAX_POWER_ON_HOURS:
            args.max_power_on_hours = 0
        if args.failed_row == "failure-day":
            args.failed_row = "last-usable"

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
    if args.top_k_attributes is not None:
        ranked = sorted(raw_cols, key=lambda c: (-float(cov[c]), raw_cols.index(c)))
        ids = [c[len("smart_") : -len("_raw")] for c in ranked[: args.top_k_attributes]]
        sel_msg = f"top {len(ids)} of {len(raw_cols)} SMART attributes by failure coverage"
    else:
        ids = [c[len("smart_") : -len("_raw")] for c in raw_cols if cov[c] >= args.min_coverage]
        sel_msg = f"{len(ids)} of {len(raw_cols)} SMART attributes reported by >= {args.min_coverage:.0%} of failures"
    suffixes = {"raw": ["raw"], "normalized": ["normalized"], "both": ["raw", "normalized"]}[args.value]
    features = [f"smart_{i}_{s}" for i in ids for s in suffixes]
    print(f"{sel_msg} -> {len(features)} features")

    complete = " AND ".join(f"{f} IS NOT NULL" for f in features)
    # The paper-literal limit is 87,600 power-on hours. An explicit 10,000-hour limit is selected with --max-power-on-hours 10000.
    hours = f"smart_9_raw <= {args.max_power_on_hours}" if args.max_power_on_hours > 0 else "TRUE"
    # A row is usable for the selected policy. With imputation, only the hours rule applies; blanks are filled later.
    usable = f"({complete}) AND ({hours})" if args.missing == "drop" else f"({hours})"
    complete_t = " AND ".join(f"t.{f} IS NOT NULL" for f in features)
    hours_t = f"t.smart_9_raw <= {args.max_power_on_hours}" if args.max_power_on_hours > 0 else "TRUE"
    usable_t = f"({complete_t}) AND ({hours_t})" if args.missing == "drop" else f"({hours_t})"
    cols = ", ".join(["serial_number", "model", "date"] + features)
    cols_t = ", ".join(["t.serial_number", "t.model", "t.date"] + features)

    # 2. failed drives: failure-day row, or the latest usable row on/before the failure date
    n_failed_all = con.execute("SELECT count(DISTINCT serial_number) FROM t WHERE failure = 1").fetchone()[0]
    n_failed_blank = con.execute(
        f"SELECT count(DISTINCT serial_number) FROM t WHERE failure = 1 AND NOT ({complete}) AND ({hours})"
    ).fetchone()[0]
    n_failed_hours = con.execute(
        f"SELECT count(DISTINCT serial_number) FROM t WHERE failure = 1 AND NOT ({hours})"
    ).fetchone()[0]
    if args.failed_row == "failure-day":
        failed = con.execute(
            f"SELECT {cols}, 1 AS label FROM t WHERE failure = 1 AND {usable} ORDER BY serial_number"
        ).fetchdf()
    else:
        failed = con.execute(
            f"""WITH f AS (
                    SELECT serial_number, min(date) AS failure_date
                    FROM t WHERE failure = 1 GROUP BY serial_number
                )
                SELECT {cols_t}, 1 AS label
                FROM t JOIN f USING (serial_number)
                WHERE t.date <= f.failure_date AND {usable_t}
                QUALIFY row_number() OVER (PARTITION BY t.serial_number ORDER BY t.date DESC) = 1
                ORDER BY t.serial_number"""
        ).fetchdf()
    failed = failed.drop_duplicates("serial_number", keep="last")
    n_failed_pool = len(failed)
    n_failed_capped = 0
    if args.n_failed is not None and len(failed) > args.n_failed:
        n_failed_capped = len(failed) - args.n_failed
        rng_failed = np.random.default_rng(args.seed + 10_000)
        idx = np.sort(rng_failed.choice(len(failed), size=args.n_failed, replace=False))
        failed = failed.iloc[idx].reset_index(drop=True)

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
    df[features] = df[features].apply(pd.to_numeric, errors="coerce").astype("float64")
    median_note = None
    if args.missing == "zero":
        df[features] = df[features].fillna(0.0)
    elif args.missing == "median":
        median_sql = ", ".join(f'median({f}) AS "{f}"' for f in features)
        medians = pd.to_numeric(con.execute(f"SELECT {median_sql} FROM t WHERE ({hours})").fetchdf().iloc[0], errors="coerce")
        df[features] = df[features].fillna(medians).fillna(0.0).astype("float64")
        median_note = "column median over all rows in range (hours-capped); remaining all-null columns filled with 0"
    if df[features].isna().any().any():
        raise ValueError("imputation left NaNs; check --missing and the selected features")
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
        "top_k_attributes": args.top_k_attributes,
        "attribute_coverage_in_failures": {f"smart_{c[6:-4]}": round(float(cov[c]), 3) for c in raw_cols},
        "features": features,
        "row_rule": (
            "failed: failure-day row; healthy: one random usable day"
            if args.failed_row == "failure-day"
            else "failed: latest usable row on/before the failure date; healthy: one random usable day"
        ),
        "missing_values": {
            "drop": "rows with any blank kept attribute are unusable (dropped); no filling",
            "zero": "blank kept attributes filled with 0",
            "median": median_note,
        }[args.missing],
        "outliers": (
            f"rows with smart_9_raw > {args.max_power_on_hours} h dropped"
            if args.max_power_on_hours > 0 else "no power-on-hours cap"
        ),
        "failed_retention": {
            "n_failed_in_period": int(n_failed_all),
            "n_failed_blank_failure_rows": int(n_failed_blank),
            "n_failed_over_hours_cap": int(n_failed_hours),
            "n_failed_pool_after_row_policy": int(n_failed_pool),
            "n_failed_kept": int(len(failed)),
            "n_failed_capped": int(n_failed_capped),
        },
        "n_models": {"failed": int(models.get(1, 0)), "healthy": int(models.get(0, 0))},
        "top_models": top_models,
        "seed": args.seed,
        "preserve_failures": bool(args.preserve_failures),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {len(failed)} failed + {len(healthy)} healthy = {len(df)} drives, {len(features)} features")
    print(f"failed drives in period: {n_failed_all}; failure rows with blanks: {n_failed_blank}; "
          f"over hours cap: {n_failed_hours}; pool after row policy: {n_failed_pool}; kept: {len(failed)}"
          + (f" (capped by {n_failed_capped})" if n_failed_capped else ""))


if __name__ == "__main__":
    main()
