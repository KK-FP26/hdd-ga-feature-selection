"""Build data/processed/drives.parquet from Backblaze CSVs (owner: Bima). See docs/prd/bima-data.md.

Planned usage:
    python scripts/build_dataset.py --raw data/raw --n-healthy 1500 --seed 0 --value normalized

Write down in `meta`: quarters used, row-selection rule, attribute list, missing-value handling.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError("TODO(Bima): implement build_dataset")


if __name__ == "__main__":
    main()
