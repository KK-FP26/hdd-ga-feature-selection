# 04 - Data

## Source

Backblaze Drive Stats: one CSV per day, one row per drive per day, with `date, serial_number, model, capacity_bytes,
failure` and `smart_<N>_raw` / `smart_<N>_normalized` for 45 SMART attributes. `failure` is 1 only on a drive's last
working day before it failed. Free to use; cite Backblaze (https://www.backblaze.com/drivestats).

The paper used Q1-Q3 2015 ("273 days", "45 SMART attributes"). We use exactly that: 2015-01-01 to 2015-09-30, 273 daily files.

## Rebuild it

```bash
curl -L -o data/raw/data_2015.zip https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_2015.zip   # 843 MB
bsdtar -xf data/raw/data_2015.zip -C data/raw --exclude '__MACOSX*' '2015/2015-0[1-9]-*'                     # 3.1 GB of CSV
python scripts/build_dataset.py            # -> data/processed/drives.parquet + drives.meta.json (~1 min)
```

(`unzip` works too if you have it.) Same seed gives a byte-identical file. Options: `--value raw|normalized|both`,
`--n-healthy`, `--seed`, `--min-coverage`. Nothing in `data/` is committed.

## Raw numbers (Jan-Sep 2015)

| | |
|---|---|
| rows (drive-days) | 12,627,651 |
| distinct drives | 54,398 |
| drive models | 78 |
| failed drives | 1,146 |

## How we turned it into one row per drive (and why)

| Decision | What we did | Why |
|---|---|---|
| Which attributes | the 24 attributes reported by at least 50% of the failed drives | 45 exist, but many are almost never filled (e.g. #13, #15, #201 are 0%). The paper also says "a few attributes weren't reported at all". |
| Raw or normalized value | raw | The paper's discussion talks about raw values (e.g. raw #9). `--value normalized` builds the other version. |
| Missing values | a drive-day with any blank among the 24 is unusable; no filling | The paper: "requiring the removal of records for disks with blank fields". |
| Outliers | drop rows with power-on hours (#9 raw) above 87,600 h (10 years) | The paper removed exactly this case. |
| Failed drive's row | its failure-day row | The last snapshot before failure, the natural reading of the paper. Note: this is the easiest day to detect. |
| Healthy drives | 1,500 drawn at random (seed 0) from the 24,419 drives that never failed and have a usable day; one random usable day each | The paper: "1500 randomly selected samples of healthy hard drives". |

## Result

| | ours | paper |
|---|---|---|
| failed drives | **561** | 565 |
| healthy drives | **1,500** | 1,500 |
| total | **2,061** | 2,065 |
| attributes | **24** | 42 |

585 of the 1,146 failed drives were dropped because of blanks or impossible power-on hours, landing within 4 drives of the
paper. We cannot reach 42 attributes: only 24 are reported by most drives. (A guess: 42 might be raw + normalized of 21
attributes; the paper does not say.)

Side effect of the "no blanks" rule: attributes #183-#242 are Seagate-specific, so every kept drive is a **Seagate**
(6 models; 1,683 of 2,061 are ST4000DM000). The paper's selected attributes include #189 High Fly Writes, which is also
Seagate-only, so their data was very likely the same.

## The 24 features

| ID | Name | Notes on our data |
|---|---|---|
| 1 | Read Error Rate | |
| 3 | Spin-Up Time | **always 0 here** (constant) |
| 4 | Start/Stop Count | |
| 5 | Reallocated Sectors Count | |
| 7 | Seek Error Rate | |
| 9 | Power-On Hours | |
| 10 | Spin Retry Count | **always 0 here** (constant) |
| 12 | Power Cycle Count | |
| 183 | SATA Downshift Error Count | |
| 184 | End-to-End Error | |
| 187 | Reported Uncorrectable Errors | |
| 188 | Command Timeout | |
| 189 | High Fly Writes | |
| 190 | Airflow Temperature | identical to #194 in our table |
| 191 | G-Sense Error Rate | |
| 192 | Power-off Retract Count | |
| 193 | Load/Unload Cycle Count | |
| 194 | Temperature | |
| 197 | Current Pending Sector Count | identical to #198 in our table |
| 198 | Uncorrectable Sector Count | |
| 199 | UltraDMA CRC Error Count | |
| 240 | Head Flying Hours | |
| 241 | Total LBAs Written | |
| 242 | Total LBAs Read | |

`drives.meta.json` (next to the parquet) stores all of this, including per-attribute coverage, so slides can quote it.
