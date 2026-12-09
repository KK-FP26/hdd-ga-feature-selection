# Pembagian tugas

Pembagian ini dipakai untuk **presentasi, pemeliharaan modul, dan verifikasi sebelum demo**. Ini bukan klaim
siapa menulis setiap baris: modul inti dibangun bersama, dan sebagian kode lahir dari sesi yang sama. Yang penting
setiap orang punya bagian yang bisa dia pertanggungjawabkan saat ditanya.

Sumber data: [`configs/slides.yaml`](../../configs/slides.yaml).

## Modul dan verifikasi

| Anggota | Modul utama | Backup | Verifikasi sebelum demo |
|---|---|---|---|
| Nafi | `optimizers/pso.py`, `optimizers/base.py`, `tests/test_contract.py`, `docs/01-interface-spec.md`, `README.md`, `scripts/build_slides.py`, deck | Nabil | `pytest`; rebuild deck; cek perintah demo di README |
| Rayyan | `optimizers/gwo.py`, `timing.py`, `experiments/run_extension.py`, `experiments/make_plots.py`, `docs/figures/`, `docs/05-findings.md` §4–5 | Nazwar | `run_extension.py --synthetic --n-seeds 3 --n-iters 20`; cek plot dan tabel 30 seed |
| Bima | `data.py`, `scripts/build_dataset.py`, `tests/test_data.py`, `docs/04-data.md`, `docs/slides/assets/backblaze_csv.png` | Nafi | rebuild `data/processed/drives.parquet`; cek 2.061 × 24 dan isi `drives.meta.json` |
| Nazwar | `significance.py`, `models.py`, `evaluate.py`, `tests/test_evaluate.py`, `experiments/run_replication.py`, `docs/05-findings.md` §1–3 | Rayyan | `run_replication.py --synthetic`; cocokkan tabel dengan `results/replication_ga_real.json` |
| Nabil | `fitness.py`, `optimizers/ga.py`, `tests/test_fitness.py`, `docs/02-paper-notes.md`, analisis fitness | Bima | `pytest tests/test_fitness.py`; cek angka 0,811 vs 0,955 |

Dokumen bersama: `docs/03-how-it-works.md` (editor Nafi, isi per bagian mengikuti pemilik modul) dan
`docs/05-findings.md` (bagian replikasi Nazwar, bagian ekstensi Rayyan).

## Pembicara per slide (19 slide)

Bagian 1 adalah replikasi paper dan inti penilaian; Bagian 2 adalah ekstensi dan ditandai teal.

| # | Slide | Bagian | Pembicara | Backup |
|---|---|---|---|---|
| 1 | Judul | — | Nafi | Nabil |
| 2 | Agenda | — | Nafi | Nabil |
| 3 | Latar belakang | Replikasi | Bima | Nafi |
| 4 | Paper yang direplikasi | Replikasi | Nabil | Nazwar |
| 5 | Dataset | Replikasi | Bima | Nafi |
| 6 | Metodologi: fitness + GA | Replikasi | Nabil | Nazwar |
| 7 | Metodologi: tier 2 + classifier | Replikasi | Nazwar | Nabil |
| 8 | Alur pengerjaan | Replikasi | Bima | Nafi |
| 9 | Keputusan desain | Replikasi | Bima | Nazwar |
| 10 | Evaluasi replikasi | Replikasi | Nazwar | Nabil |
| 11 | Analisis: kenapa fitness ambruk | Replikasi | Nabil | Nazwar |
| 12 | Uji asumsi undersampling | Replikasi | Nazwar | Bima |
| 13 | Divider Bagian 2 | Ekstensi | Rayyan | Nafi |
| 14 | Ekstensi: optimizer + fitness | Ekstensi | Rayyan | Nafi |
| 15 | Evaluasi tiap algoritma | Ekstensi | Rayyan | Nazwar |
| 16 | Tes skenario | Ekstensi | Rayyan | Nafi |
| 17 | Temuan dan keterbatasan | Penutup | Nazwar | Rayyan |
| 18 | Pembagian tugas | Penutup | Nafi | Bima |
| 19 | Penutup | Penutup | Nafi | Nabil |

## Beban slide

| Anggota | Slide | Jumlah |
|---|---|---|
| Nafi | 1, 2, 18, 19 | 4 (dua di antaranya pembuka/penutup singkat) |
| Rayyan | 13, 14, 15, 16 | 4 (termasuk divider) |
| Bima | 3, 5, 8, 9 | 4 |
| Nabil | 4, 6, 11 | 3 |
| Nazwar | 7, 10, 12, 17 | 4 |

Total 19 slide; tidak ada yang memegang lebih dari empat, dan setiap orang punya minimal satu slide hasil/metode,
bukan hanya slide pembuka.

## Demo

Perintah yang aman dijalankan saat presentasi (tanpa data besar):

```bash
.venv/bin/python experiments/run_replication.py --synthetic
.venv/bin/python experiments/run_extension.py --synthetic --n-seeds 3 --n-iters 20
```

Hasil asli ada di `results/*.json` dan `docs/figures/`; jangan jalankan ulang eksperimen penuh di depan kelas.
