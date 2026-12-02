# Pembagian tugas

Sumber data: [`configs/slides.yaml`](../../configs/slides.yaml). Pembagian modul mengikuti PRD awal di
[`docs/archive/prd/`](../archive/prd/). Modul inti tetap dibangun bersama; tabel ini dipakai untuk menentukan siapa
yang menjawab pertanyaan pada bagian tertentu saat demo.

| Nama | NRP | Fokus presentasi | File utama |
|---|---|---|---|
| Muhamad Nafi' Mulyo | 5054251005 | PSO, integrasi, deck, tes skenario | `optimizers/pso.py`, `optimizers/base.py`, `run_replication.py`, `test_contract.py` |
| Rayyan Binar Ramadhan | 5054251025 | GWO, eksperimen 30 seed, timing | `optimizers/gwo.py`, `timing.py`, `run_extension.py`, `make_plots.py` |
| Bima Satriawan | 5054251031 | Dataset dan pra-pemrosesan | `data.py`, `scripts/build_dataset.py`, `test_data.py` |
| Muhammad Nazwar Fakhrurrozy | 5054251040 | Tier 2, Naive Bayes/SVM, evaluasi | `significance.py`, `models.py`, `evaluate.py`, `test_evaluate.py` |
| Ahmad Zaki Fauzan Nabil | 5054251044 | Fitness dan GA (inti replikasi) | `fitness.py`, `optimizers/ga.py`, `test_fitness.py` |

## Pembicara per slide (17 slide)

Bagian 1 adalah replikasi paper dan inti penilaian; Bagian 2 adalah ekstensi dan ditandai teal.

| # | Slide | Bagian | Pembicara |
|---|---|---|---|
| 1 | Judul | — | Nafi |
| 2 | Agenda | — | Nafi |
| 3 | Latar belakang | Replikasi | Nafi |
| 4 | Paper yang direplikasi | Replikasi | Nabil |
| 5 | Dataset | Replikasi | Bima |
| 6 | Metodologi: fitness + GA | Replikasi | Nabil |
| 7 | Metodologi: tier 2 + classifier | Replikasi | Nazwar |
| 8 | Alur pengerjaan | Replikasi | Nafi |
| 9 | Evaluasi replikasi | Replikasi | Nabil |
| 10 | Analisis: kenapa fitness ambruk | Replikasi | Nabil |
| 11 | Divider Bagian 2 | Ekstensi | Nafi |
| 12 | Ekstensi: optimizer + fitness | Ekstensi | Rayyan |
| 13 | Evaluasi tiap algoritma | Ekstensi | Rayyan |
| 14 | Tes skenario | Ekstensi | Nafi |
| 15 | Temuan dan keterbatasan | Penutup | Nafi |
| 16 | Pembagian tugas | Penutup | Nafi |
| 17 | Penutup | Penutup | Nafi |

## Demo

Perintah yang aman dijalankan saat presentasi (tanpa data besar):

```bash
.venv/bin/python experiments/run_replication.py --synthetic
.venv/bin/python experiments/run_extension.py --synthetic --n-seeds 3 --n-iters 20
```

Hasil asli ada di `results/*.json` dan `docs/figures/`; jangan jalankan ulang eksperimen penuh di depan kelas.
