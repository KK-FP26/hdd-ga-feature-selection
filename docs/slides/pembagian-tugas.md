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

## Pembicara per slide

| # | Slide | Pembicara |
|---|---|---|
| 1 | Judul | Nafi |
| 2 | Agenda | Nafi |
| 3 | Latar belakang | Nafi |
| 4 | Referensi paper | Nabil |
| 5 | Dataset | Bima |
| 6 | Metodologi: fitness | Nabil |
| 7 | Metodologi: optimizer | Nafi |
| 8 | Alur pengerjaan | Nafi |
| 9 | Tier 2: skor signifikansi | Nazwar |
| 10 | Evaluasi: replikasi paper | Nabil |
| 11 | Analisis: kenapa fitness ambruk | Nabil |
| 12 | Evaluasi tiap algoritma | Rayyan |
| 13 | Tes skenario | Nafi |
| 14 | Temuan dan keterbatasan | Nafi |
| 15 | Pembagian tugas | Nafi |
| 16 | Penutup | Nafi |

## Demo

Perintah yang aman dijalankan saat presentasi (tanpa data besar):

```bash
.venv/bin/python experiments/run_replication.py --synthetic
.venv/bin/python experiments/run_extension.py --synthetic --n-seeds 3 --n-iters 20
```

Hasil asli ada di `results/*.json` dan `docs/figures/`; jangan jalankan ulang eksperimen penuh di depan kelas.
