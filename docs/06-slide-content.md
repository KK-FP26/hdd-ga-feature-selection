# 06 - Materi wajib slide (dataset, tujuan, replikasi, undersampling)

Dokumen ini merangkum pertanyaan yang muncul saat review dan jawaban yang **harus ada di deck**. Deck final:
[`docs/slides/hdd-ga-slides.pptx`](slides/hdd-ga-slides.pptx), dibangun oleh `scripts/build_slides.py` (19 slide).
Angka di sini konsisten dengan `results/replication_ga_real.json`, `results/extension.json`, dan
`results/undersampling_check.json`.

## 1. Dataset dan tujuan

**Dataset.** Backblaze Drive Stats, 1 Januari - 30 September 2015 (273 file CSV harian). Setiap baris mentah = satu
drive pada satu hari, berisi 45 atribut SMART mentah/normalized dan kolom `failure`.

Kita meringkasnya menjadi **satu baris per drive**:

| Kolom | Isi |
|---|---|
| 24 atribut SMART | mis. #5 reallocated sectors, #9 power-on hours, #187 uncorrectable, #194 temperature |
| `label` | 1 = drive gagal dalam periode, 0 = sehat |

Aturan utama: drive gagal memakai **baris hari kegagalan**; drive sehat memakai satu hari acak yang valid. Baris
dengan nilai kosong atau power-on hours > 87.600 jam dibuang (paper-literal). Hasil: **561 gagal + 1.500 sehat =
2.061 drive, 24 atribut**. Paper: 565 + 1.500 = 2.065 drive, 42 atribut.

**Tujuan.** Bukan membangun predictor produksi, melainkan:

1. Mengimplementasikan metode paper Ahmad dkk. (2020): GA memilih atribut SMART, lalu significance score memangkas,
   lalu Naive Bayes mendeteksi kegagalan.
2. Menguji apakah klaim paper (9 atribut, akurasi 99%, FDR 98,4%) dapat direproduksi.
3. Memisahkan pengaruh **optimizer** (GA vs PSO vs GWO vs random) dari pengaruh **fitness function**, pada data
   dan anggaran yang sama.

Kalimat satu baris: *dataset = snapshot kesehatan 2.061 drive dengan label gagal/sehat; tujuan = menguji metode
seleksi fitur paper dan mencari tahu apa yang sebenarnya menentukan hasilnya.*

## 2. Alur pengerjaan

```
Backblaze CSV harian
  -> build_dataset.py: satu baris per drive (561 gagal + 1.500 sehat, 24 atribut)
  -> Tier 1: GA / PSO / GWO / random memilih mask boolean 24 bit
  -> Tier 2: significance score, threshold 0,5
  -> classifier: Naive Bayes (utama), SVM (pembanding), Random Forest (ekstensi)
  -> evaluasi: 3-fold CV x10 (paper-style) dan leakage-free
  -> ekstensi: split 2/3 selection, 1/3 test; 30 seed per optimizer
```

Fitness paper (eq. 5-10): $F = \bar C / S$, dengan $\bar C$ rata-rata compactness kelas dan $S$ jarak
antar-centroid; **lebih kecil lebih baik**. Fitness ekstensi: $0{,}99 \times$ balanced error NB
$+ 0{,}01 \times$ proporsi fitur terpakai, dihitung dengan inner 3-fold CV.

## 3. Hasil yang harus disebut

Replikasi (2.061 drive, 3-fold CV x10, NB):

| Fitur | Accuracy | FPR | FDR |
|---|---:|---:|---:|
| Semua 24 atribut | 82,7% | 10,4% | 64,3% |
| GA kita (1 fitur: #187) | 82,0% | 0,8% | 35,8% |
| Daftar GA paper (12 fitur) | 86,8% | 5,1% | 65,3% |
| Daftar final paper (9 fitur) | 82,4% | 6,7% | 53,2% |
| Klaim paper (9 fitur) | 99,01% | 0,24% | 98,4% |

Ekstensi (687 drive uji yang tidak dilihat optimizer):

| Fitness | Optimizer | Fitur | NB accuracy | NB FDR |
|---|---|---:|---:|---:|
| Paper | GA | 2,3 | 82,1% | 35,8% |
| Classifier | GA | 6,9 | 87,4% | 67,3% |
| Classifier | PSO | 7,9 | 87,1% | 67,2% |
| Classifier | GWO | 7,1 | 87,4% | 67,0% |
| Classifier | Random | 9,4 | 87,3% | 66,9% |

Random Forest dengan semua 24 atribut tetap model terkuat: **91,9% accuracy, 1,4% FPR, 73,8% FDR**. Keuntungan
fitness classifier tidak menular ke RF karena fitness itu menyetel NB.

## 4. Mengapa paper tidak dapat direproduksi

Tiga sebab, dipisahkan dari perbedaan data:

1. **Fitness paper kolaps ke satu fitur.** Menambah fitur menambah spread ke jarak dalam kelas, tetapi hanya menambah
   jarak antar-centroid bila rata-rata kelas benar-benar berbeda. Rasio menghukum subset besar. Fitness #187 sendirian
   = 0,811; 12 fitur paper = 0,955. Berlaku di semua seed dan semua varian nilai (raw, z-score, normalized).
2. **Tier 2 membuang fitur terbaik.** Error counter bersifat zero-inflated: sebagian besar drive (termasuk separuh
   drive gagal) bernilai 0, sementara sedikit drive gagal bernilai sangat besar. Rata-rata kelas gagal tertarik jauh,
   sehingga drive gagal tipikal justru lebih dekat ke rata-rata sehat. Skor: #187 = 0,15, #197 = 0,11, #5 = 0,14,
   sedangkan #189/#191 ~0,95. Paper membuang #3, #10, #187 — tepat fitur yang paling informatif.
3. **Detail paper tidak lengkap.** Hari snapshot, threshold tier 2, crossover/mutation rate, raw vs normalized,
   seleksi di dalam/luar fold, dan kode tidak tersedia. Perbedaan ini menjelaskan selisih kecil, bukan 99% vs 82%.
   Paper juga tidak konsisten: SVM tanpa seleksi dilaporkan FPR 74,95% dan TPR 75%, yang seharusnya memberi accuracy
   ~50%, bukan 20,56%.

Bukti bahwa pipeline kita benar: daftar 12 fitur paper sendiri, diterapkan ke data kita, menghasilkan 86,8% / FDR
65,3%. Jadi classifier dan data bisa mereproduksi hasil yang wajar; yang gagal adalah langkah seleksi.

## 5. Uji undersampling (jawaban untuk pertanyaan dosen)

**Klaim yang diuji:** "tidak bisa replikasi karena dataset kita di-undersample / ukurannya beda."

**Fakta ukuran:** paper memakai 565 gagal + **1.500 sehat**; kita 561 gagal + **1.500 sehat**. Proporsi gagal 27,4%
vs 27,2%. Under-sampling 1.500 sehat adalah protokol paper, bukan tambahan dari kita. Selisih 4 drive (0,2%) tidak
bisa menjelaskan selisih 17 poin accuracy dan 63 poin FDR.

**Uji langsung:** dataset dibangun ulang dengan pool sehat 1.500, 5.000, dan 20.000 (drive gagal tetap 561), lalu
tiga mask yang sama dievaluasi dengan NB 3-fold x10. Hasil lengkap:
[`results/undersampling_check.json`](../results/undersampling_check.json), dihasilkan oleh
`experiments/run_undersampling_check.py`.

| Drive sehat | Total | Proporsi gagal | NB 24 fitur acc / FDR | NB paper-9 acc / FDR |
|---:|---:|---:|---:|---:|
| 1.500 (paper) | 2.061 | 27,2% | 82,7% / 64,3% | 82,4% / 53,2% |
| 5.000 | 5.561 | 10,1% | 82,3% / 26,8% | 86,7% / 19,8% |
| 20.000 | 20.561 | 2,7% | 91,7% / 20,5% | 97,1% / 1,3% |

Interpretasi:

- Kalau undersampling penyebabnya, memperbesar pool sehat seharusnya menaikkan FDR. Yang terjadi sebaliknya:
  accuracy naik secara semu karena kelas sehat makin dominan, sementara FDR jatuh.
- Pada 20.000 drive sehat, model satu fitur #187 mendapat **97,3% accuracy dengan FDR 0%** — sama dengan baseline
  "semua drive sehat" (20.000/20.561 = 97,3%).
- Fitness paper tetap memilih #187 di ketiga ukuran data: 0,811 / 0,815 / 0,822, dibanding 2,749 / 2,710 / 2,356
  untuk 24 fitur. Kolapsnya tidak bergantung pada ukuran sampel.
- Uji arah sebaliknya juga sudah ada: tabel 1.000 kegagalan (1.000 gagal + 1.500 sehat, prior 40%) tidak mencapai
  99%; FDR tertinggi ~66%.

Kesimpulan: **ukuran/rasio data bukan penyebab; kriteria seleksi (fitness + tier 2) yang bermasalah.** Kalau dosen
tetap memakai argumen ini, pertanyaan balik yang tepat: ukuran dan skema sampling mana yang dimaksud, karena paper
secara eksplisit memakai 1.500 drive sehat.

## 6. Keputusan desain yang harus bisa dipertanggungjawabkan

| Keputusan | Pilihan | Alasan |
|---|---|---|
| Atribut | 24 dari 45, dilaporkan ≥50% drive gagal | 42 atribut paper tidak tersedia |
| Baris per drive | gagal: hari kegagalan; sehat: hari acak | snapshot terakhir, titik deteksi natural |
| Nilai kosong | drop (default); median untuk varian | paper literal; imputasi dipisah dan dicatat |
| Drive sehat | 1.500, seed 0 | protokol under-sampling paper |
| Scaling fitness | z-score | skala atribut beda orde; hasil kolaps sama |
| Threshold tier 2 | 0,5 | paper tidak menyebut; fallback simpan 1 fitur |
| Naive Bayes | 10 bin kuantil + CategoricalNB | padanan terdekat MATLAB mvmn |
| Fitness classifier | 0,99 balanced error + 0,01 ukuran | kelas tidak seimbang; bobot Emary et al. (2016) |
| Split ekstensi | 2/3 selection, 1/3 test, seed 0 | test drive tidak pernah dilihat optimizer |
| Evaluasi | 3-fold x10; FPR + FDR | accuracy sensitif terhadap rasio kelas |
| Dataset 1.000 | tabel terpisah, seeded cap | uji ketahanan; tidak dicampur dengan tabel paper |

## 7. Peta slide (19 slide)

| # | Slide | Poin yang harus disampaikan |
|---|---|---|
| 1 | Judul | replikasi dulu, ekstensi kemudian |
| 2 | Agenda | dua bagian, penilaian di Bagian 1 |
| 3 | Latar belakang | SMART, kegagalan mahal, klaim paper |
| 4 | Paper | data 2.065 drive, GA 42→12, tier 2 12→9, NB |
| 5 | Dataset | satu baris per drive, label, 561+1.500, 24 atribut |
| 6 | Fitness + GA | formula compactness/separability, populasi 100 x 80 |
| 7 | Tier 2 + classifier | skor signifikansi, NB/SVM, CV |
| 8 | Alur | paper-style vs leakage-free |
| 9 | Keputusan desain | tabel keputusan dan alasannya |
| 10 | Evaluasi replikasi | 1 fitur, FDR 35,8% vs klaim 98,4% |
| 11 | Analisis fitness | kenapa rasio memilih satu fitur; tier 2 membuang #187 |
| 12 | Uji undersampling | ukuran sama dengan paper; memperbesar pool sehat menurunkan FDR |
| 13 | Divider Bagian 2 | mulai ekstensi |
| 14 | Metodologi ekstensi | optimizer baru + fitness classifier |
| 15 | Evaluasi tiap algoritma | semua optimizer menemukan ~7 fitur; perbedaan <0,5 pp |
| 16 | Tes skenario | satu variabel berubah; p-value |
| 17 | Temuan & keterbatasan | apa yang berhasil/tidak; undersampling bukan penyebab |
| 18 | Pembagian tugas | siapa menjawab bagian mana |
| 19 | Penutup | tiga takeaway |

## 8. Kalimat kunci untuk Q&A

- "Ukuran baris kita sama dengan paper: 561 vs 565 gagal, 1.500 vs 1.500 sehat. Under-sampling 1.500 sehat adalah
  protokol paper."
- "Memperbesar pool sehat sampai 20.000 menaikkan accuracy ke 97%, tetapi FDR jatuh ke 1,3%. Itu bukan replikasi;
  itu model yang menebak 'sehat'."
- "Fitness paper tetap memilih satu fitur di semua ukuran data. Jadi penyebabnya kriteria seleksi, bukan ukuran data."
- "Daftar 12 fitur paper sendiri menghasilkan 86,8% di data kita. Pipeline-nya benar; langkah seleksinya yang gagal."
- "Perbedaan yang nyata adalah 24 vs 42 atribut dan detail preprocessing yang tidak dilaporkan paper."
- "Klaim kami bukan mengalahkan paper, tetapi menunjukkan metode paper tidak reprodusibel apa adanya dan
  mengisolasi penyebabnya."

## 9. Reproduksi

```bash
python scripts/build_dataset.py                    # tabel paper-literal
python experiments/run_replication.py              # hasil replikasi
python experiments/run_extension.py                # perbandingan optimizer
python experiments/run_undersampling_check.py      # uji pool sehat 1.500 / 5.000 / 20.000
python scripts/build_slides.py                     # rebuild deck
```

Data mentah dan tabel hasil tidak di-commit; JSON di `results/` dan angka di dokumen ini dapat diregenerasi dengan
perintah di atas.
