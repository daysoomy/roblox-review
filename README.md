# Clustering Ulasan Aplikasi Roblox
Final Project Text Mining — Kelompok 9, Sains Data ITS.

Proyek lengkap ini memuat penelitian awal, dua eksperimen revisi yang sudah dijalankan, dan **dashboard Streamlit yang sudah menggunakan model akhir hasil revisi**. Seluruh dataset, notebook dengan output, model terlatih, dan CSV hasil tersedia. Tidak perlu training ulang untuk membuka dashboard.

## Cara menjalankan dashboard secara manual (Windows PowerShell)

Ekstrak **seluruh ZIP** ke folder baru. Buka folder `roblox-review-clustering-main` di VS Code dan buka terminal PowerShell dari folder tersebut (pastikan `app.py` dan `requirements.txt` terlihat).

### 1. Penyiapan awal (sekali saja)

Gunakan Python 3.12. Cek terlebih dahulu:

```powershell
py -3.12 --version
```

Buat virtual environment di luar lokasi proyek agar jalur instalasi pada Windows tidak terlalu panjang. Jika environment `.rbxtm312` dari versi sebelumnya sudah sehat, langkah pembuatan ini boleh dilewati.

```powershell
py -3.12 -m venv "$env:USERPROFILE\.rbxtm312"
```

Instal library dari requirements:

```powershell
& "$env:USERPROFILE\.rbxtm312\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
```

Cek instalasi dan versi scikit-learn sebelum menjalankan dashboard:

```powershell
& "$env:USERPROFILE\.rbxtm312\Scripts\python.exe" -m pip check
& "$env:USERPROFILE\.rbxtm312\Scripts\python.exe" -c "import sklearn; import sklearn.utils; print(sklearn.__version__)"
```

Seharusnya pemeriksaan import menampilkan `1.8.0`. Instalasi pertama membutuhkan internet; model terlatih sudah tersedia di ZIP.

### 2. Menjalankan Streamlit

Dari folder proyek, jalankan:

```powershell
& "$env:USERPROFILE\.rbxtm312\Scripts\python.exe" -m streamlit run app.py
```

Buka Local URL yang ditampilkan (biasanya `http://localhost:8501`). Untuk menghentikan, tekan `Ctrl+C`. Setelah environment disiapkan, cukup jalankan perintah ini pada kunjungan berikutnya; tidak perlu menginstal ulang atau training ulang.

**Alternatif jika ingin mengaktifkan virtual environment:**

```powershell
& "$env:USERPROFILE\.rbxtm312\Scripts\Activate.ps1"
python -m streamlit run app.py
```

Jika PowerShell memblokir script aktivasi, gunakan perintah sebelumnya yang memanggil interpreter secara langsung; tidak perlu mengubah execution policy.

### 3. Jika muncul error dependensi

Jangan memakai kembali `.venv` lama yang mengalami `ModuleNotFoundError: No module named 'sklearn.utils'`. Jika environment `.rbxtm312` juga ternyata rusak, buat folder environment baru yang pendek, misalnya:

```powershell
py -3.12 -m venv "$env:USERPROFILE\.rbxtm312baru"
& "$env:USERPROFILE\.rbxtm312baru\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt
& "$env:USERPROFILE\.rbxtm312baru\Scripts\python.exe" -c "import sklearn.utils; import sklearn; print(sklearn.__version__)"
& "$env:USERPROFILE\.rbxtm312baru\Scripts\python.exe" -m streamlit run app.py
```

Jika masih gagal, periksa pesan terminal. Gunakan interpreter yang sama untuk pip dan Streamlit. Jangan mengganti versi scikit-learn, NumPy, SciPy dan joblib sembarangan karena model tersimpan bergantung pada versi paket. Font eksternal opsional; dashboard dapat memakai font bawaan jika offline.

### macOS/Linux

Dari folder proyek:

```bash
python3.12 -m venv "$HOME/.rbxtm312"
"$HOME/.rbxtm312/bin/python" -m pip install -r requirements.txt
"$HOME/.rbxtm312/bin/python" -m streamlit run app.py
```

## Dataset dan tahapan penelitian

Dataset: [Roblox App Reviews for Aspect-Based Sentiment Analysis (Multilingual ID/EN)](https://zenodo.org/records/17982361), 20.000 ulasan Google Play Store; lisensi CC BY 4.0. Salinan dataset: `dataset_roblox.csv`.

1. Data cleaning mengikuti penelitian awal (termasuk duplikat dan batas panjang). **Filter bahasa Inggris dihapus** sehingga ulasan yang terdeteksi Inggris tidak dibuang semata-mata karena bahasanya.
2. Case folding, cleaning, penggabungan frasa, normalisasi slang, stopword removal (negasi dipertahankan), stemming Sastrawi dan minimum 3 token tetap sama seperti awal. Tidak ada terjemahan ataupun stemmer Inggris baru; pendekatan sengaja dipertahankan untuk mengisolasi pengaruh filter.
3. TF-IDF unigram+bigram, min_df=2, max_df=0,85; LSA (TruncatedSVD 100 komponen) dan normalisasi L2.
4. K-Means global k=6, n_init=50, lima seed (42, 7, 13, 21, 99); model dipilih dari inertia terendah untuk k tetap.
5. Hanya cluster terbesar (global C5) direpresentasikan ulang menggunakan TF-IDF lokal + LSA lokal 100 komponen + normalisasi L2, lalu K-Means lokal k=2 dengan prosedur seed yang sama. Lima cluster global lain tidak diubah.
6. Aplikasi menggunakan hasil gabungan ini untuk eksplorasi dan prediksi. Rating, label sentimen, dan Aspect bukan fitur clustering.

## Revisi 1 — Tidak membuang ulasan Inggris

| Ukuran | Awal (filter) | Revisi (tanpa filter) |
|---|---:|---:|
| Setelah preprocessing | 7.364 | 7.685 |
| Dokumen berfitur global | 7.360 | 7.681 |
| ARI antar seed, k=6 | 0,9809 | 0,9926 |
| Silhouette, k=6 | 0,0952 | 0,0947 |
| Davies-Bouldin | 4,0149 | 3,9894 |
| Calinski-Harabasz | 189,4660 | 198,1426 |
| Coherence NPMI | 0,0888 | 0,0928 |
| Cluster terbesar (dari dokumen berfitur) | 39,18% | 40,12% |

321 ulasan tambahan terdeteksi Inggris masuk setelah preprocessing. Angka bukan jumlah seluruh ulasan yang mengandung bahasa Inggris; deteksi bahasa adalah indikator, bukan anotasi sempurna. Model global k=7 memenuhi batas cluster terbesar 40% tetapi ARI-nya lebih rendah (0,8315). Karena revisi kedua dapat menangani cluster besar, global k=6 dipilih untuk kestabilan.

## Revisi 2 — Memecah cluster terbesar

Eksperimen subclustering dilakukan pada tiga skenario, dengan k lokal=2–6:
- A: model awal filter bahasa, global k=6.
- B: tanpa filter bahasa, global k=6 (**model yang digunakan Streamlit**, lokal k=2).
- C: tanpa filter bahasa, global k=7 (uji sensitivitas).

Di skenario B, ARI lokal k=2 adalah 0,9829, lebih tinggi daripada k lokal 3–6. Parent C5 yang awalnya 3.082 ulasan menjadi 732 ulasan C5.0, 2.349 ulasan C5.1, dan 1 tidak teralokasi karena tidak punya fitur TF-IDF lokal. Cluster terbesar akhir menjadi sekitar 30,59% dari 7.680 dokumen teralokasi (30,58% jika memakai penyebut 7.681 dokumen berfitur global).

| Metrik global pada 7.680 dokumen berpasangan | Sebelum subclustering | Sesudah |
|---|---:|---:|
| Silhouette (↑) | 0,09477 | 0,09514 |
| Davies-Bouldin (↓) | 3,98923 | 4,27654 |
| Calinski-Harabasz (↑) | 198,15439 | 180,14208 |
| Coherence NPMI (↑) | 0,09275 | 0,09124 |
| Cluster terbesar | 40,12% | 30,59% |

Pemilihan model mempertimbangkan cakupan bahasa, kestabilan, keseimbangan distribusi, serta interpretasi. Model ini **bukan** yang terbaik pada seluruh metrik; silhouette lokal rendah (0,02689), sehingga topik subcluster masih tumpang tindih. Nilai di atas adalah evaluasi internal, bukan akurasi klasifikasi atau validasi pada data baru. ARI 0,9926 dan 0,9829 masing-masing adalah stabilitas global dan lokal, bukan ARI gabungan.

## Profil cluster akhir

| Kode hierarki | Interpretasi (ringkas) | Jumlah |
|---|---|---:|
| C0 | Item hilang & Robux tidak dikembalikan | 1.080 |
| C1 | Pujian: bagus & banyak map | 1.203 |
| C2 | Lag & performa | 550 |
| C3 | Pujian: seru & mabar | 1.274 |
| C4 | Bug & permintaan perbaikan | 492 |
| C5.0 | Pengalaman bermain & kendala | 732 |
| C5.1 | Campuran: akun, update & akses | 2.349 |
| | Total teralokasi | 7.680 |

Dari 7.685 dokumen, empat tidak memiliki fitur global dan satu tidak memiliki fitur lokal. Kelimanya dipertahankan dalam CSV final dengan status terpisah (cluster integer -1), tidak dimasukkan dalam tujuh cluster. ID integer 5 dan 6 pada CSV masing-masing mewakili C5.0 dan C5.1. Nama merupakan interpretasi manusia terhadap kata kunci dan ulasan wakil, bukan label asli dataset.

## Dashboard
- **Overview**: pipeline, distribusi dan rating tujuh cluster akhir.
- **Cluster Insights**: kata kunci, contoh ulasan, filter cluster/bahasa dan pencarian.
- **Prediction Lab**: masukkan teks Indonesia/Inggris atau CSV. Model melakukan preprocessing, prediksi global, dan prediksi lokal hanya bila masuk parent C5. Teks kurang dari tiga token atau tanpa fitur ditampilkan sebagai tidak teralokasi. Jarak centroid ditampilkan per tahap; jarak dua ruang fitur tidak sebanding dan bukan probabilitas.
- **Evaluation**: perbandingan filter bahasa, pemilihan k global, percobaan k lokal dan evaluasi global berpasangan. Heatmap Aspect hanyalah analisis setelah clustering.

## Struktur proyek

```text
README.md                  # Panduan, metode, hasil dan pengujian (satu dokumen)
app.py                     # Dashboard Streamlit, model final
preprocessing.py           # Preprocessing asli
final_model.py             # Inferensi global dan lokal
requirements.txt           # Dependensi aplikasi final
dataset_roblox.csv         # Data mentah: 20.000 ulasan
data/
  baseline/                # Hasil asli, termasuk assignment dan evaluasi
  revisi_tanpa_filter_bahasa/  # Revisi 1: semua k, tabel gabungan
  revisi_subclustering/        # Revisi 2: semua skenario dan k, tabel gabungan
  final/                   # Assignment, ringkasan dan Aspect dashboard
model/
  final/                   # Model k=6 + k lokal=2 dan cache stemming gabungan
  preprocessing_config.json
  stem_cache.json          # Cache awal untuk reproduksi eksperimen
notebook/
  FP_TM_Roblox.ipynb
  FP_TM_Roblox_Revisi_Tanpa_Filter_Bahasa.ipynb
  FP_TM_Roblox_Revisi_Subclustering.ipynb
scripts/
  requirements_revisi.txt
  train_final_model.py
  test_final_model.py
```

## Membaca hasil penelitian

Buka tiga notebook secara berurutan (baseline, revisi bahasa, subclustering). Semua memiliki output eksekusi tersimpan, termasuk grafik; tidak perlu menjalankan ulang hanya untuk melihat hasil.

| Folder | File yang paling penting |
|---|---|
| `data/baseline/` | `ulasan_clustered.csv`, `ringkasan_cluster.csv`, evaluasi asli |
| `data/revisi_tanpa_filter_bahasa/` | `evaluation.csv`, `perbandingan_metrik_k6.csv`, `ringkasan_cluster_all_k.csv`, `perpindahan_cluster_all_k.csv`, `distribusi_bahasa.csv`, `assignments_with_language.csv` |
| `data/revisi_subclustering/` | `evaluation_local_all.csv`, `evaluation_global_all.csv`, `ringkasan_subcluster_all_k.csv`, `hierarchy_assignments_all.csv`, `interpretasi_subcluster_k6.csv` |
| `data/final/` | `ulasan_clustered.csv`, `ringkasan_cluster.csv`, `cluster_vs_aspect.csv` |

Tabel gabungan memuat seluruh nilai k yang diuji. Pada revisi 1, gunakan kolom `k`; pada revisi 2, gunakan `skenario` dan `k_sub`. Pada `hierarchy_assignments_all.csv`, filter `is_parent=True` untuk mengambil anggota cluster terbesar saja. Kolom `hierarchy_k2` sampai `hierarchy_k6` menyimpan hasil pemecahan, dan `n_token` tetap tersedia. Untuk anggota parent, bagian setelah titik merupakan label subcluster; `tidak_teralokasi` menandai tanpa fitur lokal. `is_english` kosong pada skenario baseline karena tidak dicatat dalam assignment aslinya.

### Perubahan penataan file

- Panduan awal dan hasil pengujian digabung ke README ini.
- Ringkasan per-k, crosstab perpindahan, distribusi bahasa, dan assignment/evaluasi per skenario dilebur ke CSV gabungan. Seluruh hasil eksperimen tetap dapat difilter menurut skenario dan k.
- `preprocessed.csv` tidak disimpan terpisah karena kolom-kolomnya identik dengan bagian dari `assignments_with_language.csv`.
- Salinan PNG terpisah dihilangkan karena semua grafik tersimpan dalam output notebook. Evaluasi asli dipindah ke `data/baseline/`.
- Aplikasi, model, requirements baseline yang sudah tidak aktif, dan satu notebook arsip lama dihapus dari paket ringkas; baseline utama beserta hasilnya tetap ada. Model final tidak dilatih ulang hanya untuk merapikan paket. Versi ZIP sebelumnya tetap menyimpan arsip tersebut.
- Script pelatihan ulang dan pengujian dipindah ke `scripts/`; kode ekspor notebook revisi diselaraskan dengan tabel gabungan.
- Launcher otomatis dihapus. Streamlit sekarang dijalankan secara manual dari PowerShell/terminal dengan interpreter virtual environment yang sama untuk instalasi dan aplikasi.

## Reproduksi dan pengujian

Notebook revisi sudah memiliki output. Untuk eksekusi ulang riset, pasang `scripts/requirements_revisi.txt` di lingkungan Python 3.12 dan jalankan notebook revisi bahasa sebelum subclustering. Notebook baseline asli tetap dipertahankan. Untuk melatih ulang artefak terpilih dari CSV revisi yang tersedia, jalankan dari root proyek dengan lingkungan dashboard:

```bash
python scripts/train_final_model.py
python scripts/test_final_model.py
```

Script training memeriksa bahwa label global, hierarki final, dan inferensi cocok dengan assignment hasil notebook. Pengujian mencakup preprocessing ulang serta inferensi seluruh 7.685 dokumen.

### Hasil pengujian

| Pemeriksaan | Hasil |
|---|---|
| Fit global dan lokal pada salinan proyek setelah dirapikan | Lulus; assignment notebook cocok, model di ZIP tidak ditimpa |
| Preprocessing dan inferensi semua dokumen | 7.685/7.685 cocok |
| Prediksi batch CSV, input pendek/kosong, ekspor CSV | Lulus |
| Streamlit AppTest: 4 tab, prediksi, jelajah, filter Inggris | Lulus |
| Instalasi environment terpisah, pemeriksaan sklearn.utils dan model | Lulus di Linux Python 3.12 |
| Deteksi simulasi sklearn.utils hilang | Lulus; dependensi rusak terdeteksi |
| Wheel paket langsung Windows x64 Python 3.12 | Seluruh 9 paket tersedia |
| Konsolidasi data | Seluruh label hierarki, evaluasi dan crosstab terverifikasi |
| Pemanggilan manual interpreter environment, pemeriksaan import, server Streamlit dan AppTest | Lulus di Linux Python 3.12; endpoint health OK |

Contoh prediksi: `I lost my avatar items, please refund my Robux` → C0; `aku suka banget main roblox sama teman` → C5.0; `x` → tidak teralokasi karena token kurang.

Fitur TF-IDF global 9.248, lokal 4.587. Uji konsistensi pada data latihan bukan akurasi data baru. Pengujian environment dan aplikasi dilakukan di Linux dan ketersediaan wheel Windows diverifikasi; eksekusi Windows, tampilan visual di perangkat, dan pengunggahan CSV melalui browser belum diuji langsung.

Laporan penelitian awal belum diubah oleh pembaruan dashboard ini.
