# AI Stress Detector

Aplikasi **Stress Checker berbasis Machine Learning** yang memperkirakan tingkat stres berdasarkan karakteristik gaya hidup dan kondisi pengguna, serta mengelompokkan topik keluhan dari jawaban teks bebas.

Proyek ini menggabungkan dua model klasifikasi:
1. **Prediksi tingkat stres** menggunakan data terstruktur seperti durasi tidur, kualitas tidur, aktivitas fisik, detak jantung, jumlah langkah, dan karakteristik pengguna.
2. **Klasifikasi konteks keluhan** menggunakan teks singkat yang ditulis pengguna, misalnya persoalan akademik, pekerjaan, keluarga, atau kesehatan.

> **Catatan penting:** Proyek ini merupakan demonstrasi/pembelajaran machine learning, bukan alat diagnosis medis atau psikologis. Hasil prediksi tidak menggantikan pemeriksaan maupun penilaian tenaga profesional.

---

## Daftar Isi

- [Gambaran Umum](#gambaran-umum)
- [Fitur](#fitur)
- [Alur Sistem](#alur-sistem)
- [Teknologi](#teknologi)
- [Struktur Repository](#struktur-repository)
- [Dataset](#dataset)
- [Model Machine Learning](#model-machine-learning)
- [Instalasi dan Menjalankan Aplikasi](#instalasi-dan-menjalankan-aplikasi)
- [Proses Pelatihan Ulang](#proses-pelatihan-ulang)
- [Format Input](#format-input)
- [Output dan Penyimpanan Log](#output-dan-penyimpanan-log)
- [Batasan dan Pengembangan](#batasan-dan-pengembangan)
- [Kontributor](#kontributor)

## Gambaran Umum

AI Stress Detector adalah aplikasi berbasis terminal (command-line) yang meminta pengguna mengisi informasi demografis sederhana, kebiasaan tidur, aktivitas fisik, detak jantung, jumlah langkah harian, kategori BMI, serta gangguan tidur. Pengguna juga dapat menuliskan hal yang sedang menjadi sumber tekanan atau beban pikiran.

Data terstruktur diproses oleh pipeline machine learning untuk menghasilkan salah satu dari tiga kategori tingkat stres: **Rendah**, **Sedang**, atau **Tinggi**. Jika model teks tersedia dan pengguna mengisi jawaban bebas, sistem juga mengklasifikasikan konteks keluhan tersebut.

Aplikasi kemudian menampilkan hasil prediksi, skor probabilitas tertinggi dari model, faktor yang dianggap berpengaruh (dengan SHAP apabila dapat dijalankan), serta saran umum sesuai kategori prediksi.

## Fitur

- **Input interaktif:** pengumpulan data melalui pertanyaan dan pilihan menu di terminal.
- **Prediksi tingkat stres:** klasifikasi tiga kelas menggunakan Random Forest.
- **Analisis teks opsional:** klasifikasi topik keluhan menggunakan TF-IDF dan Logistic Regression.
- **Interpretabilitas:** mencoba menghitung tiga fitur teratas menggunakan SHAP; aplikasi menyediakan fallback apabila proses interpretasi gagal.
- **Saran umum:** memberikan saran sederhana berdasarkan kategori prediksi.
- **Pencatatan hasil:** menyimpan input, hasil prediksi, dan confidence ke `logs.csv`.

## Alur Sistem

```text
Mulai
  |
  v
Pengguna mengisi data terstruktur
  |
  +----> Menulis keluhan (opsional)
  |
  v
Memuat model Random Forest
  |
  v
Pipeline preprocessing
(imputasi, scaling, One-Hot Encoding)
  |
  v
Prediksi tingkat stres
(Rendah / Sedang / Tinggi)
  |
  +----> Jika teks diisi dan model teks tersedia:
  |       TF-IDF -> Logistic Regression -> kategori keluhan
  |
  +----> SHAP (jika tersedia) untuk faktor yang berpengaruh
  |
  v
Menampilkan hasil dan saran umum
  |
  v
Menyimpan catatan ke logs.csv
  |
  v
Selesai
```

## Teknologi

| Komponen | Teknologi | Kegunaan |
| --- | --- | --- |
| Bahasa | Python | Implementasi aplikasi dan model |
| Manipulasi data | pandas, NumPy | Membaca dan mengolah dataset |
| Machine learning | scikit-learn | Pipeline preprocessing dan klasifikasi |
| Model utama | RandomForestClassifier | Prediksi kategori tingkat stres |
| Representasi teks | TfidfVectorizer | Mengubah teks menjadi fitur numerik |
| Model teks | LogisticRegression | Klasifikasi kategori keluhan |
| Interpretabilitas | SHAP | Mengestimasi kontribusi fitur pada prediksi |
| Penyimpanan model | pickle | Menyimpan dan memuat model hasil pelatihan |
| Penyimpanan log | CSV | Mencatat sesi prediksi |

## Struktur Repository

```text
AI-stress-detector/
├── chatbot.py                # Aplikasi interaktif untuk prediksi
├── train_model.py            # Pelatihan pipeline model utama dan opsi model teks
├── train_text_model.py       # Skrip pelatihan model teks mandiri
├── stress_level.csv          # Dataset untuk klasifikasi tingkat stres
├── text_stress_dataset.csv   # Dataset teks dan kategori keluhan
├── model.pkl                 # Artefak pipeline Random Forest
├── model_meta.pkl            # Metadata kolom numerik dan kategorikal
├── text_model.pkl            # Artefak vectorizer TF-IDF dan classifier teks
├── logs.csv                  # Riwayat input dan hasil prediksi
└── requirements.txt          # Dependensi Python
```

Artefak `.pkl` yang tersedia di repository merupakan model hasil pelatihan yang dapat dimuat oleh aplikasi. File `logs.csv` merupakan data riwayat penggunaan, bukan file sumber pelatihan model.

## Dataset

### 1. Dataset tingkat stres — `stress_level.csv`

Dataset ini digunakan oleh `train_model.py` untuk mempelajari hubungan fitur pengguna dengan label target `StressLevel`.

| Kolom | Keterangan |
| --- | --- |
| `Gender` | Jenis kelamin sesuai kategori pada dataset |
| `Occupation` | Kategori pekerjaan |
| `Age` | Usia |
| `SleepDuration` | Durasi tidur per hari |
| `QualityOfSleep` | Skor kualitas tidur |
| `PhysicalActivity` | Durasi aktivitas fisik |
| `HeartRate` | Detak jantung rata-rata |
| `DailySteps` | Jumlah langkah harian |
| `BMI` | Kategori BMI |
| `Disorder` | Kategori gangguan tidur |
| `StressLevel` | Label target: Rendah, Sedang, atau Tinggi |

Skrip pelatihan juga mendukung beberapa nama kolom alternatif berbahasa Indonesia, misalnya `Durasi tidur`, `Kualitas tidur`, dan `Aktivitas Fisik`, melalui fungsi normalisasi nama kolom.

### 2. Dataset teks — `text_stress_dataset.csv`

Dataset ini berisi dua kolom:

| Kolom | Keterangan |
| --- | --- |
| `text` | Pernyataan atau deskripsi singkat keluhan |
| `label` | Kategori konteks keluhan, seperti akademik, pekerjaan, keluarga, kesehatan, dan lainnya |

Dataset teks dipakai oleh skrip `train_text_model.py`. Pada skrip tersebut, teks diubah menjadi fitur TF-IDF dengan maksimum 500 fitur, lalu diklasifikasikan menggunakan Logistic Regression.

**Catatan implementasi:** `train_model.py` memiliki fungsi pelatihan model teks terintegrasi yang mencari kolom teks (`text`, `FreeText`, atau `free_text`) dan kolom target `text_label`. Sementara dataset mandiri `text_stress_dataset.csv` menggunakan target bernama `label`; untuk dataset tersebut gunakan `train_text_model.py`.

## Model Machine Learning

### Model utama: Random Forest

Model utama dibangun sebagai pipeline scikit-learn dengan tahapan berikut:

1. Memisahkan fitur (`X`) dan target (`StressLevel`).
2. Mengidentifikasi kolom numerik dan kategorikal.
3. Memproses fitur numerik dengan imputasi median dan StandardScaler.
4. Memproses fitur kategorikal dengan imputasi nilai `Unknown` dan One-Hot Encoding.
5. Melatih `RandomForestClassifier` dengan 200 estimator dan `random_state=42`.
6. Membagi data menjadi data latih dan validasi dengan rasio 80:20, stratifikasi berdasarkan label, dan `random_state=42`.
7. Menampilkan accuracy dan classification report pada data validasi.
8. Menyimpan pipeline ke `model.pkl` serta daftar kolom numerik/kategorikal ke `model_meta.pkl`.

### Model teks: TF-IDF + Logistic Regression

Model teks mengubah teks menjadi representasi TF-IDF dengan konfigurasi `max_features=500` pada `train_text_model.py`, kemudian melatih Logistic Regression. Pasangan vectorizer dan classifier disimpan bersama ke `text_model.pkl`.

Pada aplikasi, hasil model teks merupakan **kategori konteks keluhan**, bukan tingkat stres kedua. Keduanya memiliki fungsi dan label yang berbeda.

### Confidence dan interpretasi

Nilai yang ditampilkan sebagai confidence adalah probabilitas kelas tertinggi dari `predict_proba()`. Angka tersebut bukan jaminan bahwa prediksi benar dan tidak boleh ditafsirkan sebagai ukuran kepastian klinis.

Aplikasi mencoba memakai `shap.TreeExplainer` pada classifier Random Forest untuk menampilkan tiga fitur dengan nilai kontribusi absolut terbesar. Jika SHAP tidak dapat digunakan, aplikasi menampilkan daftar faktor fallback yang telah ditentukan di kode.

## Instalasi dan Menjalankan Aplikasi

### Prasyarat

- Python 3.9 atau lebih baru (disarankan menggunakan environment terisolasi).
- pip.
- Seluruh file repository, termasuk artefak model `model.pkl`.

### 1. Clone repository

```bash
git clone https://github.com/RafieFirman/AI-stress-detector.git
cd AI-stress-detector
```

### 2. Buat virtual environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Instal dependensi

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Jalankan aplikasi

```bash
python chatbot.py
```

Pastikan `model.pkl` berada di direktori kerja yang sama dengan `chatbot.py`. Model teks bersifat opsional; apabila `text_model.pkl` tidak tersedia, aplikasi tetap dapat menjalankan prediksi tingkat stres utama.

## Proses Pelatihan Ulang

### Melatih model utama

Pastikan `stress_level.csv` tersedia di direktori root, lalu jalankan:

```bash
python train_model.py
```

Skrip akan melatih pipeline Random Forest, mencetak metrik evaluasi validasi, dan menghasilkan:

- `model.pkl`
- `model_meta.pkl`

Skrip juga mencoba melatih model teks terintegrasi hanya jika dataset utama memiliki kolom teks dan `text_label`.

### Melatih model teks mandiri

Untuk melatih model teks dari `text_stress_dataset.csv`, jalankan:

```bash
python train_text_model.py
```

Skrip ini akan menghasilkan atau menggantikan `text_model.pkl`.

> Jalankan pelatihan ulang di environment dengan versi dependensi yang kompatibel. Model disimpan menggunakan pickle, sehingga file model sebaiknya hanya dimuat dari sumber yang tepercaya. Perubahan versi scikit-learn dapat memengaruhi kompatibilitas artefak model.

## Format Input

Ketika aplikasi dijalankan, pengguna diminta mengisi:

| Input | Format |
| --- | --- |
| Jenis kelamin | Laki-Laki / Perempuan |
| Pekerjaan | Pilihan kategori pekerjaan yang tersedia pada aplikasi |
| Usia | Bilangan tahun |
| Durasi tidur | Jam per hari |
| Kualitas tidur | Skor 1–10 |
| Aktivitas fisik | Menit per minggu |
| Detak jantung | BPM |
| Langkah harian | Jumlah langkah |
| Kategori BMI | Kurus / Normal / Gemuk / Obesitas / Unknown |
| Gangguan tidur | Sleep Apnea / Insomnia / Narcolepsy / Restless Leg Syndrome / None |
| Keluhan teks | Teks bebas, opsional |

Masukkan nilai numerik sesuai satuan dan rentang yang diminta. Implementasi saat ini belum memiliki validasi rentang yang lengkap untuk semua input numerik.

## Output dan Penyimpanan Log

Setelah prediksi, aplikasi menampilkan:

- kategori tingkat stres;
- probabilitas tertinggi yang dihasilkan model;
- tiga faktor teratas dari proses SHAP atau fallback;
- kategori konteks keluhan jika teks diisi dan model teks tersedia;
- saran umum sesuai kategori tingkat stres.

Setiap sesi disimpan ke `logs.csv` dengan kolom timestamp, data input pengguna, teks bebas, hasil prediksi, dan confidence.

**Privasi:** `logs.csv` dapat berisi informasi pribadi atau keluhan sensitif. Jangan mengunggah log penggunaan nyata ke repository publik. Untuk penggunaan lebih lanjut, pertimbangkan penyimpanan lokal yang terlindungi, penghapusan identitas, pembatasan akses, dan persetujuan pengguna.

## Batasan dan Pengembangan

Beberapa hal yang perlu diperhatikan pada implementasi saat ini:

- Model menghasilkan estimasi berdasarkan dataset yang digunakan untuk pelatihan. Kualitas dan keterwakilan dataset sangat memengaruhi hasil.
- Confidence adalah probabilitas keluaran model, bukan akurasi prediksi pada individu.
- Kategori keluhan teks tidak mengukur tingkat keparahan stres.
- Input numerik belum dilengkapi validasi rentang dan penanganan kesalahan input yang menyeluruh.
- Penjelasan SHAP bergantung pada kompatibilitas versi library serta struktur pipeline.
- Log yang telah ada dapat memuat variasi label keluaran dari versi eksperimen sebelumnya; jangan langsung menggunakannya sebagai data latih tanpa proses pembersihan dan standarisasi.
- Aplikasi saat ini berjalan melalui terminal dan belum menyediakan antarmuka web/mobile maupun autentikasi pengguna.

Ide pengembangan selanjutnya:

- menambahkan validasi input dan penanganan exception;
- membuat evaluasi model yang lebih lengkap, termasuk confusion matrix dan macro F1-score;
- menguji generalisasi dengan data independen dan mengaudit potensi bias;
- memisahkan konfigurasi, kode aplikasi, data, dan artefak model ke direktori khusus;
- memperbaiki pipeline pelatihan agar dataset teks mandiri dan terintegrasi memakai skema label yang konsisten;
- menambahkan antarmuka web dan kontrol privasi untuk data pengguna.

## Kontributor

**Rafie Firman** — pengembangan aplikasi dan implementasi machine learning.

Repository: [RafieFirman/AI-stress-detector](https://github.com/RafieFirman/AI-stress-detector)

---

<p align="center">
  Dibuat sebagai proyek pembelajaran dan eksperimen machine learning.
</p>
