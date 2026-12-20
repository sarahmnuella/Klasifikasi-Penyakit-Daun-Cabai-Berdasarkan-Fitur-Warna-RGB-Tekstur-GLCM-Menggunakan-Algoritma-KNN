# 🌿 Klasifikasi Penyakit Daun Cabai Menggunakan RGB, GLCM, dan KNN

## Deskripsi

Project ini merupakan implementasi klasifikasi penyakit daun cabai menggunakan teknik pengolahan citra digital dan machine learning. Metode yang digunakan menggabungkan ekstraksi fitur warna RGB (Red, Green, Blue) dan fitur tekstur GLCM (Gray Level Co-occurrence Matrix), kemudian diklasifikasikan menggunakan algoritma K-Nearest Neighbor (KNN).

Sistem ini dikembangkan dalam bentuk aplikasi berbasis web menggunakan Streamlit untuk membantu mengidentifikasi kondisi daun cabai berdasarkan citra yang diunggah.

## 🎯 Tujuan

- Mengidentifikasi kondisi daun cabai berdasarkan citra digital.
- Mengekstraksi fitur warna menggunakan RGB.
- Mengekstraksi fitur tekstur menggunakan GLCM.
- Mengimplementasikan algoritma KNN untuk klasifikasi.
- Menampilkan hasil prediksi penyakit daun cabai melalui aplikasi interaktif.

## 🏷️ Kelas Klasifikasi

Sistem menggunakan lima kelas klasifikasi:

1. Daun Sehat
2. Daun Keriting
3. Bercak Daun
4. Serangan Kutu Putih
5. Daun Menguning

## ⚙️ Metodologi

### 1. Preprocessing Citra
- Membaca citra daun cabai.
- Melakukan center cropping.
- Mengubah ukuran citra menjadi 100 × 100 piksel.
- Mengubah citra RGB menjadi grayscale untuk ekstraksi fitur tekstur.

### 2. Ekstraksi Fitur RGB

Mengambil tiga fitur warna utama:
- Red (R)
- Green (G)
- Blue (B)

### 3. Ekstraksi Fitur GLCM

Mengambil empat fitur tekstur:
- Energy
- Contrast
- Homogeneity
- Correlation

Total fitur yang digunakan adalah tujuh fitur, terdiri dari tiga fitur RGB dan empat fitur GLCM.

### 4. Normalisasi

Menggunakan Min-Max Scaling untuk menyamakan rentang nilai fitur sebelum proses klasifikasi.

### 5. Klasifikasi KNN

Menggunakan algoritma K-Nearest Neighbor dengan perhitungan jarak Euclidean untuk menentukan kelas berdasarkan tetangga terdekat.

### 6. Evaluasi Model

Evaluasi dilakukan menggunakan:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

## 🛠️ Teknologi

- Python
- Streamlit
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Pillow

## 📂 Struktur Repository

```text
Klasifikasi-Penyakit-Daun-Cabai/
│
├── .streamlit/          # Konfigurasi aplikasi Streamlit
├── artifacts/           # Artefak hasil training model
├── assets/              # Aset pendukung aplikasi
├── data/                # Dataset daun cabai
├── preview/             # Preview tampilan aplikasi
│
├── app.py               # Aplikasi utama Streamlit
├── pipeline.py          # Pipeline preprocessing dan ekstraksi fitur
├── train_model.py       # Proses training model KNN
├── requirements.txt     # Daftar dependencies
└── README.md            # Dokumentasi project
```

## 🚀 Instalasi dan Menjalankan Project

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/NAMA-REPOSITORY.git
```

### 2. Masuk ke Direktori Project

```bash
cd NAMA-REPOSITORY
```

### 3. Buat Virtual Environment (Opsional)

```bash
python -m venv .venv
```

Aktifkan virtual environment:

Windows:
```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Jalankan Aplikasi

```bash
streamlit run app.py
```

Aplikasi akan berjalan melalui browser menggunakan alamat lokal yang diberikan oleh Streamlit.

## 📌 Fitur Aplikasi

- Upload citra daun cabai.
- Menampilkan tahapan preprocessing citra.
- Menampilkan hasil ekstraksi fitur warna dan tekstur.
- Melakukan klasifikasi menggunakan KNN.
- Menampilkan hasil prediksi kelas penyakit.
- Menampilkan informasi tetangga terdekat sebagai dasar keputusan klasifikasi.

## 👩‍💻 Pengembangan

Project ini dikembangkan sebagai implementasi pengolahan citra digital dan machine learning untuk klasifikasi penyakit daun cabai.

**Metode:** RGB + GLCM + K-Nearest Neighbor (KNN)

**Platform:** Python & Streamlit
