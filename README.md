# Pengaruh Kompresi JPEG terhadap Kinerja Klasifikasi Penyakit Daun Tomat Menggunakan CNN

**Proyek Akhir KEB1412 Visi Komputer · Kelompok 4, Paralel 2 · IPB University · 2026/2027**

Seberapa kecil ukuran file foto daun tomat dapat dibuat tanpa mengurangi kemampuan model mengenali penyakit? Kami melatih satu *Convolutional Neural Network* (CNN) dan mengujinya pada tiga versi dari 135 foto yang sama.

**Temuan utama** — JPEG q70 menghemat 86,1% ruang dibandingkan PNG acuan. CNN menjawab benar pada 110 dari 135 foto, dibandingkan 109 pada PNG. Pada q20, hanya 85 prediksi yang benar dan 27 dari 45 daun sehat diklasifikasikan sebagai sakit.

## Cara menjalankan di Google Colab

1. Unduh `P2_K4_Project Akhir Visi Komputer.ipynb` dan `data.zip` dari repositori. Jika mengunduh seluruh repositori sebagai ZIP, ekstrak arsip luarnya dan biarkan `data.zip` tetap utuh.
2. Buka [Google Colab](https://colab.research.google.com/) dan unggah berkas `.ipynb`. Gunakan sesi baru agar notebook membaca pembagian data yang benar. GPU bersifat opsional.
3. Jalankan sel kode pertama di bagian **0. Setup**. Saat pemilih berkas muncul, pilih `data.zip`. Notebook mengekstrak data dan mencari `splits.csv` secara otomatis.
4. Jalankan sel berikutnya secara berurutan. Pastikan tabel pembagian menunjukkan 630 foto latih, 135 validasi, dan 135 uji. Bagian 7b memerlukan koneksi internet untuk mengambil [peta identitas daun](https://github.com/spMohanty/PlantVillage-Dataset/blob/master/leaf-map.json) jika belum tersedia.
5. Jalankan sel terakhir sebelum menutup sesi untuk mengunduh `outputs_proyek3.zip`. Untuk menyimpan tiga versi foto uji, aktifkan juga baris unduhan opsional di bagian 10.

### Lingkungan eksperimen

Versi yang tercatat pada eksekusi kelompok adalah Python 3.13.18, TensorFlow 2.21.0, NumPy 2.4.6, pandas 2.2.3, Pillow 13.0.0, scikit-image 0.25.2 dan scikit-learn 1.6.1. Notebook juga memakai Matplotlib untuk grafik dan SciPy untuk uji statistik. Hasil pelatihan ulang dapat sedikit berbeda antarlingkungan.

## Dataset dan pembagian

Sumber gambar berasal dari [PlantVillage di Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset/data). Arsip `data.zip` memuat 4.500 gambar sumber dalam folder `DATA TRAIN/` dan `DATA VAL/`, serta berkas `splits.csv`. Setelah menyisihkan 14 duplikat identik, kelompok memilih 900 foto secara seimbang.

| Kelas | Latih | Validasi | Uji | Total |
|---|---:|---:|---:|---:|
| Healthy (sehat) | 210 | 45 | 45 | 300 |
| Early blight (hawar awal) | 210 | 45 | 45 | 300 |
| Late blight (hawar akhir) | 210 | 45 | 45 | 300 |
| **Total** | **630** | **135** | **135** | **900** |

> Gunakan kolom `split` dalam `splits.csv` untuk menentukan fungsi setiap foto. Nama folder mengikuti susunan sumber. Pembagian eksperimen dilakukan ulang secara berstrata dengan seed 42.

## Rancangan eksperimen

- **Masukan** berupa citra RGB 256 × 256 piksel. Model membagi nilai piksel dengan 255.
- **Ekstraksi fitur** menggunakan tiga blok Conv2D dengan 32, 64, dan 128 filter berukuran 3 × 3. Setiap blok memakai ReLU dan max pooling.
- **Klasifikasi** menggunakan global average pooling, Dense 128 dan 64 dengan ReLU, lalu softmax tiga kelas. Model memiliki 118.211 parameter.
- **Pelatihan** menggunakan Adam dengan laju belajar 0,001, sparse categorical cross-entropy, batch 32 dan maksimal 30 epoch. Pelatihan berhenti pada epoch 26 dan memulihkan bobot epoch 21 dengan loss validasi terendah.
- **Pengujian** memakai bobot yang sama untuk E1, E2, dan E3. Foto sumber sudah berformat JPEG. E1 menyimpan piksel hasil pembacaan sumber sebagai PNG tanpa kehilangan tambahan. E2 dan E3 dibuat secara terpisah dari piksel yang sama.

## Hasil utama

| Skenario | KB per foto | PSNR (dB) | SSIM | Benar | Akurasi | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| E1 · PNG acuan | 116,58 | ∞ | 1,0000 | 109/135 | 80,74% | 0,8003 |
| **E2 · JPEG q70** | **16,18** | **39,60** | **0,9886** | **110/135** | **81,48%** | **0,8072** |
| E3 · JPEG q20 | 5,10 | 26,03 | 0,6828 | 85/135 | 62,96% | 0,6223 |

PSNR dan SSIM mengukur kualitas citra terhadap PNG acuan. Akurasi menunjukkan proporsi prediksi benar. Macro-F1 merata-ratakan F1 ketiga kelas dengan bobot yang sama.

- **q70** menghasilkan satu tambahan prediksi benar. Uji McNemar eksak tidak menemukan perbedaan akurasi yang signifikan terhadap E1 (p = 1,0000).
- **q20** mengubah 32 prediksi benar menjadi salah dan 8 prediksi salah menjadi benar (p ≈ 0,0002). Recall kelas sehat turun dari 100% menjadi 40%.
- **Pilihan kualitas** didasarkan pada pengujian 11 nilai q dari 95 hingga 5. Kelompok merekomendasikan q70 untuk kondisi ini. Penghematan 86,1% dihitung terhadap PNG acuan. JPEG sumber sendiri rata-rata berukuran 16,4 KB pada keseluruhan 900 foto.

## Keluaran notebook

| Berkas dalam folder `outputs/` | Isi |
|---|---|
| `cnn_dasar.keras` | Model dengan bobot terbaik |
| `hasil_E1_E3.csv` | Ringkasan tiga eksperimen utama |
| `prediksi_per_citra.csv` | Hasil tiap foto untuk mencocokkan perubahan prediksi |
| `sapuan_kualitas_jpeg.csv` | Perbandingan 11 tingkat kualitas JPEG |
| `uji_mcnemar.csv` dan `ci_accuracy_bootstrap.csv` | Uji berpasangan dan interval kepercayaan akurasi |
| `cek_kebocoran_daun.csv` | Pemeriksaan identitas daun lintas kelompok data |
| `figures/` dan `run_info.json` | Grafik, konfigurasi dan versi perangkat lunak |

## Keterbatasan

Eksperimen memakai satu pelatihan dan foto berlatar terkendali. Dari 96 foto uji yang berhasil dipetakan ke identitas daun, 35 berasal dari daun yang juga muncul dalam data latih. Evaluasi lanjutan perlu memisahkan data berdasarkan identitas daun dan menguji pilihan q70 pada foto lapangan independen.

## Anggota dan kontribusi

| Anggota | Kontribusi |
|---|---|
| Muhammad Abrar Anggoro Putra | Koordinasi, rumusan masalah, integrasi laporan dan pemilihan kualitas JPEG |
| Dennise Patricia Ibrahim | Verifikasi sumber, deduplikasi, pembagian dan eksplorasi data |
| Raffi Putra Berlian | Kompresi JPEG, pengukuran kualitas dan analisis artefak |
| Gian Padang Andrury Asbi | Implementasi dan pelatihan CNN, kurva belajar, akurasi, macro-F1 dan confusion matrix |
| Widya Aulianti | Analisis kesalahan per foto, visualisasi dan penyusunan slide |
