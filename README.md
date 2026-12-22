# PneumoScan — Python & Deep Learning

Repositori Python untuk proyek UAS Deep Learning: notebook klasifikasi X-ray dada, eksperimen CNN dan transfer learning, serta layanan inferensi FastAPI. Model menghasilkan dua kelas: **NORMAL** dan **PNEUMONIA**.

Frontend Next.js tersedia di [https://github.com/Fanndev/PneumoScan-web](https://github.com/Fanndev/PneumoScan-web). Kedua repositori dapat diklon di folder terpisah dan terhubung melalui HTTP.

**Status:** prototipe penelitian untuk demo akademik, belum divalidasi untuk penggunaan klinis. Output dan metadata sesi notebook dibersihkan untuk publikasi; hasil historis dan evaluasi tersimpan pada laporan. Notebook asli lokal tetap utuh.

## Dataset dan Labeling

Dataset yang digunakan adalah [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), dengan label tingkat gambar berdasarkan folder:

- `NORMAL` → kelas **0**.
- `PNEUMONIA` → kelas **1**.

Label sudah tersedia dari dataset. Proyek membaca label tersebut untuk supervised learning, tanpa melakukan anotasi ulang oleh radiolog. Bounding box dan mask segmentasi belum tersedia; target proyek ini adalah klasifikasi seluruh gambar, bukan penentuan lokasi kelainan.

Pembagian pada manifest eksperimen lokal:

| Subset | NORMAL | PNEUMONIA | Total | Penggunaan |
|---|---:|---:|---:|---|
| Train | 1.068 | 3.104 | 4.172 | Melatih bobot model. |
| Selection | 136 | 385 | 521 | Memilih kandidat dan checkpoint. |
| Kalibrasi ambang | 137 | 386 | 523 | Menetapkan ambang keputusan. |
| Test pengembangan | 234 | 390 | 624 | Membandingkan hasil model setelah pilihan dikunci. |

Folder `train` sumber berisi 5.216 gambar dan dibagi menjadi train, selection, serta kalibrasi di atas. Folder `val` bawaan dataset berisi 16 gambar dan tidak digunakan sebagai validasi utama eksperimen lokal. Salinan folder dataset yang bersarang tidak digabungkan ke training.

## Alur Pengembangan dari Awal

```mermaid
flowchart TD
    A[Dataset X-ray berlabel] --> B[Pembagian train, selection, kalibrasi, dan test]
    B --> C[Preprocessing citra]
    C --> D[Training CNN dan transfer learning]
    D --> E[Pemilihan checkpoint pada selection]
    E --> F[Penetapan ambang pada kalibrasi]
    F --> G[Evaluasi pada test pengembangan]
    G --> H[Ekspor Keras, metadata, dan referensi inferensi]
    H --> I[Integrasi FastAPI dan Next.js]
    I --> J[Pengujian unggah dan prediksi melalui web]
```

1. **Menyiapkan data.** Citra dan label dibaca dari folder dataset; manifest menyimpan pembagian serta urutan sampel.
2. **Preprocessing.** Gambar dikonversi menjadi RGB, di-resize ke 224 × 224, di-cast ke `uint8`, kemudian di-resize ke 180 × 180 dan dinormalisasi menjadi `float32 / 255`. Pipeline ini mengikuti notebook. Normalisasi tambahan DenseNet berada di dalam model.
3. **Melatih model.** Eksperimen dimulai dari CNN pada notebook, dilanjutkan MobileNetV2 dan DenseNet121. Pelatihan menggunakan penanganan ketimpangan kelas. Augmentasi digunakan saat training dan nonaktif saat inferensi.
4. **Fine-tuning dan pemilihan.** Model aktif menggunakan DenseNet121 dengan fine-tuning pada 35 lapisan terakhir; BatchNormalization tetap dibekukan. Checkpoint dipilih menggunakan data selection.
5. **Kalibrasi keputusan.** Ambang ditetapkan pada subset kalibrasi dan tertanam dalam model. Kalibrasi ambang ini belum membuktikan bahwa skor merupakan probabilitas diagnosis.
6. **Evaluasi.** Prediksi dibandingkan dengan label dataset untuk menghitung metrik dan kesalahan per kelas. Kandidat lanjutan hanya dipromosikan jika memenuhi batas akurasi dan kedua jenis kesalahan yang ditetapkan.
7. **Ekspor dan integrasi.** Model disimpan sebagai `.keras`, dilengkapi metadata kelas/preprocessing dan referensi inferensi untuk memeriksa konsistensi pemuatan.
8. **Pengujian aplikasi.** Gambar dataset dikirim melalui endpoint website dan hasilnya dibandingkan dengan hasil evaluasi model.

## Hasil Model Aktif

Model aktif: **DenseNet121 dengan fine-tuning dan ambang dari kalibrasi**.

| Metrik | Hasil |
|---|---:|
| Akurasi test pengembangan | **90,71%** |
| Prediksi benar | 566 dari 624 gambar |
| Recall NORMAL | 79,91% |
| Recall PNEUMONIA | 97,18% |
| NORMAL salah menjadi PNEUMONIA | 47 dari 234 |
| PNEUMONIA salah menjadi NORMAL | 11 dari 390 |

Confusion matrix, dengan baris sebagai label dataset dan kolom sebagai prediksi:

| Label / Prediksi | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 187 | 47 |
| PNEUMONIA | 11 | 379 |

Eksperimen lanjutan mencakup fine-tuning tambahan dan gabungan checkpoint. Kandidat dengan akurasi 90,87% menurunkan PNEUMONIA yang terlewat menjadi 9, tetapi menaikkan kesalahan NORMAL menjadi 48. Kandidat tersebut tidak dipasang karena belum memenuhi syarat kedua jenis kesalahan secara bersamaan.

Angka **94,64%** yang ada pada notebook adalah hasil validasi historis, berbeda dari akurasi test model aktif. Test lokal sudah dipakai berulang selama pengembangan, sehingga angka di atas bukan pengujian eksternal baru atau bukti performa klinis.

## Struktur dan Menjalankan Backend

```text
Code python/       Notebook dan ekspor model Colab
backend/           FastAPI, script training, audit, dan pengujian
backend/models/    Tempat artefak model lokal, diabaikan Git
backend/reports/   Evaluasi dan dokumentasi eksperimen
dataset_uas_deeplearning/chest_xray/  Dataset lokal, diabaikan Git
```

Lingkungan pengembangan memakai Python 3.12 dan TensorFlow 2.21.0. Dari akar repositori, gunakan PowerShell:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Salin artefak `model_klasifikasi_pneumonia.keras`, `model_metadata.json`, dan `inference_reference.json` ke `backend/models/`. Model dan dataset tidak disertakan dalam Git dan belum memiliki tautan unduh publik di repositori ini. Tanpa artefak, endpoint status menjelaskan bahwa model belum tersedia. Panduan ekspor ada di [INTEGRASI_MODEL.md](INTEGRASI_MODEL.md).

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Status kesiapan dan versi model. |
| `POST /predict` | Unggah JPG/PNG sebagai multipart field `file`, maksimal 5 MB. |
| `GET /evaluation` | Evaluasi model yang versinya cocok dengan model termuat, serta progres training tanpa path mesin lokal. |
| `GET /docs` | Dokumentasi API interaktif FastAPI. |

## Training dan Reproduksi

Notebook `Code python/DeepLearning.ipynb` dapat dibuka di Colab; sel Kaggle meminta unggahan kredensial pengguna sendiri. Jangan menyertakan `kaggle.json` pada Git. Dataset diunduh dari sumber yang ditautkan di bagian dataset.

Untuk melatih baseline CNN lokal, dari folder `backend`:

```powershell
.\.venv\Scripts\python -u train_local.py
```

Perintah tersebut melatih **baseline CNN**, bukan merekonstruksi bobot DenseNet aktif secara identik. Script eksperimen `improve_model.py`, `improve_advanced.py`, `improve_joint.py`, `refine_model.py`, `combine_checkpoints.py`, dan `audit_dataset.py` menyimpan referensi ke run historis serta manifest/cache yang diperlukan untuk perbandingan yang sama. Direktori `reports/training-*` tidak dipublikasikan; script eksperimen historis memerlukan arsip run tersebut dan bukan perintah yang dapat langsung dijalankan setelah clone bersih. Semua script training dijalankan secara terpisah dari layanan inferensi.

## Pengujian

Dari folder `backend`:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-test.txt
.\.venv\Scripts\python -m unittest test_inference test_operating_point test_advanced_selection test_joint_selection test_reports -v
```

Tes kontrak menggunakan model kecil sementara, bukan model pengganti aplikasi dan bukan bukti akurasi klinis. `test_live_dataset.py` memerlukan model terlatih, dataset asli, dan frontend yang berjalan di port 3000.

## Dokumentasi

- [Integrasi dan ekspor model](INTEGRASI_MODEL.md)
- [Evaluasi model aktif](backend/reports/local_evaluation.json)
- [Perbandingan model](backend/reports/PERBANDINGAN_MODEL.md)
- [Eksperimen lanjutan](backend/reports/EKSPERIMEN_GABUNGAN.md)
- [Tahap dan kesiapan produksi](backend/reports/TAHAP_DAN_KESIAPAN_PRODUKSI.md)
- [Ringkasan audit data](backend/reports/dataset_audit.json)

## Batasan dan Pengembangan Berikutnya

Audit terhadap 5.840 gambar menemukan **9 kelompok duplikat identik antara train dan validasi**: enam melibatkan selection dan tiga melibatkan kalibrasi. Tidak ditemukan duplikat identik yang melibatkan test. Pembagian masih per gambar; pemisahan identitas pasien dan pemeriksaan citra yang diubah atau dikompresi ulang belum dituntaskan.

Prioritas pengembangan adalah memperbaiki duplikasi lintas split, memverifikasi pengelompokan pasien, meninjau kualitas label bersama ahli, membekukan pembagian baru, dan melakukan evaluasi pada data eksternal yang belum digunakan selama pengembangan.

Model hanya membedakan dua kelas, belum mendeteksi penyakit lain, lokasi kelainan, kualitas citra, maupun input non-X-ray. Skor model bukan probabilitas diagnosis dan label NORMAL bukan jaminan kesehatan. Untuk produksi, kontrol akses, pembatasan trafik, pengujian beban, pengelolaan data, pemantauan performa, dan validasi klinis masih perlu disiapkan.

## Anggota Kelompok

| No. | Nama | NIM |
|---|---|---|
| 1 | Mohamad Irfan Fadhlurrahman | 2301010162 |
| 2 | - | - |
| 3 | - | - |
| 4 | - | - |
