# Integrasi Model PneumoScan

Frontend: https://github.com/Fanndev/PneumoScan-web

Backend, notebook, dan training: repositori Python ini.

## Ekspor dari Colab

Jalankan sel ekspor pada bagian akhir `Code python/DeepLearning.ipynb` setelah model selesai dilatih, atau salin `Code python/export_pneumoscan_colab.py` ke runtime Colab yang masih mempunyai variabel `model`. Jangan menjalankan ulang sel pembentuk model bila hanya ingin mengekspor bobot yang sudah dilatih.

Paket ekspor berisi:

```text
model_klasifikasi_pneumonia.keras
model_metadata.json
inference_reference.json
```

Ekspor memeriksa konsistensi model sebelum/sesudah disimpan. Referensi sintetis merupakan uji interoperabilitas, bukan pengukuran akurasi.

Untuk mengekspor `.keras` saja:

```python
from google.colab import files
model.save('/content/model_klasifikasi_pneumonia.keras')
files.download('/content/model_klasifikasi_pneumonia.keras')
```

Paket tiga artefak lebih disarankan agar kelas, preprocessing, checksum, dan referensi dapat diperiksa. Jika runtime sudah hilang dan tidak ada checkpoint tersimpan, bobot tidak dapat dipulihkan dari output notebook; training harus diulang. Ekspor baseline notebook tidak otomatis menghasilkan DenseNet dengan metrik yang sama seperti laporan lokal.

## Menjalankan Dua Repo

1. Salin ketiga artefak ke `backend/models/` di repo Python. Jangan mencampur ekspor dari run berbeda.
2. Ikuti setup Python di README, lalu jalankan FastAPI di `127.0.0.1:8000`.
3. Periksa `/health`; `ready: true` menunjukkan model termuat.
4. Di repo web, isi `.env.local` dengan `INFERENCE_API_URL=http://127.0.0.1:8000`, lalu jalankan `npm run dev`.
5. Buka `/analisis`, periksa koneksi model, unggah citra, dan pilih **Analisis citra**.

Layanan membaca laporan dari `backend/reports/`. `/evaluation` hanya mengembalikan evaluasi yang cocok dengan model aktif; laporan historis tetap dapat dibaca di GitHub. Progres training tidak menyertakan path mesin lokal.

## Kontrak Model

- Input: `(None, 180, 180, 3)`, float pada rentang 0–1.
- Output: `(None, 2)`, skor valid dengan urutan `[NORMAL, PNEUMONIA]`.
- Pipeline: RGB → resize 224 → uint8 → resize 180 → float32 / 255.
- Augmentasi nonaktif saat inferensi; normalisasi tambahan dan ambang model aktif berada di dalam `.keras`.
- Model dimuat menggunakan Keras `safe_mode=True`; jika metadata/referensi tersedia, kecocokannya diperiksa.

`MODEL_PATH`, `MODEL_VERSION`, dan `REPORTS_DIR` dapat diatur melalui environment backend. Bila menggunakan model sendiri, perbarui laporan evaluasi bersama artefak agar halaman penelitian menampilkan metrik versi yang benar.

Status `model_missing` berarti artefak belum ada, `model_invalid` berarti validasi/pemuatan gagal, dan `backend_offline` pada web berarti layanan tidak dapat dijangkau. File model baru diperiksa saat status atau prediksi dipanggil.
