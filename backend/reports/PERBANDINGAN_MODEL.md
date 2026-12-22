# Model aktif PneumoScan: target di atas 90% tercapai

Model aktif: `densenet121-plain-20261221T220743Z`.

Pembaruan eksperimen berikutnya: model ini tetap aktif. Kandidat lanjutan belum memenuhi syarat gabungan akurasi >90%, kesalahan NORMAL tidak naik, dan PNEUMONIA terlewat turun. Hasil lengkap dan kandidat yang tidak dipasang ada di [EKSPERIMEN_GABUNGAN.md](EKSPERIMEN_GABUNGAN.md). Audit baru menemukan 9 kelompok duplikat identik antara train dan validasi; lihat [TAHAP_DAN_KESIAPAN_PRODUKSI.md](TAHAP_DAN_KESIAPAN_PRODUKSI.md). Angka di bawah tetap hasil pengembangan pada split lama.
Arsitektur: DenseNet121 ImageNet, citra asli, classifier MLP berbobot kelas. Head dilatih 44 epoch (checkpoint head 37), disusul 1 epoch fine-tuning pada 35 lapisan terakhir dengan BatchNormalization tetap dibekukan. Varian kontras dan gabungan fitur ikut diuji pada validasi, tetapi bukan model yang terpilih.

## Perbandingan pada 624 gambar test yang sama

| Metrik | MobileNetV2 sebelumnya | DenseNet121 aktif |
|---|---:|---:|
| Akurasi | 87.02% | **90.71%** |
| NORMAL salah → PNEUMONIA | 78 | **47** |
| PNEUMONIA salah → NORMAL | 3 | 11 |

Target `accuracy > 0.90` tercapai: **566 dari 624** prediksi benar. Kesalahan NORMAL turun **39.74%** dibanding model sebelumnya. Tradeoff: PNEUMONIA yang terlewat naik dari 3 menjadi 11. Recall PNEUMONIA tetap 97.18%.

| Label asli / Prediksi | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 187 | 47 |
| PNEUMONIA | 11 | 379 |

| Kelas | Precision | Recall | F1-score |
|---|---:|---:|---:|
| NORMAL | 94.44% | 79.91% | 86.57% |
| PNEUMONIA | 88.97% | 97.18% | 92.89% |

## Protokol dan pemilihan

- Train 4.172 gambar, selection 521 gambar, kalibrasi 523 gambar. Pembagian sama dengan eksperimen sebelumnya.
- Kandidat: head linear citra asli, MLP citra asli, MLP kontras, MLP gabungan, serta kandidat fine-tuned.
- Checkpoint dipilih pada validasi. Perbandingan kandidat memprioritaskan recall NORMAL dengan recall PNEUMONIA minimal 95% pada data selection.
- Ambang final ditetapkan terpisah di kalibrasi, tidak memakai prediksi test. Margin logit final: -0.34757249; ekuivalen raw skor PNEUMONIA 0.41397121 untuk model ini.
- Margin dipakai agar softmax yang mendekati 0 atau 1 tidak kehilangan presisi saat mencari ambang.
- Pilihan model dan ambang dikunci di `selection_locked.json` sebelum test diprediksi.
- Penyesuaian bias logit tertanam di `.keras`; web tetap menggunakan argmax dua skor. Tidak ada penentuan hasil berdasarkan nama file atau folder label.
- Pipeline dasar tetap RGB → resize 224 → uint8 → resize 180 → float32 / 255. Di dalam model terdapat resize kembali ke 224 dan normalisasi ImageNet DenseNet. Augmentasi nonaktif ketika inferensi.

## Artefak dan verifikasi

Model, metadata, dan referensi inferensi terpasang di `backend/models`. Run terpilih: `training-densenet-20261221T220743Z`; cadangan MobileNetV2 berada dalam subfolder `baseline`.

- Build produksi dan ESLint lolos.
- 14 tes backend, pemilihan ambang, dan interoperabilitas preprocessing lolos.
- Pengujian endpoint live tersimpan di `live_api_test.json`.
- Prediksi seluruh gambar test tersimpan di `test_predictions.csv`.
- Beranda kini mengambil akurasi test model aktif dari laporan ini, bukan angka validasi historis notebook.

## Batasan

Masih ada 47 dari 234 NORMAL yang salah diprediksi PNEUMONIA. Pada 390 PNEUMONIA, 11 salah diprediksi NORMAL. Ini perbandingan pengembangan pada test set yang telah dipakai sebelumnya, bukan pengujian eksternal baru. Validasi dibagi per gambar, belum per pasien. Skor softmax sesudah koreksi ambang bukan probabilitas diagnosis yang terkalibrasi.

Reproduksi:

```powershell
cd "backend"
.\.venv\Scripts\python -u improve_advanced.py --fine-epochs 1
```

Fitur citra asli pada run ini dipakai ulang dari cache run `training-densenet-20261221T220019Z` melalui `--features-from`; manifest split dan bentuk cache diperiksa sebelum digunakan. Waktu run lanjutan sekitar 18.6 menit, di luar ekstraksi citra asli yang disimpan lebih dahulu.

Referensi: [Keras DenseNet](https://keras.io/api/applications/densenet/), [Keras transfer learning](https://keras.io/guides/transfer_learning/).
