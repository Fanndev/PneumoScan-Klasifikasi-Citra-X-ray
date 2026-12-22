# Mengurangi PNEUMONIA yang terlewat dengan batas kesalahan NORMAL

Baseline awal permintaan: DenseNet121 `densenet121-plain-20261221T220743Z`. Pada 624 citra test pengembangan: akurasi 90,71%, NORMAL salah menjadi PNEUMONIA 47, PNEUMONIA salah menjadi NORMAL 11.

Syarat promosi yang diterapkan sekaligus:

- Akurasi lebih besar dari 90%.
- NORMAL salah menjadi PNEUMONIA paling banyak 47.
- PNEUMONIA salah menjadi NORMAL kurang dari 11.

## Percobaan ensemble

Run `training-joint-20261221T224011Z`, script `backend/improve_joint.py`.

54 spesifikasi kandidat dibandingkan pada 521 gambar selection, dari checkpoint DenseNet fine-tuned, empat head frozen DenseNet, dan MobileNetV2. Pemilihan mengutamakan FN PNEUMONIA terendah dengan FP NORMAL tidak melebihi baseline pada selection. Ambang ditetapkan terpisah pada 523 gambar kalibrasi dengan batas FP NORMAL yang sama dengan baseline, yaitu 1.

Terpilih gabungan probabilitas DenseNet fine-tuned 70% dan MobileNetV2 30%. Ini pemilihan gabungan checkpoint yang sudah dilatih, bukan training baru. Angka bobot dan ambang dikunci sebelum prediksi test dalam `selection_locked.json`.

| Metrik | Baseline | Kandidat ensemble |
|---|---:|---:|
| Selection: NORMAL salah | 0 | 0 |
| Selection: PNEUMONIA terlewat | 30 | 9 |
| Kalibrasi: NORMAL salah | 1 | 1 |
| Kalibrasi: PNEUMONIA terlewat | 16 | 6 |
| Akurasi test | 90,71% | 85,58% |
| Test: NORMAL salah | 47 | 88 |
| Test: PNEUMONIA terlewat | 11 | 2 |

Baris selection baseline dihitung dengan ambang final model aktif, sedangkan kandidat memakai ambang yang dioptimalkan pada selection. Angka ini mencatat langkah pemilihan, bukan perbandingan dengan ambang identik. Evaluasi kalibrasi dan test masing-masing menggunakan ambang final model yang bersangkutan.

**Tidak dipasang.** Kandidat menurunkan FN PNEUMONIA tetapi menaikkan FP NORMAL dan menurunkan akurasi test di bawah 90%. Pipeline tetap mempertahankan baseline; tidak menyesuaikan ambang menggunakan label test untuk mengejar angka target.

Perbedaan besar antara validasi dan test menunjukkan bahwa hasil validasi tidak cukup untuk menjamin perilaku pada data baru. Penyebab pasti belum dibuktikan. Audit pengelompokan pasien, duplikasi, perbedaan sumber citra, dan label diperlukan sebelum mengklaim generalisasi.

## Percobaan fine-tuning lanjutan

Script `backend/refine_model.py` melanjutkan checkpoint DenseNet awal selama dua epoch dengan learning rate 0,000005. Checkpoint dipilih berdasarkan loss selection berbobot kelas. Ambang dipilih pada kalibrasi dan promosi tetap menggunakan ketiga syarat di atas. Hasil akhirnya dicatat pada direktori run `training-refined-*`; model aktif harus diperiksa pada `local_evaluation.json`.

Run `training-refined-20261221T224630Z` memilih epoch tambahan pertama (loss selection 0,1302; epoch kedua 0,1326). Pada kalibrasi, FP NORMAL tetap 1 dan FN PNEUMONIA turun dari 16 menjadi 15. Pada test: akurasi **90,71%**, FP NORMAL **49**, FN PNEUMONIA **9**. **Tidak dipasang** karena FP NORMAL naik dari 47 menjadi 49.

## Gabungan checkpoint dengan bobot tetap

Script `backend/combine_checkpoints.py` mendefinisikan satu kandidat rata-rata 50:50 dari keluaran model awal dan hasil fine-tuning lanjutan, masing-masing dengan ambang yang sudah tertanam. Tidak ada pencarian bobot atau ambang baru. Protokol ditulis sebelum cache skor test dibaca. Kandidat harus lolos penjagaan kalibrasi sebelum test gabungan dihitung, dan tetap harus memenuhi ketiga syarat promosi.

Skor test gabungan dihitung dari rata-rata prediksi sumber yang sudah tersedia dengan urutan file dan label yang diperiksa. Model Keras menyimpan kedua jaringan CNN dan operasi rata-rata; hasil inferensi aktual pada contoh dari kedua kelas dibandingkan dengan skor cache. Prediksi web tetap menjalankan citra pengguna melalui jaringan, bukan membaca tabel nama berkas.

Gabungan 50:50 (`training-checkpoint-vote-20261221T230233Z`): akurasi **90,87%**, FP NORMAL **48**, FN PNEUMONIA **9**. **Tidak dipasang** karena FP NORMAL naik satu.

Varian konservatif (`training-conservative-vote-20261221T230535Z`, `combine_checkpoints.py --conservative`) menetapkan grid bobot checkpoint baru 0,125 / 0,25 / 0,5 / 0,75 sebelum membaca cache test. Aturannya memilih bobot terkecil yang menurunkan FN kalibrasi secara ketat tanpa menaikkan FP kalibrasi. Bobot 0,125 belum memperbaiki FN kalibrasi, sehingga terpilih bobot 0,25 (75% model awal + 25% checkpoint baru). Kalibrasi: FP 1, FN 15. Test: akurasi **90,71%**, FP NORMAL **48**, FN PNEUMONIA **10**. **Tidak dipasang** karena FP NORMAL masih naik satu.

## Hasil akhir dan model web

| Model | Akurasi test | NORMAL salah → PNEUMONIA | PNEUMONIA salah → NORMAL | Dipakai web |
|---|---:|---:|---:|---|
| DenseNet awal permintaan | 90,71% | 47 | 11 | **Ya, dipertahankan** |
| Ensemble DenseNet + MobileNet | 85,58% | 88 | 2 | Tidak |
| DenseNet fine-tuning lanjutan | 90,71% | 49 | 9 | Tidak |
| Gabungan checkpoint 50:50 | 90,87% | 48 | 9 | Tidak |
| Gabungan checkpoint 75:25 | 90,71% | 48 | 10 | Tidak |

**Belum ditemukan perbaikan yang memenuhi ketiga syarat sekaligus.** Model aktif tetap `densenet121-plain-20261221T220743Z`. Tidak ada kandidat baru yang dipromosikan. Artefak kandidat dan protokol disimpan agar percobaan dapat diperiksa; hasilnya tidak menggantikan laporan model aktif.

Prioritas berikutnya adalah memperbaiki 9 kelompok duplikat lintas train/validasi yang ditemukan audit, memverifikasi pengelompokan pasien dan label, membekukan split baru, lalu melatih serta mengevaluasi ulang. Menaikkan angka melalui penyesuaian pada label test lama tidak akan memberikan bukti generalisasi yang lebih kuat.

Semua hasil test di sini memakai kembali test pengembangan, bukan pengujian eksternal baru. Keputusan promosi berdasarkan test juga merupakan bagian dari siklus pengembangan.
