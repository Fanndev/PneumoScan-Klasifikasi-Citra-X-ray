# Tahap dan kesiapan PneumoScan

Status: **prototipe penelitian yang sudah terintegrasi ke web**, layak untuk demo UAS dan portofolio lokal. **Belum siap produksi klinis.** Build dengan mode produksi Next.js tidak sama dengan validasi produk medis.

## Labeling dan data

- Dataset lokal memakai folder `dataset_uas_deeplearning/chest_xray` terluar. Salinan folder bersarang tidak digabungkan ke training.
- Label tersedia dari folder `NORMAL` dan `PNEUMONIA`, dibaca menjadi kelas 0 dan 1. Ini supervised image classification, bukan diagnosis yang dilabeli oleh aplikasi.
- Kita belum melakukan anotasi klinis baru atau audit label oleh radiolog. Keberadaan label tidak menjamin semua label benar.
- Tidak ada bounding box atau mask segmentasi. Keduanya bukan syarat untuk target klasifikasi tingkat gambar, tetapi model ini tidak memberikan lokasi lesi.
- Folder train berisi 5.216 gambar: 1.341 NORMAL dan 3.875 PNEUMONIA. Dibagi menjadi 4.172 train (1.068 NORMAL dan 3.104 PNEUMONIA) dan 1.044 validasi; validasi dibagi lagi menjadi 521 selection (136 NORMAL / 385 PNEUMONIA) dan 523 kalibrasi (137 NORMAL / 386 PNEUMONIA).
- Folder test: 624 gambar, terdiri dari 234 NORMAL dan 390 PNEUMONIA. Folder val resmi hanya 16 gambar dan bukan set validasi utama eksperimen ini.
- Manifest menyimpan urutan citra dan label. Pembagian masih per gambar, belum memastikan pemisahan per pasien. Audit 5.840 citra berhasil mendekode seluruh gambar. Pemeriksaan hash berkas menemukan 30 kelompok duplikat identik, termasuk 9 kelompok lintas split: 6 antara train dan selection, 3 antara train dan kalibrasi. Tidak ditemukan duplikat identik yang melibatkan test. Ini menunjukkan kebocoran citra identik pada validasi yang perlu diperbaiki dalam split berikutnya.
- Ada 614 kelompok awalan nama berkas yang melintasi split, 170 di antaranya melibatkan test. Ini hanya petunjuk pengelompokan, bukan bukti identitas pasien yang sama: penomoran dapat berulang atau mengikuti aturan sumber yang belum diverifikasi. Audit identitas pasien dan kemiripan citra tetap diperlukan. Hash byte tidak menemukan salinan yang sudah dikompresi ulang atau diubah. Tidak bisa menyatakan bebas kebocoran data.

Ringkasan audit publik: `dataset_audit.json`. Detail duplikasi per file tetap ada pada proyek lokal asli. Script `backend/audit_dataset.py` hanya membaca gambar dan menulis laporan; tidak menghapus atau memindahkan data. Eksperimen pembanding saat ini mempertahankan split lama; temuan audit tidak otomatis memperbaiki split atau hasil metrik sebelumnya.

Sumber dataset disebutkan di notebook: [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia). Referensi dataset berlabel: [Mendeley, Labeled OCT and Chest X-Ray Images for Classification](https://data.mendeley.com/datasets/rscbjbr9sj/2). Distribusi sumber tidak menggantikan audit label lokal atau validasi independen.

## Yang sudah dikerjakan

1. Memuat dataset berlabel, membaca citra, dan menyimpan manifest pembagian.
2. Preprocessing RGB → resize 224 → uint8 → resize 180 → float32 / 255, dengan normalisasi tambahan di dalam model transfer learning.
3. Training CNN awal, transfer learning MobileNetV2 dan DenseNet121, penanganan ketimpangan kelas, serta fine-tuning DenseNet. Augmentasi nonaktif saat inferensi.
4. Pemilihan model pada subset selection dan ambang pada subset kalibrasi, kemudian pengukuran confusion matrix, precision, recall, dan F1 pada test pengembangan.
5. Ekspor Keras, metadata kelas dan preprocessing, checksum artefak, serta referensi numerik inferensi.
6. Integrasi Next.js → FastAPI → model, validasi berkas, status model, unggahan asli, dan pengujian kontrak inferensi.

Angka model yang sedang aktif ada di `local_evaluation.json`; perbandingan ada di `PERBANDINGAN_MODEL.md`. Percobaan yang gagal memenuhi syarat tidak otomatis menggantikan model aktif. Kandidat ensemble dapat memakai checkpoint yang sudah dilatih: pemilihan ensemble bukan pelatihan ulang dari nol.

## Batas kesimpulan evaluasi

Test yang sama telah digunakan berulang kali untuk membandingkan pengembangan. Karena itu, hasilnya bukan pengujian eksternal baru dan bukan estimasi independen terakhir. Memilih promosi berdasarkan hasil test juga menjadikan test tersebut bagian dari siklus pengembangan, walaupun bobot ensemble dan ambang ditentukan di validasi.

Kalibrasi di sini berarti memilih **ambang keputusan**, bukan membuktikan kalibrasi probabilitas. Skor softmax setelah penyesuaian ambang bukan peluang pasien menderita pneumonia. Semua citra masih dipaksa masuk salah satu dari dua kelas; deteksi non-X-ray, kualitas gambar buruk, dan penyakit lain belum tersedia.

## Agar layak ke tahap berikutnya

| Area | Pekerjaan berikutnya |
|---|---|
| Kualitas label | Audit contoh salah dan ambigu bersama tenaga klinis, dokumentasikan kriteria label dan sumbernya. |
| Pembagian data | Gunakan identitas pasien, audit duplikasi serta kemiripan lintas split, lalu bekukan split baru. |
| Validasi baru | Uji sekali pada pasien yang belum dipakai dari sumber independen; laporkan sensitivitas, spesifisitas, ketidakpastian dan subkelompok yang relevan. |
| Tujuan penggunaan | Tentukan pengguna, populasi, tempat penggunaan, tindakan setelah hasil, dan batas model bersama tenaga klinis. |
| Validasi klinis | Evaluasi manfaat dan risiko pada konteks penggunaan, termasuk PNEUMONIA yang terlewat dan NORMAL yang dirujuk keliru. |
| Produksi web | HTTPS, kontrol akses, pembatasan ukuran permintaan di proxy, batas trafik, antrean/concurrency, timeout dan pengujian beban. |
| Data dan operasi | Kebijakan persetujuan/retensi/penghapusan data, penghilangan identitas, pemantauan drift dan performa, versioning serta rollback yang diuji. Tidak menyimpan gambar ke database saja belum membuktikan kesiapan privasi. |

Prinsip evaluasi perangkat lunak medis mencakup asosiasi klinis, validasi teknis, dan validasi klinis sesuai tujuan penggunaan, disertai pemantauan sepanjang siklus hidup: [IMDRF SaMD Clinical Evaluation](https://www.imdrf.org/documents/software-medical-device-samd-clinical-evaluation). Referensi ini adalah kerangka evaluasi, bukan pernyataan sertifikasi atau keputusan regulasi untuk proyek ini.

Untuk portofolio publik, demo sintetis yang telah diberi label dapat dipertahankan; layanan unggahan asli perlu penguatan operasional sebelum dibuka ke internet. Untuk demo UAS lokal, alur unggah dan prediksi model sudah tersedia.
