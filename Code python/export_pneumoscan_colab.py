"""Jalankan sel ini di Colab SETELAH model.fit selesai pada runtime yang sama."""
import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from google.colab import files

if "model" not in globals() or "class_names" not in globals():
    raise RuntimeError("Jalankan sel dataset, pembuatan model, dan pelatihan terlebih dahulu. Jika runtime Colab terputus, muat model tersimpan atau latih ulang.")
if list(class_names) != ["NORMAL", "PNEUMONIA"]:
    raise ValueError(f"Urutan kelas berbeda: {class_names}. Sesuaikan backend sebelum ekspor.")
if tuple(model.input_shape) != (None, 180, 180, 3) or tuple(model.output_shape) != (None, 2):
    raise ValueError("Arsitektur model tidak sesuai dengan input dan output website.")
optimizer = getattr(model, "optimizer", None)
if optimizer is not None and int(optimizer.iterations.numpy()) == 0:
    raise RuntimeError("Model belum dilatih. Selesaikan model.fit terlebih dahulu.")

export_root = Path(os.environ.get("PNEUMOSCAN_EXPORT_ROOT", "/content"))
export_dir = export_root / "pneumoscan_export"
export_dir.mkdir(parents=True, exist_ok=True)
model_path = export_dir / "model_klasifikasi_pneumonia.keras"
model.save(model_path)

# Probe sintetis untuk memeriksa konsistensi Colab/lokal, bukan data medis.
probe = (np.arange(137 * 193 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(137, 193, 3)
probe_input = tf.cast(tf.image.resize(probe, (224, 224)), tf.uint8)
probe_input = tf.image.resize(probe_input, (180, 180))
probe_input = tf.expand_dims(tf.cast(probe_input, tf.float32) / 255.0, 0)
original_scores = np.asarray(model(probe_input, training=False))
restored = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
restored_scores = np.asarray(restored(probe_input, training=False))
np.testing.assert_allclose(original_scores, restored_scores, rtol=1e-5, atol=1e-6)

metadata = {
    "model_version": "cnn-pneumonia-v1",
    "class_names": list(class_names),
    "tensorflow_version": tf.__version__,
    "keras_version": tf.keras.__version__,
    "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
    "preprocessing": {"initial_size": [224, 224], "initial_dtype": "uint8", "input_size": [180, 180], "channels": 3, "scale": 255.0},
}
(export_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
(export_dir / "inference_reference.json").write_text(json.dumps({"probe": "uint8-arange-137x193x3-v1", "scores": original_scores[0].tolist()}, indent=2), encoding="utf-8")

bundle_path = export_root / "pneumoscan_model.zip"
with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for name in ("model_klasifikasi_pneumonia.keras", "model_metadata.json", "inference_reference.json"):
        archive.write(export_dir / name, arcname=name)
print("Ekspor berhasil; hasil model sebelum/sesudah disimpan konsisten.")
print(f"TensorFlow {tf.__version__}; Keras {tf.keras.__version__}")
print("Ekstrak ketiga file ZIP ke Website UAS/backend/models, lalu periksa koneksi di website.")
files.download(str(bundle_path))
# Jika hanya membutuhkan file .keras, jalankan di sel terpisah:
# files.download(str(model_path))
