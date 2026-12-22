"""Contract tests use a tiny Keras fixture, never a substitute for the trained CNN."""
import hashlib
import io
import json
import logging
import os
import runpy
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tensorflow as tf
from fastapi.testclient import TestClient
from PIL import Image

from main import MAX_BYTES, PREPROCESSING, create_app, decode_image, preprocess_pixels, run_prediction


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.path = cls.root / "model_klasifikasi_pneumonia.keras"
        cls.model = tf.keras.Sequential([
            tf.keras.layers.Input((180, 180, 3)),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(2, activation="softmax"),
        ])
        cls.model.layers[-1].set_weights([np.array([[.3, -.3], [.2, -.2], [.1, -.1]], dtype=np.float32), np.zeros(2, dtype=np.float32)])
        cls.model.save(cls.path)
        cls.metadata = {"class_names": ["NORMAL", "PNEUMONIA"], "preprocessing": PREPROCESSING, "model_sha256": hashlib.sha256(cls.path.read_bytes()).hexdigest(), "model_version": "test-fixture-only"}
        (cls.root / "model_metadata.json").write_text(json.dumps(cls.metadata))

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def image_bytes(self, format="PNG", mode="RGB"):
        image = Image.new(mode, (97, 141), 128 if mode == "L" else (180, 120, 70))
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return buffer.getvalue()

    def test_rgb_and_grayscale_upload_match_direct_inference(self):
        with TestClient(create_app(self.path)) as client:
            self.assertTrue(client.get("/health").json()["ready"])
            for fmt, mime, mode in [("PNG", "image/png", "RGB"), ("JPEG", "image/jpeg", "L")]:
                raw = self.image_bytes(fmt, mode)
                response = client.post("/predict", files={"file": ("xray", raw, mime)})
                self.assertEqual(response.status_code, 200)
                result = response.json()
                pixels = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
                expected = run_prediction(self.model, pixels)
                np.testing.assert_allclose([result["scores"]["NORMAL"], result["scores"]["PNEUMONIA"]], expected, atol=1e-6)
                self.assertEqual(result["mode"], "model")
                self.assertEqual(result["label"], ["NORMAL", "PNEUMONIA"][int(np.argmax(expected))])

    def test_invalid_uploads_are_rejected(self):
        with TestClient(create_app(self.path)) as client:
            for content, mime in [(b"not an image", "image/png"), (b"", "image/png"), (b"bad", "text/plain"), (b"x" * (MAX_BYTES + 1), "image/jpeg"), (self.image_bytes("GIF"), "image/png")]:
                with self.subTest(mime=mime, size=len(content)):
                    self.assertEqual(client.post("/predict", files={"file": ("bad", content, mime)}).status_code, 422)

    def test_missing_model_then_hot_load(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / self.path.name
            with TestClient(create_app(target)) as client:
                self.assertEqual(client.get("/health").json()["status"], "model_missing")
                self.assertEqual(client.post("/predict", files={"file": ("a.png", self.image_bytes(), "image/png")}).status_code, 503)
                target.write_bytes(self.path.read_bytes())
                self.assertTrue(client.get("/health").json()["ready"])

    def test_mismatched_metadata_blocks_model(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / self.path.name
            target.write_bytes(self.path.read_bytes())
            (target.parent / "model_metadata.json").write_text(json.dumps({**self.metadata, "class_names": ["PNEUMONIA", "NORMAL"]}))
            with self.assertLogs(level=logging.ERROR), TestClient(create_app(target)) as client:
                self.assertEqual(client.get("/health").json()["status"], "model_invalid")

    def test_preprocessing_preserves_notebook_pipeline(self):
        pixels = np.arange(97 * 141 * 3, dtype=np.uint32).astype(np.uint8).reshape(97, 141, 3)
        expected = tf.image.resize(pixels, (224, 224))
        expected = tf.cast(expected, tf.uint8)
        expected = tf.cast(tf.image.resize(expected, (180, 180)), tf.float32) / 255.0
        np.testing.assert_array_equal(preprocess_pixels(pixels)[0], expected)

    def test_jpeg_decoder_matches_training_tensorflow(self):
        pixels = (np.arange(97 * 141 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(97, 141, 3)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=82)
        raw = buffer.getvalue()
        np.testing.assert_array_equal(decode_image(raw), tf.io.decode_image(raw, channels=3, expand_animations=False).numpy())

    def test_reference_mismatch_blocks_model(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / self.path.name
            target.write_bytes(self.path.read_bytes())
            (target.parent / "inference_reference.json").write_text(json.dumps({"probe": "uint8-arange-137x193x3-v1", "scores": [.01, .99]}))
            with self.assertLogs(level=logging.ERROR), TestClient(create_app(target)) as client:
                self.assertEqual(client.get("/health").json()["status"], "model_invalid")

    def test_colab_export_is_loadable_with_matching_reference(self):
        export_script = Path(__file__).resolve().parents[1] / "Code python" / "export_pneumoscan_colab.py"
        downloads = []
        fake_colab = types.ModuleType("google.colab")
        fake_colab.files = types.SimpleNamespace(download=downloads.append)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"PNEUMOSCAN_EXPORT_ROOT": directory}), patch.dict(sys.modules, {"google.colab": fake_colab}):
            runpy.run_path(str(export_script), init_globals={"model": self.model, "class_names": ["NORMAL", "PNEUMONIA"]})
            self.assertEqual(len(downloads), 1)
            with zipfile.ZipFile(downloads[0]) as archive:
                self.assertEqual(set(archive.namelist()), {self.path.name, "model_metadata.json", "inference_reference.json"})
            exported = Path(directory) / "pneumoscan_export" / self.path.name
            with TestClient(create_app(exported)) as client:
                self.assertTrue(client.get("/health").json()["ready"])
                self.assertEqual(client.post("/predict", files={"file": ("x.png", self.image_bytes(), "image/png")}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
