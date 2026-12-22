"""CNN inference service: reloads when exported artifacts change."""
import asyncio
import hashlib
import io
import json
import logging
import os
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError

MAX_BYTES = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000
DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "model_klasifikasi_pneumonia.keras"
LABELS = ("NORMAL", "PNEUMONIA")
PREPROCESSING = {"initial_size": [224, 224], "initial_dtype": "uint8", "input_size": [180, 180], "channels": 3, "scale": 255.0}


def preprocess_pixels(pixels):
    # Same two resize steps and uint8 conversion as the training notebook.
    resized = tf.cast(tf.image.resize(pixels, (224, 224)), tf.uint8)
    resized = tf.image.resize(resized, (180, 180))
    return tf.expand_dims(tf.cast(resized, tf.float32) / 255.0, 0)


def decode_image(raw):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as image:
                if image.format not in ("JPEG", "PNG"):
                    raise ValueError("Only JPEG/PNG supported")
                image.load()
                # Decode with TensorFlow, like TFDS/the training pipeline. Pillow and
                # TensorFlow JPEG decoders can otherwise yield different pixel values.
                return tf.io.decode_image(raw, channels=3, expand_animations=False).numpy()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning, tf.errors.InvalidArgumentError) as exc:
        raise HTTPException(422, "Invalid or oversized image") from exc


def run_prediction(model, pixels):
    output = np.asarray(model(preprocess_pixels(pixels), training=False))
    if output.shape != (1, 2) or not np.all(np.isfinite(output)) or np.any(output < 0) or np.any(output > 1) or not np.isclose(output.sum(), 1, atol=0.01):
        raise ValueError("Expected two finite softmax scores")
    return output[0]


class ModelService:
    def __init__(self, model_path):
        self.path = Path(model_path)
        self.model = None
        self.version = os.environ.get("MODEL_VERSION", "cnn-pneumonia-v1")
        self.status = "model_missing"
        self.signature = None
        self.lock = asyncio.Lock()

    def file_signature(self):
        files = [self.path, self.path.with_name("model_metadata.json"), self.path.with_name("inference_reference.json")]
        return tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None for p in files)

    def load(self):
        if not self.path.is_file():
            self.status, self.model = "model_missing", None
            return
        try:
            metadata_path = self.path.with_name("model_metadata.json")
            version = os.environ.get("MODEL_VERSION", "cnn-pneumonia-v1")
            if metadata_path.is_file():
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("class_names") != list(LABELS) or metadata.get("preprocessing") != PREPROCESSING:
                    raise ValueError("Exported labels/preprocessing do not match notebook pipeline")
                if metadata.get("model_sha256") != hashlib.sha256(self.path.read_bytes()).hexdigest():
                    raise ValueError("Model and metadata are from different exports")
                version = metadata.get("model_version", version)
                if not isinstance(version, str) or not version:
                    raise ValueError("Invalid model version")
            loaded = tf.keras.models.load_model(self.path, compile=False, safe_mode=True)
            if tuple(loaded.input_shape) != (None, 180, 180, 3) or tuple(loaded.output_shape) != (None, 2):
                raise ValueError("Expected input (None,180,180,3) and output (None,2)")
            run_prediction(loaded, np.zeros((180, 180, 3), dtype=np.uint8))
            reference_path = self.path.with_name("inference_reference.json")
            if reference_path.is_file():
                reference = json.loads(reference_path.read_text(encoding="utf-8"))
                if reference.get("probe") != "uint8-arange-137x193x3-v1":
                    raise ValueError("Unknown inference probe")
                pixels = (np.arange(137 * 193 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(137, 193, 3)
                expected = np.asarray(reference["scores"], dtype=float)
                if expected.shape != (2,) or not np.allclose(run_prediction(loaded, pixels), expected, rtol=1e-4, atol=1e-5):
                    raise ValueError("Local inference differs from Colab reference")
            self.model, self.version, self.status = loaded, version, "ready"
            logging.info("PneumoScan model ready: %s", version)
        except Exception:
            self.model, self.status = None, "model_invalid"
            logging.exception("Cannot load model; check export and TensorFlow/Keras versions")

    async def refresh(self):
        async with self.lock:
            signature = self.file_signature()
            if signature != self.signature:
                await asyncio.to_thread(self.load)
                self.signature = signature


def create_app(model_path=None, reports_directory=None):
    service = ModelService(model_path or os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    inference_lock = asyncio.Lock()
    reports = Path(reports_directory or os.environ.get("REPORTS_DIR", str(Path(__file__).parent / "reports")))

    @asynccontextmanager
    async def lifespan(app):
        await service.refresh()
        yield
        service.model, service.signature = None, None

    app = FastAPI(title="PneumoScan Inference", lifespan=lifespan)

    @app.get("/health")
    async def health():
        await service.refresh()
        messages = {"ready": "Model CNN aktif. Gambar unggahan siap dianalisis.", "model_missing": "File model .keras belum tersedia. Ekspor dari Colab, lalu salin ke folder backend/models.", "model_invalid": "Model belum dapat dimuat. Periksa kecocokan file ekspor dan versi TensorFlow/Keras pada terminal backend."}
        return {"ready": service.model is not None, "status": service.status, "message": messages[service.status], "model_version": service.version if service.model is not None else None}

    @app.post("/predict")
    async def predict(file: UploadFile):
        try:
            await service.refresh()
            if service.model is None:
                raise HTTPException(503, "Model not loaded")
            if file.content_type not in ("image/jpeg", "image/png"):
                raise HTTPException(422, "Only JPEG/PNG supported")
            raw = await file.read(MAX_BYTES + 1)
            if not raw or len(raw) > MAX_BYTES:
                raise HTTPException(422, "Image must be between 1 byte and 5 MB")
            async with inference_lock:
                loaded, version = service.model, service.version
                pixels = await asyncio.to_thread(decode_image, raw)
                try:
                    output = await asyncio.to_thread(run_prediction, loaded, pixels)
                except ValueError as exc:
                    raise HTTPException(500, "Invalid model output") from exc
            return {"label": LABELS[int(np.argmax(output))], "scores": dict(zip(LABELS, map(float, output))), "mode": "model", "model_version": version}
        finally:
            await file.close()

    @app.get("/evaluation")
    async def evaluation():
        await service.refresh()
        def read_report(name):
            try:
                value = json.loads((reports / name).read_text(encoding="utf-8"))
                return value if isinstance(value, dict) else None
            except (OSError, ValueError):
                return None
        current, training = await asyncio.gather(
            asyncio.to_thread(read_report, "local_evaluation.json"),
            asyncio.to_thread(read_report, "training_status.json"),
        )
        if service.model is None or not current or current.get("model_version") != service.version:
            current = None
        if training:
            public_fields = ("phase", "epoch", "batch", "steps_per_epoch", "elapsed_seconds")
            training = {key: training[key] for key in public_fields if key in training}
        return JSONResponse({"evaluation": current, "training": training}, headers={"Cache-Control": "no-store"})

    return app


app = create_app()
