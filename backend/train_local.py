"""Train the notebook CNN locally, evaluate held-out test, then install artifacts."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf

BASE = Path(__file__).resolve().parent
LABELS = ["NORMAL", "PNEUMONIA"]
PREPROCESSING = {"initial_size": [224, 224], "initial_dtype": "uint8", "input_size": [180, 180], "channels": 3, "scale": 255.0}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def collect(root):
    samples = [(str(p.resolve()), label) for label, name in enumerate(LABELS) for p in sorted((root / name).iterdir()) if p.suffix.lower() in (".jpeg", ".jpg", ".png")]
    if not samples or any(not any(label == i for _, label in samples) for i in (0, 1)):
        raise ValueError(f"Both NORMAL and PNEUMONIA must exist in {root}")
    return samples


def load_image(path, label):
    image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    image.set_shape((None, None, 3))
    image = tf.cast(tf.image.resize(image, (224, 224)), tf.uint8)
    image = tf.cast(tf.image.resize(image, (180, 180)), tf.float32) / 255.0
    return image, label


def dataset(samples, training=False, batch_size=32):
    paths, labels = zip(*samples)
    result = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        result = result.shuffle(len(samples), seed=42)
    return result.map(load_image, num_parallel_calls=4).batch(batch_size).prefetch(2)


def build_model():
    layers = tf.keras.layers
    augmentation = tf.keras.Sequential([layers.RandomFlip("horizontal"), layers.RandomRotation(.10), layers.RandomZoom(.10)], name="data_augmentation")
    model = tf.keras.Sequential([
        layers.Input((180, 180, 3)), augmentation,
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu"),
        layers.Dropout(.3), layers.Dense(2, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class Progress(tf.keras.callbacks.Callback):
    def __init__(self, status, run_dir, steps):
        super().__init__()
        self.status, self.run_dir, self.steps = status, run_dir, steps
        self.started = time.time()
        self.epoch = 0
        self.history = []

    def save(self, phase, **extra):
        write_json(self.status, {"phase": phase, "epoch": self.epoch + 1, "steps_per_epoch": self.steps, "elapsed_seconds": round(time.time() - self.started), "run_directory": str(self.run_dir), "history": self.history, **extra})

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch
        print(f"EPOCH {epoch + 1} START", flush=True)
        self.save("training", batch=0)

    def on_train_batch_end(self, batch, logs=None):
        if batch % 20 == 0:
            metrics = {k: round(float(v), 5) for k, v in (logs or {}).items()}
            self.save("training", batch=batch + 1, metrics=metrics)
            print(f"EPOCH {self.epoch + 1} BATCH {batch + 1}/{self.steps}: {metrics}", flush=True)

    def on_epoch_end(self, epoch, logs=None):
        self.history.append({"epoch": epoch + 1, **{k: float(v) for k, v in (logs or {}).items()}})
        self.save("training", batch=self.steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=BASE.parent / "dataset_uas_deeplearning" / "chest_xray")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.keras.utils.set_random_seed(42)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = BASE / "reports" / f"training-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    status_path = BASE / "reports" / "training_status.json"
    all_train, test = collect(args.dataset / "train"), collect(args.dataset / "test")
    order = np.random.default_rng(42).permutation(len(all_train))
    n_train = int(len(all_train) * .8)
    train = [all_train[i] for i in order[:n_train]]
    validation = [all_train[i] for i in order[n_train:]]
    split = {"method": "image-level seeded 80/20 split of provided train; original test held out", "seed": 42, "train": train, "validation": validation, "test": test}
    write_json(run_dir / "split_manifest.json", split)
    print(f"Train={len(train)}, validation={len(validation)}, test={len(test)}; threads={args.threads}", flush=True)
    # Same architecture/optimizer/augmentation as notebook; splitting implementation differs.
    model = build_model()
    model.summary()
    steps = math.ceil(len(train) / 32)
    progress = Progress(status_path, run_dir, steps)
    best = run_dir / "best.keras"
    callbacks = [progress, tf.keras.callbacks.ModelCheckpoint(str(best), monitor="val_loss", save_best_only=True), tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True), tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv"))]
    model.fit(dataset(train, training=True), validation_data=dataset(validation), epochs=args.epochs, callbacks=callbacks, verbose=2)
    progress.save("evaluating")
    model = tf.keras.models.load_model(best, compile=False, safe_mode=True)
    test_ds = dataset(test)
    scores = model.predict(test_ds, verbose=0)
    actual = np.asarray([label for _, label in test])
    predicted = scores.argmax(axis=1)
    matrix = np.zeros((2, 2), dtype=int)
    for a, p in zip(actual, predicted):
        matrix[a, p] += 1
    per_class = {}
    for i, label in enumerate(LABELS):
        tp, fp, fn = int(matrix[i, i]), int(matrix[:, i].sum() - matrix[i, i]), int(matrix[i, :].sum() - matrix[i, i])
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        per_class[label] = {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0, "support": int(matrix[i, :].sum())}
    version = f"cnn-local-{stamp}"
    evaluation = {"model_version": version, "created_at": datetime.now(timezone.utc).isoformat(), "source": "local training; supplied held-out test split", "train_images": len(train), "validation_images": len(validation), "test_images": len(test), "epochs_completed": len(progress.history), "best_epoch": min(progress.history, key=lambda x: x['val_loss'])['epoch'], "accuracy": float((actual == predicted).mean()), "confusion_matrix": matrix.tolist(), "matrix_rows": "true class", "matrix_columns": "predicted class", "class_names": LABELS, "per_class": per_class, "history": progress.history, "limitations": "Image-level validation split, not patient-grouped; not a clinical validation. This local run is distinct from the historical notebook result."}
    write_json(run_dir / "evaluation.json", evaluation)
    with (run_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "actual", "predicted", "score_normal", "score_pneumonia", "correct"])
        for (path, label), pred, score in zip(test, predicted, scores):
            writer.writerow([str(Path(path).relative_to(args.dataset.resolve())), LABELS[label], LABELS[pred], float(score[0]), float(score[1]), bool(label == pred)])
    saved_model = run_dir / "model_klasifikasi_pneumonia.keras"
    model.save(saved_model)
    metadata = {"model_version": version, "class_names": LABELS, "tensorflow_version": tf.__version__, "keras_version": tf.keras.__version__, "model_sha256": hashlib.sha256(saved_model.read_bytes()).hexdigest(), "preprocessing": PREPROCESSING}
    probe = (np.arange(137 * 193 * 3, dtype=np.uint32) % 256).astype(np.uint8).reshape(137, 193, 3)
    x = tf.cast(tf.image.resize(probe, (224, 224)), tf.uint8)
    x = tf.expand_dims(tf.cast(tf.image.resize(x, (180, 180)), tf.float32) / 255.0, 0)
    expected = np.asarray(model(x, training=False))[0]
    restored = tf.keras.models.load_model(saved_model, compile=False)
    np.testing.assert_allclose(restored(x, training=False)[0], expected, rtol=1e-5, atol=1e-6)
    write_json(run_dir / "model_metadata.json", metadata)
    write_json(run_dir / "inference_reference.json", {"probe": "uint8-arange-137x193x3-v1", "scores": expected.tolist()})
    destination = BASE / "models"
    destination.mkdir(exist_ok=True)
    for filename in (saved_model.name, "model_metadata.json", "inference_reference.json"):
        temporary = destination / (filename + ".installing")
        shutil.copyfile(run_dir / filename, temporary)
        temporary.replace(destination / filename)
    write_json(BASE / "reports" / "local_evaluation.json", evaluation)
    shutil.copyfile(run_dir / "test_predictions.csv", BASE / "reports" / "test_predictions.csv")
    progress.save("completed", model_version=version, test_accuracy=evaluation['accuracy'])
    print(json.dumps(evaluation, indent=2), flush=True)
    print(f"MODEL INSTALLED: {destination / saved_model.name}", flush=True)


if __name__ == "__main__":
    main()
