"""End-to-end smoke test: real dataset -> Next.js -> trained TensorFlow model."""
import csv
import json
import time
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
DATASET = BASE.parent / "dataset_uas_deeplearning" / "chest_xray"
WEBSITE = "http://127.0.0.1:3000"


def main():
    status = requests.get(f"{WEBSITE}/api/model-status", timeout=90).json()
    if not status.get("ready"):
        raise RuntimeError(f"Model is not ready: {status}")
    expected = {row["file"].replace("\\", "/"): row for row in csv.DictReader((BASE / "reports" / "test_predictions.csv").open(encoding="utf-8"))}
    examples = []
    for actual in ("NORMAL", "PNEUMONIA"):
        for path in sorted((DATASET / "test" / actual).glob("*.jpeg"))[:3]:
            started = time.perf_counter()
            with path.open("rb") as handle:
                response = requests.post(f"{WEBSITE}/api/predict", files={"file": (path.name, handle, "image/jpeg")}, timeout=90)
            response.raise_for_status()
            result = response.json()
            assert result["mode"] == "model" and result["model_version"] == status["model_version"]
            reference = expected[path.relative_to(DATASET).as_posix()]
            assert result["label"] == reference["predicted"], (path.name, result, reference)
            assert abs(result["scores"]["NORMAL"] - float(reference["score_normal"])) < 1e-4
            assert abs(sum(result["scores"].values()) - 1) < 1e-5
            example = {"file": path.relative_to(DATASET).as_posix(), "actual": actual, **result, "elapsed_seconds": round(time.perf_counter() - started, 3)}
            examples.append(example)
            print(json.dumps(example), flush=True)
    invalid = requests.post(f"{WEBSITE}/api/predict", files={"file": ("invalid.png", b"not an image", "image/png")}, timeout=30)
    assert invalid.status_code == 422, invalid.text
    report = {"model_version": status["model_version"], "endpoint": f"{WEBSITE}/api/predict", "examples": examples, "invalid_image_status": invalid.status_code, "passed": True}
    (BASE / "reports" / "live_api_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("LIVE API TEST PASSED (6 actual test images + invalid image)", flush=True)


if __name__ == "__main__":
    main()
