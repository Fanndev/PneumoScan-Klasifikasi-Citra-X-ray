"""Reports must match the loaded model and must not expose local training paths."""
import json
import tempfile
import unittest
from pathlib import Path

import tensorflow as tf
from fastapi.testclient import TestClient
from main import create_app


class ReportTests(unittest.TestCase):
    def test_matches_loaded_version_and_strips_training_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_path = root / 'fixture.keras'
            model = tf.keras.Sequential([tf.keras.Input((180, 180, 3)), tf.keras.layers.GlobalAveragePooling2D(), tf.keras.layers.Dense(2, activation='softmax')])
            model.save(model_path)
            expected = {'model_version': 'cnn-pneumonia-v1', 'accuracy': .91}
            (root / 'local_evaluation.json').write_text(json.dumps(expected))
            (root / 'training_status.json').write_text(json.dumps({'phase': 'completed', 'epoch': 2, 'run_directory': 'private-machine-path', 'unexpected': 'private-value'}))
            with TestClient(create_app(model_path, reports_directory=root)) as client:
                response = client.get('/evaluation')
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers['cache-control'], 'no-store')
                self.assertEqual(response.json(), {'evaluation': expected, 'training': {'phase': 'completed', 'epoch': 2}})
                (root / 'local_evaluation.json').write_text(json.dumps({'model_version': 'different-model', 'accuracy': .99}))
                self.assertIsNone(client.get('/evaluation').json()['evaluation'])

    def test_missing_model_does_not_claim_historical_model_is_active(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'local_evaluation.json').write_text(json.dumps({'model_version': 'historical', 'accuracy': .99}))
            (root / 'training_status.json').write_text('invalid json')
            with TestClient(create_app(root / 'missing.keras', reports_directory=root)) as client:
                self.assertEqual(client.get('/evaluation').json(), {'evaluation': None, 'training': None})


if __name__ == '__main__':
    unittest.main()
