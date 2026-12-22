"""Tests for validation-only threshold selection and its serializable bias transform."""
import unittest
import numpy as np
import tensorflow as tf
from improve_model import choose_threshold, metrics


class OperatingPointTests(unittest.TestCase):
    def test_threshold_recovers_normal_examples_with_recall_floor(self):
        labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        pneumonia = np.array([.1, .3, .55, .65, .7, .8, .9, .95], dtype=np.float32)
        scores = np.stack([1-pneumonia, pneumonia], axis=1)
        threshold, result = choose_threshold(labels, scores)
        self.assertGreater(threshold, .65)
        self.assertLess(threshold, .7)
        self.assertEqual(result['confusion_matrix'], [[4, 0], [0, 4]])
        self.assertGreaterEqual(result['per_class']['PNEUMONIA']['recall'], .95)

    def test_bias_shift_matches_raw_threshold_for_normal_and_pneumonia(self):
        probabilities = np.array([[.6, .4], [.4, .6], [.1, .9]], dtype=np.float32)
        threshold = .7
        logits = np.log(probabilities)
        delta = np.log(threshold/(1-threshold))
        shifted = tf.nn.softmax(logits + np.array([delta/2, -delta/2], dtype=np.float32)).numpy()
        np.testing.assert_array_equal(shifted.argmax(axis=1), (probabilities[:, 1] >= threshold).astype(int))
        np.testing.assert_allclose(shifted.sum(axis=1), 1., atol=1e-6)

    def test_metric_orientation_reports_false_positives_and_false_negatives(self):
        result = metrics(np.array([0, 0, 1, 1]), np.eye(2)[[0, 1, 0, 1]])
        self.assertEqual(result['confusion_matrix'], [[1, 1], [1, 1]])
        self.assertEqual(result['balanced_accuracy'], .5)


if __name__ == '__main__':
    unittest.main()
