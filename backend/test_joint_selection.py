"""Joint error constraints and portable ensemble serving graph."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

from improve_joint import add_operating_point, blend_model, blend_numpy, cutoff_at_normal_budget, qualifies


class JointSelectionTests(unittest.TestCase):
    def test_recall_is_maximized_within_normal_error_budget(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 1])
        margins = np.array([.1, .4, .9, .3, .5, .8, 1.2])
        logits = np.stack([np.zeros_like(margins), margins], axis=1)
        for budget, expected in [(0, [[3, 0], [3, 1]]), (1, [[2, 1], [1, 3]])]:
            with self.subTest(budget=budget):
                cutoff, result = cutoff_at_normal_budget(labels, logits, budget)
                self.assertEqual(result['confusion_matrix'], expected)
                self.assertLessEqual(result['confusion_matrix'][0][1], budget)
                guesses = (margins >= cutoff).astype(int)
                self.assertEqual(int(np.sum((labels == 1) & (guesses == 0))), expected[1][0])

    def test_promotion_requires_all_three_constraints(self):
        baseline = {'accuracy': 566 / 624, 'confusion_matrix': [[187, 47], [11, 379]]}
        def candidate(fp, fn, accuracy=.92):
            return {'accuracy': accuracy, 'confusion_matrix': [[234 - fp, fp], [fn, 390 - fn]]}
        self.assertTrue(qualifies(candidate(47, 10), baseline))
        self.assertTrue(qualifies(candidate(46, 9), baseline))
        self.assertFalse(qualifies(candidate(48, 9), baseline))
        self.assertFalse(qualifies(candidate(46, 11), baseline))
        self.assertFalse(qualifies(candidate(47, 10, .90), baseline))

    def test_ensemble_score_and_safe_serialization(self):
        tf.keras.utils.set_random_seed(17)
        sources = {}
        for name in ['a', 'b']:
            inputs = tf.keras.Input((180, 180, 3))
            logits = tf.keras.layers.Dense(2)(tf.keras.layers.GlobalAveragePooling2D()(inputs))
            sources[name] = tf.keras.Model(inputs, logits, name=f'raw_{name}')
        images = tf.random.stateless_uniform((2, 180, 180, 3), seed=(4, 7))
        cache = {name: np.asarray(model(images, training=False)) for name, model in sources.items()}
        weights = {'a': .7, 'b': .3}
        cutoff = -.37
        for mode in ['logit', 'probability']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                served = add_operating_point(blend_model(sources, weights, mode), cutoff)
                raw = blend_numpy(cache, weights, mode)
                expected = tf.nn.softmax(raw + np.array([cutoff / 2, -cutoff / 2], np.float32)).numpy()
                actual = np.asarray(served(images, training=False))
                np.testing.assert_allclose(actual, expected, atol=1e-6)
                np.testing.assert_allclose(actual.sum(axis=1), 1., atol=1e-6)
                path = Path(folder) / 'ensemble.keras'
                served.save(path)
                restored = tf.keras.models.load_model(path, compile=False, safe_mode=True)
                np.testing.assert_allclose(restored(images, training=False), actual, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
