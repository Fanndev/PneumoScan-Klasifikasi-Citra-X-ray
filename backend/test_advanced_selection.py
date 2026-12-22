"""Checks the specificity objective, recall guard, and saturated-logit behavior."""
import unittest
import numpy as np
import tensorflow as tf
from improve_advanced import choose_normal_cutoff


class AdvancedSelectionTests(unittest.TestCase):
    def test_separates_saturated_scores_using_logits(self):
        labels=np.array([0,0,1,1])
        logits=np.array([[0,80],[0,90],[0,100],[0,110]],dtype=np.float32)
        self.assertTrue(np.all(tf.nn.softmax(logits).numpy()[:,1]==1))
        cutoff,result=choose_normal_cutoff(labels,logits)
        self.assertGreater(cutoff,90)
        self.assertLess(cutoff,100)
        self.assertEqual(result['confusion_matrix'],[[2,0],[0,2]])
        served=tf.nn.softmax(logits+np.array([cutoff/2,-cutoff/2],dtype=np.float32)).numpy()
        np.testing.assert_array_equal(served.argmax(axis=1),labels)

    def test_maximizes_normal_recall_without_breaking_pneumonia_floor(self):
        labels=np.array([0,0,0]+[1]*20)
        margins=np.array([.2,.4,.7]+[.5]+list(np.linspace(.8,2.6,19)))
        logits=np.stack([np.zeros_like(margins),margins],axis=1)
        cutoff,result=choose_normal_cutoff(labels,logits)
        self.assertEqual(result['per_class']['NORMAL']['recall'],1.)
        self.assertGreaterEqual(result['per_class']['PNEUMONIA']['recall'],.95)
        self.assertEqual(result['confusion_matrix'],[[3,0],[1,19]])
        self.assertGreater(cutoff,.7)
        self.assertLess(cutoff,.8)

    def test_densenet_unit_input_normalization_matches_keras_reference(self):
        unit=tf.random.stateless_uniform((2,7,11,3),seed=(4,8))
        layer=tf.keras.layers.Normalization(mean=[.485,.456,.406],variance=[.229**2,.224**2,.225**2])
        expected=tf.keras.applications.densenet.preprocess_input(unit*255.)
        np.testing.assert_allclose(layer(unit),expected,atol=1e-6,rtol=1e-6)


if __name__=='__main__':unittest.main()
