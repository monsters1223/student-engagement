import unittest
import numpy as np
from data_protocol import frame_indices, classification_metrics

class ProtocolTests(unittest.TestCase):
    def test_frame_centers_and_repeat(self):
        np.testing.assert_array_equal(frame_indices(4,2),[1,3])
        np.testing.assert_array_equal(frame_indices(1,32),np.zeros(32,dtype=int))
        with self.assertRaises(ValueError):frame_indices(0)
    def test_majority_predictor(self):
        m=classification_metrics([0,1,2,3],[2,2,2,2])
        self.assertAlmostEqual(m['macro_f1'],.1)
        self.assertAlmostEqual(m['balanced_accuracy'],.25)
        self.assertEqual(m['ordinal_mae'],1.)
    def test_perfect_and_absent_class(self):
        self.assertEqual(classification_metrics([0,1,2,3],[0,1,2,3])['macro_f1'],1.)
        m=classification_metrics([1,2,3],[1,2,3])
        self.assertIsNone(m['balanced_accuracy'])
        self.assertFalse(m['all_four_classes_present'])
    def test_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):classification_metrics([0,4],[0,1])
        with self.assertRaises(ValueError):classification_metrics([0,1],[0])

if __name__=='__main__':unittest.main()
