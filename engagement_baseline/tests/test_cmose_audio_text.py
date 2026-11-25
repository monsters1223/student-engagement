import unittest
import numpy as np
from cmose_audio_text import fit_masked_scaler, apply_masked_scaler


class AudioTextTests(unittest.TestCase):
    def test_validation_and_missing_values_do_not_fit(self):
        x = np.array([[1.,5.], [3.,5.], [1e8,2e8], [-1e9,3e9]])
        observed = np.array([True,True,True,False])
        train = np.array([True,True,False,True])
        mean, scale = fit_masked_scaler(x, observed, train)
        np.testing.assert_array_equal(mean, [2.,5.])
        np.testing.assert_array_equal(scale, [1.,1.])
        y = apply_masked_scaler(x, observed, mean, scale)
        np.testing.assert_array_equal(y[0], [-1.,0.])
        np.testing.assert_array_equal(y[3], [0.,0.])
        self.assertGreater(y[2,0], 1e7)

    def test_no_observed_training_samples_rejected(self):
        with self.assertRaises(ValueError):
            fit_masked_scaler(np.ones((2,6)), np.array([False,True]), np.array([True,False]))

    def test_observed_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            fit_masked_scaler(np.array([[np.nan]]), np.array([True]), np.array([True]))

if __name__ == '__main__':
    unittest.main()
