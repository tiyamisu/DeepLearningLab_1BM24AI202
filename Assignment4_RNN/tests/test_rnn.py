import unittest
import numpy as np
from src.rnn import VanillaRNN
from src.loss import softmax, cross_entropy_from_logits


class RNNTests(unittest.TestCase):
    def test_shapes_and_stable_softmax(self):
        model = VanillaRNN(4, 5, 3, seed=2)
        x = np.zeros((2, 6, 4), dtype=np.float32)
        logits, probs, states, _ = model.forward(x, [6, 3], return_states=True)
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(probs.shape, (2, 3))
        self.assertEqual(states.shape, (2, 7, 5))
        large = softmax(np.array([[10000.0, 9999.0, -10000.0]]))
        self.assertTrue(np.isfinite(large).all())
        self.assertAlmostEqual(float(large.sum()), 1.0)
        self.assertTrue(np.isfinite(cross_entropy_from_logits(np.array([[10000., 9999., -10000.]]), [1])))

    def test_padding_does_not_change_final_state_or_logits(self):
        model = VanillaRNN(2, 4, 3, seed=4)
        short = np.array([[[.2, -.1], [.4, .3]]], dtype=np.float32)
        padded = np.concatenate([short, np.full((1, 3, 2), 999, dtype=np.float32)], axis=1)
        a = model.forward(short, [2])[0]
        b = model.forward(padded, [2])[0]
        np.testing.assert_array_equal(a, b)

    def test_prediction_shape_and_parameter_count(self):
        model = VanillaRNN(13, 8, 10)
        x = np.zeros((4, 5, 13), dtype=np.float32)
        self.assertEqual(model.predict(x).shape, (4,))
        self.assertEqual(model.parameter_count, 13*8 + 8*8 + 8 + 8*10 + 10)


if __name__ == "__main__":
    unittest.main()
