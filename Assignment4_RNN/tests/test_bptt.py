import unittest
import numpy as np
from gradient_check import run_gradient_check
from src.bptt import clip_gradients
from src.rnn import VanillaRNN


class BPTTTests(unittest.TestCase):
    def test_all_groups_match_finite_differences_with_masks(self):
        passed, results = run_gradient_check(write_report=False)
        self.assertTrue(passed)
        self.assertEqual({r["group"] for r in results}, set(VanillaRNN.PARAMETER_NAMES))
        self.assertTrue(all(r["pass"] and r["elements"] > 0 for r in results))

    def test_global_gradient_clipping(self):
        gradients = {"a": np.array([3., 4.]), "b": np.array([0., 12.])}
        clipped, old_norm = clip_gradients(gradients, 5.0)
        self.assertAlmostEqual(old_norm, 13.0)
        new_norm = np.sqrt(sum(np.sum(g*g) for g in clipped.values()))
        self.assertAlmostEqual(new_norm, 5.0)

    def test_gradient_shapes(self):
        model = VanillaRNN(3, 4, 2, seed=9)
        x = np.ones((2, 5, 3), dtype=np.float32)
        _, grads = model.loss_and_backward(x, np.array([0, 1]), [5, 2])
        for name, parameter in model.parameters.items():
            self.assertEqual(grads[name].shape, parameter.shape)


if __name__ == "__main__":
    unittest.main()
