import unittest
import numpy as np
from src.optimizer import Adam


class AdamTests(unittest.TestCase):
    def test_first_update_matches_adam_equations(self):
        params = {"w": np.array([1., -2.], dtype=np.float64)}
        grads = {"w": np.array([.2, -.4], dtype=np.float64)}
        opt = Adam(learning_rate=.01)
        expected = params["w"] - .01 * grads["w"] / (np.abs(grads["w"]) + opt.epsilon)
        opt.step(params, grads)
        np.testing.assert_allclose(params["w"], expected, rtol=1e-10, atol=1e-10)
        self.assertEqual(opt.step_count, 1)
        self.assertIn("w", opt.first_moment)
        self.assertIn("w", opt.second_moment)

    def test_parameter_update_reduces_quadratic_objective(self):
        parameter = np.array([3.0], dtype=np.float64)
        optimizer = Adam(.05)
        initial = float(parameter[0]**2)
        for _ in range(20):
            optimizer.step({"p": parameter}, {"p": 2*parameter.copy()})
        self.assertLess(float(parameter[0]**2), initial)


if __name__ == "__main__":
    unittest.main()
