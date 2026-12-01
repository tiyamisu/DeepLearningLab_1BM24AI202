import unittest
from gradient_check import run_gradient_check


class GradientCheckScriptTests(unittest.TestCase):
    def test_standalone_check_reports_all_parameter_groups(self):
        passed, results = run_gradient_check(write_report=False)
        self.assertTrue(passed)
        self.assertEqual(len(results), 5)
        self.assertTrue(all(result["pass"] for result in results))


if __name__ == "__main__":
    unittest.main()
