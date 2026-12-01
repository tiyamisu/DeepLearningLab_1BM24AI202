import unittest
import torch
from src.baseline import MeanPooledBaseline
from src.multikernel_cnn import MultiKernelCNN


class ModelTests(unittest.TestCase):
    def test_output_shapes_and_short_sequence(self):
        tokens = torch.tensor([[2, 3, 4, 0, 0], [5, 0, 0, 0, 0]])
        self.assertEqual(MeanPooledBaseline(20, 8)(tokens).shape, (2, 4))
        model = MultiKernelCNN(20, 8, 6, (3, 4, 5))
        self.assertEqual(model(tokens).shape, (2, 4))
        self.assertEqual(len(model.convolutions), 3)

    def test_padding_does_not_change_baseline_mean(self):
        model = MeanPooledBaseline(10, 8, dropout=0).eval()
        short = torch.tensor([[2, 3]])
        padded = torch.tensor([[2, 3, 0, 0]])
        self.assertTrue(torch.allclose(model(short), model(padded), atol=1e-6))


if __name__ == "__main__": unittest.main()
