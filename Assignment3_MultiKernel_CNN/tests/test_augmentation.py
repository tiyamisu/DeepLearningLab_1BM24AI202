import random
import unittest
from src.augmentation import corrupt_text
from src.train import MixedNoiseDataset
from src.preprocessing import Vocabulary


class AugmentationTests(unittest.TestCase):
    def test_reproducible_and_bounded(self):
        text = "international competition reports continue today"
        a = corrupt_text(text, random.Random(7), 1.0, 0.25)
        b = corrupt_text(text, random.Random(7), 1.0, 0.25)
        self.assertEqual(a, b)
        self.assertEqual(len(a.split()), len(text.split()))
        self.assertLessEqual(sum(x != y for x, y in zip(a.split(), text.split())), 2)

    def test_noise_probability_zero(self):
        text = "an article about technology"
        self.assertEqual(corrupt_text(text, random.Random(1), 0), text)

    def test_augmented_training_example_keeps_label(self):
        text = "international competition reports continue today"
        vocab = Vocabulary(min_frequency=1).fit([text])
        dataset = MixedNoiseDataset([text], [3], vocab, 12, 1.0, 1.0, 7)
        _, label = dataset[0]
        self.assertEqual(label.item(), 3)

    def test_zero_noise_fraction_keeps_clean_encoding(self):
        text = "international competition reports continue today"
        vocab = Vocabulary(min_frequency=1).fit([text])
        clean = vocab.encode(text, 12)
        dataset = MixedNoiseDataset([text], [2], vocab, 12, 0.0, 1.0, 7)
        tokens, label = dataset[0]
        self.assertEqual(tokens.tolist(), clean)
        self.assertEqual(label.item(), 2)


if __name__ == "__main__": unittest.main()
