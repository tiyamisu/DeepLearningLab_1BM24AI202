import unittest
from src.preprocessing import Vocabulary, tokenize


class PreprocessingTests(unittest.TestCase):
    def test_vocab_padding_and_unknown(self):
        vocab = Vocabulary(min_frequency=1).fit(["World news today"])
        ids = vocab.encode("World unknown today", 5)
        self.assertEqual(len(ids), 5)
        self.assertEqual(ids[-1], 0)
        self.assertEqual(ids[1], 1)
        self.assertEqual(tokenize("A test, today!"), ["a", "test", ",", "today", "!"])


if __name__ == "__main__": unittest.main()
