import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.data import SequenceSplit
from src.rnn import VanillaRNN
from src.train import train_model


class TrainingTests(unittest.TestCase):
    def test_synthetic_loss_reduction_and_checkpoint_reload(self):
        rng = np.random.default_rng(12)
        y = np.repeat(np.arange(3), 12)
        lengths = rng.integers(1, 4, size=len(y), dtype=np.int32)
        X = np.zeros((len(y), 3, 13), dtype=np.float32)
        X[np.arange(len(y)), 0, y] = 1.0
        mask = np.arange(3)[None, :] < lengths[:, None]
        X[~mask] = 0.0
        data = SequenceSplit(X, y.astype(np.int64), lengths, mask)
        model = VanillaRNN(13, 8, 3, seed=3)
        initial_loss = model.loss(X, y, lengths, mask)
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            checkpoint = Path(tmp)/"best.npz"
            history = train_model(model, data, data, epochs=25, batch_size=12,
                                  learning_rate=.04, patience=8, seed=4,
                                  clip_norm=5.0, checkpoint_path=checkpoint,
                                  checkpoint_metadata={"test": True})
            self.assertLess(min(history["validation_loss"]), initial_loss)
            self.assertTrue(checkpoint.is_file())
            loaded = VanillaRNN.load(checkpoint)
            loaded_again = VanillaRNN.load(checkpoint)
            np.testing.assert_array_equal(loaded.predict(X, lengths, mask), loaded_again.predict(X, lengths, mask))
            np.testing.assert_array_equal(loaded.predict_proba(X, lengths, mask), loaded_again.predict_proba(X, lengths, mask))


if __name__ == "__main__":
    unittest.main()
