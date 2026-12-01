"""Configuration for reproducible Free Spoken Digit Dataset preparation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECORDINGS_DIR = ROOT / "data" / "recordings"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
SEED = 42
N_MFCC = 13
N_MELS = 40
FRAME_MS = 25
HOP_MS = 10
TARGET_SAMPLE_RATE = 8000
TRAIN_FRACTION = 0.80
EPSILON = 1e-8

# NumPy RNN defaults; preprocessing settings above remain unchanged.
INPUT_SIZE = N_MFCC
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 7
GRADIENT_CLIP_NORM = 5.0
