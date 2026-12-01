"""Filename parsing, official split checks, and safe padded-array serialization."""
import re
import numpy as np

FILENAME_RE = re.compile(r"^(?P<digit>[0-9])_(?P<speaker>[A-Za-z0-9-]+)_(?P<index>[0-9]+)\.wav$", re.I)


def parse_filename(filename):
    match = FILENAME_RE.fullmatch(filename)
    if not match:
        raise ValueError("filename must follow digit_speaker_recording-index.wav")
    digit, speaker, index = match.group("digit", "speaker", "index")
    return int(digit), speaker.lower(), int(index)


def official_split(index):
    if 0 <= index <= 4:
        return "test"
    if 5 <= index <= 49:
        return "development"
    raise ValueError(f"recording index {index} is outside official FSDD range 0-49")


def pad_sequences(sequences, labels):
    if not sequences:
        raise ValueError("cannot serialize an empty split")
    lengths = np.asarray([len(s) for s in sequences], dtype=np.int32)
    if np.any(lengths <= 0):
        raise ValueError("all MFCC sequences must have positive lengths")
    x = np.zeros((len(sequences), int(lengths.max()), 13), dtype=np.float32)
    mask = np.zeros(x.shape[:2], dtype=np.bool_)
    for i, seq in enumerate(sequences):
        if seq.ndim != 2 or seq.shape[1] != 13 or not np.isfinite(seq).all():
            raise ValueError(f"invalid sequence at row {i}: {seq.shape}")
        x[i, :len(seq)] = seq
        mask[i, :len(seq)] = True
    return {"X": x, "y": np.asarray(labels, dtype=np.int64), "lengths": lengths, "mask": mask}
