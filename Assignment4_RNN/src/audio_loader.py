"""Safe WAV loading and basic audio validation using SciPy."""
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from math import gcd


def read_audio(path: Path, target_sample_rate: int = 8000):
    """Return finite mono float32 audio and original audio metadata."""
    sample_rate, raw = wavfile.read(path)
    if raw.size == 0:
        raise ValueError("empty audio")
    original_dtype = str(raw.dtype)
    if np.issubdtype(raw.dtype, np.integer):
        info = np.iinfo(raw.dtype)
        # Map signed PCM to approximately [-1, 1); handle unsigned PCM around midpoint.
        if info.min < 0:
            audio = raw.astype(np.float32) / max(abs(info.min), info.max)
        else:
            audio = (raw.astype(np.float32) - (info.max + 1) / 2) / ((info.max + 1) / 2)
    elif np.issubdtype(raw.dtype, np.floating):
        audio = raw.astype(np.float32)
    else:
        raise ValueError(f"unsupported audio dtype: {raw.dtype}")
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    elif audio.ndim != 1:
        raise ValueError(f"expected mono or stereo audio, got shape {audio.shape}")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinity")
    if sample_rate <= 0:
        raise ValueError(f"invalid sample rate: {sample_rate}")
    if sample_rate != target_sample_rate:
        factor = gcd(int(sample_rate), int(target_sample_rate))
        audio = resample_poly(audio, target_sample_rate // factor, sample_rate // factor).astype(np.float32)
    return audio, int(sample_rate), original_dtype
