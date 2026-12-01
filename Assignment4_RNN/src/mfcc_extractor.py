"""MFCC extraction with explicit frame, Mel-filter, and DCT steps."""
import numpy as np
from scipy.fft import dct


def _hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def extract_mfcc(audio, sample_rate=8000, n_mfcc=13, n_mels=40, frame_ms=25, hop_ms=10):
    """Calculate a time-major MFCC matrix (frames, coefficients).

    Uses centered Hann-windowed power spectra, triangular Mel filters, log power,
    then orthonormal DCT-II. 8 kHz audio uses a 256-point FFT for 200-sample frames.
    """
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("audio must be non-empty and finite")
    frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    n_fft = 1 << (frame - 1).bit_length()
    # Center each analysis window on its timestamp, then center the shorter
    # Hann window inside the FFT frame (200 samples inside 256 at 8 kHz).
    padded = np.pad(audio, (frame // 2, frame // 2))
    starts = np.arange(0, max(1, padded.size - frame + 1), hop)
    frames = np.stack([padded[s:s+frame] for s in starts if s+frame <= padded.size])
    window = np.hanning(frame + 1)[:-1].astype(np.float32)
    windowed = frames * window[None, :]
    if n_fft > frame:
        left_pad = (n_fft - frame) // 2
        windowed = np.pad(windowed, ((0, 0), (left_pad, n_fft-frame-left_pad)))
    power = np.abs(np.fft.rfft(windowed, n=n_fft, axis=1)) ** 2
    mel_edges = _mel_to_hz(np.linspace(_hz_to_mel(0), _hz_to_mel(sample_rate / 2), n_mels + 2))
    frequencies = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    filters = np.zeros((n_mels, frequencies.size), dtype=np.float64)
    for i in range(n_mels):
        left, center, right = mel_edges[i:i+3]
        filters[i] = np.maximum(0.0, np.minimum((frequencies-left)/(center-left), (right-frequencies)/(right-center)))
    mel_power = power @ filters.T
    log_mel = np.log(np.maximum(mel_power, np.finfo(np.float64).tiny))
    features = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != n_mfcc or not np.isfinite(features).all():
        raise ValueError(f"invalid MFCC output: {features.shape}")
    return features
