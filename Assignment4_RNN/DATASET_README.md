# Spoken Digit MFCC Dataset Preparation

## Dataset and split

This project prepares the [Free Spoken Digit Dataset (FSDD)](https://github.com/Jakobovski/free-spoken-digit-dataset), a collection of WAV recordings of English digits 0–9. A WAV file stores sampled audio amplitude values together with properties such as sample rate, channel count, and sample encoding. The supplied folder is `data/recordings/`; original recordings are read without modification.

FSDD filenames use `digit_speaker_index.wav`, for example `0_george_0.wav`. The official repository documents indices 0–4 (inclusive) as test recordings and indices 5–49 as training recordings. The preparation script checks this complete 0–49 index range for each digit-speaker pair before creating splits. The official test partition is retained as test. The official training portion is divided deterministically and with digit stratification into 80% train and 20% validation using seed 42. No file can enter two splits.

## Audio and MFCC features

MFCC means Mel-Frequency Cepstral Coefficients. Speech is divided into short overlapping frames; a spectrum is summarized on the perceptual Mel frequency scale, log energy is taken, and a discrete cosine transform compacts the result. The coefficients describe the changing spectral envelope of speech and are commonly used as compact acoustic features. The feature sequence retains time order, which lets a recurrent model observe how the spoken sound develops.

The script reads each WAV with SciPy, converts multichannel audio to mono by averaging channels, scales integer PCM into floating point, rejects non-finite samples, and resamples only when necessary. Current supplied recordings are all mono, 8 kHz, signed 16-bit PCM, so no resampling is needed. MFCC configuration: 13 coefficients, 40 triangular Mel bands, 25 ms Hann windows, 10 ms frame hop, centered framing, 256 point FFT at 8 kHz, log Mel power, and orthonormal DCT-II. Results have shape `(time_frames, 13)` and are stored as float32.

Different utterance durations produce different frame counts. Original lengths are retained. Each split is independently padded on the right to its own longest sequence, with a Boolean mask identifying valid frames. After standardization, padding remains exactly zero. A masked NumPy RNN can use the lengths or mask to leave its hidden state unchanged at padded steps.

## Normalization

The mean and standard deviation for each coefficient are computed over all valid frames of the training recordings only. Those same values are applied to train, validation, and official test recordings. Near-zero standard deviations are replaced with 1.0 and listed in the saved stats. This prevents validation or test information from influencing normalization.

## Files and use

Run from this folder:

```powershell
python -m pip install -r requirements.txt
python prepare_dataset.py --help
python prepare_dataset.py
```

The script refuses to overwrite generated outputs unless `--force` is given. Outputs are under `data/processed/`: `train.npz`, `validation.npz`, and `test.npz` each contain `X`, `y`, `lengths`, and `mask`; `normalization_stats.npz` contains `mean`, `std`, and zero-variance coefficient indices; the CSV manifest records file identity, digit, speaker, index, split, duration, and original sample rate. `dataset_metadata.json` records configuration and statistics. `outputs/preprocessing_report.txt` and plots summarize the data.

Load without pickle:

```python
import numpy as np
with np.load("data/processed/train.npz", allow_pickle=False) as data:
    X, y = data["X"], data["y"]
    lengths, mask = data["lengths"], data["mask"]
```

## Observed data and preprocessing results

The supplied folder contained 3,000 WAV recordings. All 3,000 filenames and audio files were readable and all 3,000 produced finite MFCC matrices. Each digit has 300 recordings. The six speakers (`george`, `jackson`, `lucas`, `nicolas`, `theo`, `yweweler`) each have 500 recordings. Audio is mono signed 16-bit PCM at 8,000 Hz throughout. Durations range from 0.143500 to 2.282750 seconds; mean duration is 0.437434 seconds and median is 0.419813 seconds.

The official split yielded 300 test recordings (indices 0–4 per digit-speaker pair) and 2,700 development recordings (indices 5–49). Development was divided into 2,160 training and 540 validation recordings, with 216/54 examples per digit respectively. MFCC sequences range from 15 to 229 frames, with a mean of 44.25 frames. All serialized arrays reload successfully, all dimensions and masks are consistent, and no failed recordings or train/test overlaps were found. Training-only normalization was confirmed; no coefficient had near-zero standard deviation.

The generated report, detailed metadata, and plots are saved in `data/preprocessing_report.txt`, `data/processed/dataset_metadata.json`, and `outputs/`. These values are calculated from the supplied recordings during execution.
