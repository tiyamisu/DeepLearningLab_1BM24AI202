"""Inspect FSDD recordings and create normalized, padded MFCC splits."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from sklearn.model_selection import train_test_split

from config import (RECORDINGS_DIR, PROCESSED_DIR, OUTPUTS_DIR, SEED, N_MFCC,
                    N_MELS, FRAME_MS, HOP_MS, TARGET_SAMPLE_RATE, TRAIN_FRACTION, EPSILON)
from src.audio_loader import read_audio
from src.dataset import parse_filename, official_split, pad_sequences
from src.mfcc_extractor import extract_mfcc
from src.preprocessing import fit_normalization, normalize_sequences


def inspect_recordings(paths):
    rows, errors = [], []
    for path in paths:
        try:
            digit, speaker, index = parse_filename(path.name)
            split = official_split(index)
        except Exception as exc:
            message = f"filename: {exc}"
            errors.append({"filename": path.name, "error": message})
            rows.append({"filename": path.name, "digit": "", "speaker": "", "recording_index": "",
                         "split": "failed", "duration_seconds": "", "sample_rate_hz": "",
                         "channels": "", "audio_dtype": "", "path": path,
                         "inspection_error": message})
            continue
        try:
            sr, data = wavfile.read(path)
            if data.size == 0 or sr <= 0:
                raise ValueError("empty audio or invalid sample rate")
            rows.append({"filename": path.name, "digit": digit, "speaker": speaker,
                         "recording_index": index, "split": split,
                         "duration_seconds": len(data) / sr, "sample_rate_hz": int(sr),
                         "channels": int(data.shape[1]) if data.ndim == 2 else 1,
                         "audio_dtype": str(data.dtype), "path": path, "inspection_error": ""})
        except Exception as exc:
            message = f"audio inspection: {exc}"
            errors.append({"filename": path.name, "error": message})
            rows.append({"filename": path.name, "digit": digit, "speaker": speaker,
                         "recording_index": index, "split": split, "duration_seconds": "",
                         "sample_rate_hz": "", "channels": "", "audio_dtype": "", "path": path,
                         "inspection_error": message})
    return rows, errors


def validate_official_inventory(rows):
    if not rows:
        raise ValueError("No recordings were found.")
    per_pair = defaultdict(list)
    for row in rows:
        if not isinstance(row["digit"], int):
            continue
        per_pair[(row["digit"], row["speaker"])].append(row["recording_index"])
    speakers = {speaker for _, speaker in per_pair}
    expected_pairs = {(digit, speaker) for digit in range(10) for speaker in speakers}
    if not per_pair:
        raise ValueError("No recordings with valid FSDD filenames were found.")
    if set(per_pair) != expected_pairs:
        raise ValueError("Dataset does not contain every digit for every detected speaker; cannot verify full official convention.")
    issues = []
    for pair, ids in per_pair.items():
        if sorted(ids) != list(range(50)):
            issues.append(f"{pair}: expected each index 0-49 exactly once, found {sorted(ids)}")
    if issues:
        raise ValueError("Official FSDD index convention verification failed: " + "; ".join(issues[:8]))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_plots(rows, sequences):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    digits = Counter(r["digit"] for r in rows)
    fig, ax = plt.subplots(figsize=(9, 5)); sns.barplot(x=list(range(10)), y=[digits[d] for d in range(10)], color="#3977a8", ax=ax)
    ax.set(title="FSDD Recording Count by Digit", xlabel="Digit label", ylabel="Number of recordings"); fig.tight_layout(); fig.savefig(OUTPUTS_DIR/"class_distribution.png", dpi=300); plt.close(fig)
    speakers = Counter(r["speaker"] for r in rows)
    fig, ax = plt.subplots(figsize=(9, 5)); sns.barplot(x=list(speakers.keys()), y=list(speakers.values()), color="#4d9475", ax=ax)
    ax.set(title="FSDD Recording Count by Speaker", xlabel="Speaker", ylabel="Number of recordings"); ax.tick_params(axis="x", rotation=25); fig.tight_layout(); fig.savefig(OUTPUTS_DIR/"speaker_distribution.png", dpi=300); plt.close(fig)
    durations = [r["duration_seconds"] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5)); sns.histplot(durations, bins=35, kde=True, color="#c97942", ax=ax)
    ax.set(title="Audio Duration Distribution", xlabel="Duration (seconds)", ylabel="Recordings"); fig.tight_layout(); fig.savefig(OUTPUTS_DIR/"audio_duration_distribution.png", dpi=300); plt.close(fig)
    lengths = [len(sequences[r["filename"]]) for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5)); sns.histplot(lengths, bins=35, kde=True, color="#7259a6", ax=ax)
    ax.set(title="MFCC Sequence Length Distribution", xlabel="MFCC frames", ylabel="Recordings"); fig.tight_layout(); fig.savefig(OUTPUTS_DIR/"sequence_length_distribution.png", dpi=300); plt.close(fig)
    for digit in (0, 1, 5, 9):
        row = next(r for r in rows if r["digit"] == digit)
        matrix = sequences[row["filename"]]
        fig, ax = plt.subplots(figsize=(10, 4)); sns.heatmap(matrix.T, cmap="mako", ax=ax, cbar_kws={"label": "MFCC value"})
        ax.set(title=f"MFCC Features for Digit {digit} ({row['speaker']})", xlabel="Time frame", ylabel="MFCC coefficient"); fig.tight_layout(); fig.savefig(OUTPUTS_DIR/f"mfcc_digit_{digit}.png", dpi=300); plt.close(fig)


def run(force=False):
    if not RECORDINGS_DIR.is_dir():
        raise FileNotFoundError(f"Recordings folder is missing: {RECORDINGS_DIR}")
    paths = sorted(RECORDINGS_DIR.glob("*.wav"))
    if not paths:
        raise FileNotFoundError(f"Recordings folder is empty: {RECORDINGS_DIR}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    expected_outputs = [PROCESSED_DIR/n for n in ("train.npz", "validation.npz", "test.npz", "normalization_stats.npz", "dataset_manifest.csv", "dataset_metadata.json")]
    expected_outputs += [OUTPUTS_DIR/n for n in ("preprocessing_report.txt", "class_distribution.png", "speaker_distribution.png", "audio_duration_distribution.png", "sequence_length_distribution.png")]
    expected_outputs += [RECORDINGS_DIR.parent/"preprocessing_report.txt"]
    if not force and any(p.exists() for p in expected_outputs):
        raise FileExistsError("Processed dataset outputs already exist. Use --force to regenerate them.")

    print(f"Inspecting {len(paths)} WAV files...", flush=True)
    rows, inspection_errors = inspect_recordings(paths)
    validate_official_inventory(rows)
    if inspection_errors:
        print(f"Note: {len(inspection_errors)} file(s) failed filename/audio inspection; details will be recorded.", flush=True)
    parseable_names = {r["filename"] for r in rows if isinstance(r["digit"], int)}
    mfccs, failures = {}, [e for e in inspection_errors if e["filename"] not in parseable_names]
    feature_rows = [r for r in rows if isinstance(r["digit"], int)]
    for i, row in enumerate(feature_rows, 1):
        try:
            if row.get("inspection_error"):
                raise ValueError(row["inspection_error"])
            audio, original_sr, dtype = read_audio(row["path"], TARGET_SAMPLE_RATE)
            feats = extract_mfcc(audio, TARGET_SAMPLE_RATE, N_MFCC, N_MELS, FRAME_MS, HOP_MS)
            if feats.shape[0] < 1 or feats.shape[1] != N_MFCC or not np.isfinite(feats).all():
                raise ValueError(f"invalid feature matrix {feats.shape}")
            row["original_sample_rate_hz"] = original_sr
            row["audio_dtype"] = dtype
            mfccs[row["filename"]] = feats
        except Exception as exc:
            failures.append({"filename": row["filename"], "error": f"MFCC extraction: {exc}"})
        if i % 250 == 0 or i == len(feature_rows):
            print(f"Processed {i}/{len(feature_rows)} parseable recordings; failed: {len(failures)}", flush=True)
    good_rows = [r for r in rows if r["filename"] in mfccs]
    if not good_rows:
        raise RuntimeError("No recordings produced valid MFCC features.")
    # Preserve official test indices. Validation is sampled only from indices 5-49.
    test_rows = [r for r in good_rows if r["split"] == "test"]
    development = [r for r in good_rows if r["split"] == "development"]
    if len({r["digit"] for r in test_rows}) != 10 or len({r["digit"] for r in development}) != 10:
        raise ValueError("At least one digit is absent from official test or development portion.")
    dev_y = np.asarray([r["digit"] for r in development])
    train_idx, val_idx = train_test_split(np.arange(len(development)), test_size=1-TRAIN_FRACTION,
                                           random_state=SEED, stratify=dev_y)
    train_rows = [development[i] for i in train_idx]
    val_rows = [development[i] for i in val_idx]
    if set(r["filename"] for r in train_rows) & set(r["filename"] for r in val_rows + test_rows):
        raise RuntimeError("Internal split overlap detected")
    train_sequences = [mfccs[r["filename"]] for r in train_rows]
    mean, std, zero_std = fit_normalization(train_sequences, EPSILON)
    normalized = {name: normalize_sequences([mfccs[r["filename"]] for r in split], mean, std)
                  for name, split in (("train", train_rows), ("validation", val_rows), ("test", test_rows))}
    for name, split in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        arrays = pad_sequences(normalized[name], [r["digit"] for r in split])
        np.savez_compressed(PROCESSED_DIR/f"{name}.npz", **arrays)
    np.savez_compressed(PROCESSED_DIR/"normalization_stats.npz", mean=mean, std=std,
                        zero_variance_coefficients=np.flatnonzero(zero_std).astype(np.int32))
    assignments = {r["filename"]: "train" for r in train_rows}
    assignments.update({r["filename"]: "validation" for r in val_rows})
    assignments.update({r["filename"]: "test" for r in test_rows})
    manifest = []
    for r in rows:
        manifest.append({k: r.get(k, "") for k in ("filename", "digit", "speaker", "recording_index")} |
                        {"split": assignments.get(r["filename"], f"failed_{r['split']}" if r["split"] != "failed" else "failed"),
                         "duration_seconds": r.get("duration_seconds", ""),
                         "sample_rate_hz": r.get("sample_rate_hz", "")})
    write_csv(PROCESSED_DIR/"dataset_manifest.csv", manifest,
              ["filename", "digit", "speaker", "recording_index", "split", "duration_seconds", "sample_rate_hz"])
    meta = {"dataset": "Free Spoken Digit Dataset (FSDD)", "created_utc": datetime.now(timezone.utc).isoformat(),
            "seed": SEED, "official_split": "indices 0-4 test; 5-49 development, verified for each digit-speaker pair",
            "split_sizes": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
            "class_mapping": {str(i): i for i in range(10)}, "feature_config": {"type": "MFCC", "n_mfcc": N_MFCC,
            "n_mels": N_MELS, "frame_ms": FRAME_MS, "hop_ms": HOP_MS, "window": "periodic Hann",
            "target_sample_rate_hz": TARGET_SAMPLE_RATE, "fft_size": 256, "mono": True,
            "implementation": "SciPy WAV I/O and resampling; NumPy FFT; triangular Mel filters; SciPy orthonormal DCT-II"},
            "normalization": "coefficient-wise mean/std fitted only on training frames; same statistics applied to all splits; padded normalized frames are zero",
            "dtype": "float32", "mfcc_dimension": N_MFCC, "failed_recordings": len(failures)}
    (PROCESSED_DIR/"dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # Reload and validate every serialized split without pickle.
    for name, split in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        with np.load(PROCESSED_DIR/f"{name}.npz", allow_pickle=False) as data:
            x, y, lengths, mask = data["X"], data["y"], data["lengths"], data["mask"]
            assert x.dtype == np.float32 and x.shape[0] == len(split) and x.shape[2] == N_MFCC
            assert y.shape == lengths.shape == (len(split),) and mask.shape == x.shape[:2]
            assert np.array_equal(mask.sum(axis=1), lengths) and np.isfinite(x).all()
            for j, length in enumerate(lengths):
                assert mask[j, :length].all() and not mask[j, length:].any()
                assert np.all(x[j, length:] == 0)
    make_plots(good_rows, mfccs)
    # Include visual outputs created after the initial no-overwrite preflight.
    inspected_rows = [r for r in rows if not r.get("inspection_error")]
    report = ["FSDD PREPROCESSING REPORT", f"WAV files found: {len(paths)}", f"Filename-parseable recordings: {len(feature_rows)}",
              f"Audio files inspected successfully: {len(inspected_rows)}",
              f"MFCC successfully processed: {len(mfccs)}", f"Failed files: {len(failures)}",
              "Official split: indices 0-4 test; indices 5-49 development (verified across every digit-speaker pair).",
              f"Train/validation/test sizes: {len(train_rows)}/{len(val_rows)}/{len(test_rows)}",
              f"Sample rates: {dict(Counter(r['sample_rate_hz'] for r in inspected_rows))}",
              f"Channels: {dict(Counter(r['channels'] for r in inspected_rows))}",
              f"Audio data types: {dict(Counter(r['audio_dtype'] for r in inspected_rows))}",
              f"Duration min/mean/median/max seconds: {min(r['duration_seconds'] for r in inspected_rows):.6f}/{np.mean([r['duration_seconds'] for r in inspected_rows]):.6f}/{np.median([r['duration_seconds'] for r in inspected_rows]):.6f}/{max(r['duration_seconds'] for r in inspected_rows):.6f}",
              f"Digit counts: {dict(sorted(Counter(r['digit'] for r in good_rows).items()))}",
              f"Speaker counts: {dict(sorted(Counter(r['speaker'] for r in good_rows).items()))}",
              f"MFCC: {N_MFCC} coefficients, {N_MELS} Mel bands, {FRAME_MS} ms frame, {HOP_MS} ms hop, target {TARGET_SAMPLE_RATE} Hz, FFT 256",
              f"MFCC frames min/mean/max: {min(map(len,mfccs.values()))}/{np.mean([len(v) for v in mfccs.values()]):.2f}/{max(map(len,mfccs.values()))}",
              f"Normalization fitted only on training data; zero-variance coefficients: {np.flatnonzero(zero_std).tolist()}",
              "Serialized train/validation/test NPZ reload, shape, finite-value, mask, and zero-padding checks: PASS",
              "Train/test overlap check: PASS", "Failed-file details:"]
    report.extend([f"  {e['filename']}: {e['error']}" for e in failures] or ["  None"])
    report_text = "\n".join(report)+"\n"
    (OUTPUTS_DIR/"preprocessing_report.txt").write_text(report_text, encoding="utf-8")
    (RECORDINGS_DIR.parent/"preprocessing_report.txt").write_text(report_text, encoding="utf-8")
    # Refresh metadata/report with successful counts and final artifact inventory.
    meta["recordings_found"] = len(paths); meta["processed_recordings"] = len(mfccs)
    meta["digit_distribution"] = {str(k): v for k,v in sorted(Counter(r["digit"] for r in good_rows).items())}
    meta["speaker_distribution"] = dict(sorted(Counter(r["speaker"] for r in good_rows).items()))
    meta["duration_seconds"] = {"min": min(r["duration_seconds"] for r in inspected_rows), "mean": float(np.mean([r["duration_seconds"] for r in inspected_rows])),
                                 "median": float(np.median([r["duration_seconds"] for r in inspected_rows])), "max": max(r["duration_seconds"] for r in inspected_rows)}
    meta["sample_rate_distribution_hz"] = {str(k): v for k,v in sorted(Counter(r["sample_rate_hz"] for r in inspected_rows).items())}
    meta["channel_distribution"] = {str(k): v for k,v in sorted(Counter(r["channels"] for r in inspected_rows).items())}
    meta["audio_dtype_distribution"] = dict(sorted(Counter(r["audio_dtype"] for r in inspected_rows).items()))
    meta["sequence_frames"] = {"min": min(map(len,mfccs.values())), "mean": float(np.mean([len(v) for v in mfccs.values()])), "max": max(map(len,mfccs.values()))}
    (PROCESSED_DIR/"dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done. Prepared {len(mfccs)}/{len(paths)} recordings. Splits: train={len(train_rows)}, validation={len(val_rows)}, test={len(test_rows)}.", flush=True)
    print(f"Artifacts: {PROCESSED_DIR} and {OUTPUTS_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerate existing processed outputs")
    args = parser.parse_args()
    try:
        run(force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
