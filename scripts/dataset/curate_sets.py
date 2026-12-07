#!/usr/bin/env python3
"""
Dataset Curation -- Quality-filtered, gender-balanced laughter stimulus sets.

Starting from the corpus index produced by ``ingest_meta.py``, this script:

1. Applies acoustic quality filters (duration 4--8 s, SNR >= 5 dB,
   effective audible span 4--8 s) and excludes speakers with flagged
   health conditions.
2. Samples one file per speaker, then draws 100 male + 100 female
   speakers (200 total) using a fixed random seed.
3. Splits them into four gender-balanced sets of 50 files each
   (25 male + 25 female).
4. Replaces 11 files identified during manual quality assurance with
   eligible alternatives (unique speakers, matching gender).
5. Converts all files from WAV to MP3 (mono, 16 kHz, 192 kbps).
6. Validates the final dataset for duration compliance, speaker
   uniqueness, and gender balance.

All randomness is seeded for full reproducibility (paper seed = 67).

Input
-----
data/interim/files.csv          Corpus index from ``ingest_meta.py``.
data/raw/laughter_only/         Raw WAV corpus.

Output
------
data/processed/sets/Set{1--4}/  200 MP3 files (50 per set).
data/interim/subsample.csv      200-file quality-filtered subsample metadata.
data/interim/sets.csv           Final set assignments with speaker IDs.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
import wave
import sys

import pandas as pd
import numpy as np


# ── Project paths ───────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

AUDIO_INPUT = RAW_DIR / "laughter_only"
SUBSAMPLE_DIR = PROCESSED_DIR / "subsample"
SETS_DIR = PROCESSED_DIR / "sets"

FILES_CSV = INTERIM_DIR / "files.csv"
SUBSAMPLE_CSV = INTERIM_DIR / "subsample.csv"
SETS_CSV = INTERIM_DIR / "sets.csv"
AMENDMENTS_CSV = INTERIM_DIR / "amendments.csv"


# ── Files flagged during manual quality assurance ───────────────────────
# These 11 files were identified by human reviewers as problematic
# (e.g. speech content, recording artefacts, ambiguous laughter) and are
# automatically replaced with eligible alternatives during set curation.
PROBLEMATIC_FILES = [
    "L1_04.wav", "L1_06.wav", "L1_16.wav", "L1_48.wav",  # Set 1
    "L2_23.wav", "L2_32.wav", "L2_37.wav",                # Set 2
    "L3_14.wav", "L3_16.wav", "L3_19.wav",                # Set 3
    "L4_26.wav"
]


# ── Utility functions ───────────────────────────────────────────────────

def ensure_dir(path: Path) -> None:
    """Create directory (and parents) if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)


def wav_duration_seconds(path: Path) -> Optional[float]:
    """Return the duration of a WAV file in seconds (from header)."""
    try:
        with closing(wave.open(str(path), 'rb')) as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return None


def compute_snr_db(path: Path) -> Optional[float]:
    """Estimate signal-to-noise ratio (dB) using a frame-level percentile method.

    The audio is split into 20 ms frames.  SNR is defined as
    ``20 * log10(P90_rms / P10_rms)`` where P90 and P10 are the 90th and
    10th percentile of frame-level RMS values, approximating signal and
    noise floors respectively.
    """
    try:
        with closing(wave.open(str(path), 'rb')) as w:
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            rate = w.getframerate()
            n_frames = w.getnframes()
            raw = w.readframes(n_frames)

        # Decode raw PCM bytes into a numeric array
        if sampwidth == 1:
            data = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
            scale = 128.0
        elif sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16)
            scale = 32768.0
        elif sampwidth == 3:
            a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            b = (a[:,0].astype(np.int32) | (a[:,1].astype(np.int32) << 8) | (a[:,2].astype(np.int32) << 16))
            b = (b.astype(np.int32) << 8) >> 8
            data = b
            scale = 8388608.0
        else:
            data = np.frombuffer(raw, dtype=np.int32)
            scale = 2147483648.0

        # Down-mix to mono (average across channels)
        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        x = np.asarray(data, dtype=np.float32) / float(scale)

        # Frame-based RMS (20ms windows)
        win = max(int(rate * 0.02), 1)
        if x.size < win:
            rms = np.sqrt(np.mean(x ** 2) + 1e-12)
            return 20.0 * np.log10(max(rms, 1e-9) / 1e-9)

        n = (x.size // win) * win
        xf = x[:n].reshape(-1, win)
        frame_rms = np.sqrt(np.mean(xf ** 2, axis=1) + 1e-12)

        # SNR: 90th percentile / 10th percentile
        noise = max(np.percentile(frame_rms, 10), 1e-9)
        signal = max(np.percentile(frame_rms, 90), 1e-9)
        return float(20.0 * np.log10(signal / noise))
    except Exception:
        return None


def effective_span_seconds(path: Path, thresh_db: float = -40.0, frame_hz: int = 50) -> Optional[float]:
    """Return the duration (s) between the first and last audible frame.

    An "active" frame is one whose RMS level exceeds *thresh_db* dBFS.
    This metric guards against clips that are mostly silence with a
    brief burst of laughter, ensuring sufficient audible content.
    """
    try:
        with closing(wave.open(str(path), 'rb')) as w:
            n_channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            rate = w.getframerate()
            raw = w.readframes(w.getnframes())

        # Decode
        if sampwidth == 2:
            data = np.frombuffer(raw, dtype=np.int16)
            scale = 32768.0
        else:
            return None

        if n_channels > 1:
            data = data.reshape(-1, n_channels).mean(axis=1)

        x = np.asarray(data, dtype=np.float32) / float(scale)

        win = max(int(rate / frame_hz), 1)
        n = (x.size // win) * win
        if n == 0:
            return 0.0

        xf = x[:n].reshape(-1, win)
        frame_rms = np.sqrt(np.mean(xf ** 2, axis=1) + 1e-12)
        frame_db = 20.0 * np.log10(np.maximum(frame_rms, 1e-9))
        active = frame_db >= thresh_db

        if not np.any(active):
            return 0.0

        first = int(np.argmax(active))
        last = int(len(active) - np.argmax(active[::-1]) - 1)
        span_frames = (last - first + 1)
        return float(span_frames * win / rate)
    except Exception:
        return None


def convert_to_mp3(wav_path: Path, mp3_path: Path, force: bool = False) -> bool:
    """Convert a WAV file to mono 16 kHz / 192 kbps MP3 via ffmpeg."""
    if mp3_path.exists() and not force:
        try:
            if mp3_path.stat().st_mtime >= wav_path.stat().st_mtime:
                return True
        except Exception:
            pass

    cmd = [
        "ffmpeg", "-y" if force else "-n", "-hide_banner", "-loglevel", "error",
        "-i", str(wav_path), "-ac", "1", "-ar", "16000", "-b:a", "192k", str(mp3_path)
    ]

    try:
        subprocess.run(cmd, check=True)
        return True
    except Exception:
        return False


# ── Main workflow ───────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Curate quality-filtered, gender-balanced laughter stimulus sets."
    )
    parser.add_argument("--seed", type=int, default=67,
                        help="Random seed for sampling and set splitting (paper default: 67)")
    parser.add_argument("--replacement-seed", type=int, default=8050,
                        help="Random seed for QA replacement selection (paper default: 8050)")
    parser.add_argument("--min-duration", type=float, default=4.0,
                        help="Minimum clip duration in seconds")
    parser.add_argument("--max-duration", type=float, default=8.0,
                        help="Maximum clip duration in seconds")
    parser.add_argument("--min-snr-db", type=float, default=5.0,
                        help="Minimum signal-to-noise ratio in dB")
    parser.add_argument("--min-effective-span", type=float, default=4.0,
                        help="Minimum effective audible span in seconds")
    parser.add_argument("--max-effective-span", type=float, default=8.0,
                        help="Maximum effective audible span in seconds")
    parser.add_argument("--force", action="store_true",
                        help="Delete existing outputs and regenerate from scratch")
    args = parser.parse_args()

    print("=" * 80)
    print("COMPLETE LAUGHTER DATASET GENERATION")
    print("=" * 80)
    print(f"Parameters:")
    print(f"  Seed: {args.seed}")
    print(f"  Replacement seed: {args.replacement_seed}")
    print(f"  Duration window: [{args.min_duration}, {args.max_duration}]s")
    print(f"  SNR threshold: ≥{args.min_snr_db} dB")
    print(f"  Effective span: [{args.min_effective_span}, {args.max_effective_span}]s")
    print(f"  Auto-remove problematic: {len(PROBLEMATIC_FILES)} files")
    print("=" * 80)

    # ── Step 0: Clean existing outputs (force mode only) ──────────────────
    if args.force:
        print("\n[0/6] Cleaning existing outputs...")
        for path in [SUBSAMPLE_DIR, SETS_DIR, SUBSAMPLE_CSV, SETS_CSV, AMENDMENTS_CSV]:
            if path.exists():
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
        print("  ✓ Cleaned")

    # ── Step 1: Quality-filtered subsample (100 male + 100 female) ────────
    print("\n[1/6] Creating quality-filtered subsample (100♂ + 100♀)...")

    if not FILES_CSV.exists():
        print(f"  ✗ Error: {FILES_CSV} not found. Run ingest_meta.py first.")
        sys.exit(1)

    files_df = pd.read_csv(FILES_CSV)
    required_cols = {"file_path", "speaker_id", "gender"}
    missing_cols = sorted(list(required_cols - set(files_df.columns)))
    if missing_cols:
        print(f"  ✗ Error: {FILES_CSV} is missing required columns: {missing_cols}")
        sys.exit(1)

    files_df["gender"] = files_df["gender"].astype(str).str.strip().str.lower()

    # Exclude speakers with flagged health conditions
    if "health_issue" in files_df.columns:
        files_df = files_df[(files_df["health_issue"].isna()) | (~files_df["health_issue"].astype(bool))]

    # Verify that indexed file paths point to existing files on disk
    exists_mask = files_df["file_path"].astype(str).apply(lambda p: Path(p).exists())
    missing_n = int((~exists_mask).sum())
    if missing_n > 0:
        example_missing = files_df.loc[~exists_mask, "file_path"].astype(str).head(3).tolist()
        print(f"  ✗ Error: {missing_n}/{len(files_df)} file paths in {FILES_CSV} do not exist on disk.")
        print("    Example missing paths:")
        for p in example_missing:
            print(f"      - {p}")
        print("    Fix: re-run ingest so file_path matches your directory layout:")
        print("      python scripts/dataset/ingest_meta.py \\")
        print("        --input-dir data/raw/laughter_only \\")
        print("        --meta data/raw/meta/all_meta.csv \\")
        print("        --out data/interim/files.csv")
        sys.exit(1)

    # Apply acoustic quality filters (duration, SNR, effective span)
    eligible = []
    for _, row in files_df.iterrows():
        path = Path(str(row["file_path"]))
        if not path.exists():
            continue

        dur = wav_duration_seconds(path)
        if dur is None or dur < args.min_duration or dur > args.max_duration:
            continue

        snr = compute_snr_db(path)
        if snr is None or snr < args.min_snr_db:
            continue

        span = effective_span_seconds(path, thresh_db=-40.0)
        if span is None or span < args.min_effective_span or span > args.max_effective_span:
            continue

        sid_raw = row.get("speaker_id", "")
        sid = "" if pd.isna(sid_raw) else str(sid_raw).strip().lower()
        if not sid:
            continue  # speaker ID required for uniqueness constraint

        eligible.append({
            "file_path": str(path),
            "speaker_id": sid,
            "gender": str(row["gender"]).lower(),
            "duration_s": dur,
            "snr_db": snr,
            "effective_span_s": span,
        })

    eligible_df = pd.DataFrame(
        eligible,
        columns=["file_path", "speaker_id", "gender", "duration_s", "snr_db", "effective_span_s"],
    )
    if eligible_df.empty:
        print("  ✗ Error: No eligible files after applying filters (duration/SNR/effective span/health/speaker_id).")
        print("    Try loosening thresholds, or verify your inputs are correct.")
        sys.exit(1)

    # Retain at most one file per speaker (randomly chosen, seeded)
    eligible_df = eligible_df.sample(frac=1.0, random_state=args.seed).drop_duplicates(
        subset=["speaker_id"], keep="first"
    )

    males = eligible_df[eligible_df["gender"] == "male"].sample(n=100, random_state=args.seed)
    females = eligible_df[eligible_df["gender"] == "female"].sample(n=100, random_state=args.seed + 1)

    # Copy selected files into the subsample directory
    ensure_dir(SUBSAMPLE_DIR / "male")
    ensure_dir(SUBSAMPLE_DIR / "female")

    subsample_records = []
    for _, row in pd.concat([males, females]).iterrows():
        src = Path(row["file_path"])
        gender = row["gender"]
        dst_dir = SUBSAMPLE_DIR / gender
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        subsample_records.append({
            "file_path": row["file_path"],
            "speaker_id": row["speaker_id"],
            "gender": gender,
            "duration_s": row["duration_s"],
            "snr_db": row["snr_db"],
            "effective_span_s": row["effective_span_s"],
            "subset_path": str(dst),
            "seed": args.seed,
        })

    subsample_df = pd.DataFrame(subsample_records)
    subsample_df.drop(columns=["subset_path"], errors="ignore").to_csv(SUBSAMPLE_CSV, index=False)
    print(f"  ✓ Created subsample: {len(subsample_df)} files")

    # ── Step 2: Split into 4 gender-balanced sets (25 M + 25 F each) ─────
    print("\n[2/6] Splitting into 4 balanced sets...")

    males_sub = subsample_df[subsample_df["gender"] == "male"].sample(frac=1.0, random_state=args.seed)
    females_sub = subsample_df[subsample_df["gender"] == "female"].sample(frac=1.0, random_state=args.seed + 1)

    male_chunks = [males_sub.iloc[i:i+25].copy() for i in range(0, 100, 25)]
    female_chunks = [females_sub.iloc[i:i+25].copy() for i in range(0, 100, 25)]

    sets_records = []
    for set_idx in range(4):
        set_num = set_idx + 1
        set_dir = SETS_DIR / f"Set{set_num}"
        ensure_dir(set_dir)

        combined = pd.concat([male_chunks[set_idx], female_chunks[set_idx]], ignore_index=True)
        combined = combined.sample(frac=1.0, random_state=args.seed + 100 + set_idx).reset_index(drop=True)

        for i, row in combined.iterrows():
            new_name = f"L{set_num}_{i+1:02d}.wav"
            src = Path(row["subset_path"])
            dst = set_dir / new_name
            shutil.copy2(src, dst)

            sets_records.append({
                "new_filename": new_name,
                "speaker_id": row["speaker_id"],
                "gender": row["gender"],
                "set": f"Set{set_num}",
            })

    sets_df = pd.DataFrame(sets_records)

    # Sort by set and index for deterministic ordering
    sets_df['sort_key'] = sets_df['new_filename'].apply(
        lambda x: (x.split('_')[0], int(x.split('_')[1].split('.')[0]))
    )
    sets_df = sets_df.sort_values('sort_key').drop(columns=['sort_key'])

    sets_df.to_csv(SETS_CSV, index=False)
    print(f"  ✓ Created 4 sets: {len(sets_df)} files")

    # ── Step 3: Replace QA-flagged files with eligible alternatives ─────
    print(f"\n[3/6] Removing {len(PROBLEMATIC_FILES)} problematic files and finding replacements...")

    problematic_set = set([p.lower() for p in PROBLEMATIC_FILES])
    problematic_rows = sets_df[sets_df["new_filename"].str.lower().isin(problematic_set)].copy()

    if len(problematic_rows) > 0:
        # Remove from disk and metadata
        for _, row in problematic_rows.iterrows():
            wav_path = SETS_DIR / row["set"] / row["new_filename"]
            if wav_path.exists():
                wav_path.unlink()

        sets_df = sets_df[~sets_df["new_filename"].str.lower().isin(problematic_set)]

        # Collect already-used files and speakers for uniqueness constraints
        used_basenames = set(subsample_df["subset_path"].apply(lambda p: Path(p).name))
        global_speakers = set(sets_df["speaker_id"].dropna().str.lower())

        # Find replacement candidates that satisfy all constraints
        amendments = []
        for set_name, grp in problematic_rows.groupby("set"):
            set_num = int(set_name[3:])
            set_dir = SETS_DIR / set_name

            # Determine how many replacements are needed per gender
            need_by_gender = grp.groupby("gender").size().to_dict()

            # Existing speakers in this set
            set_speakers = set(
                sets_df[sets_df["set"] == set_name]["speaker_id"].dropna().str.lower()
            )

            # Next available file index within this set
            max_idx = max([
                int(f.stem.split("_")[1]) for f in set_dir.glob(f"L{set_num}_*.wav")
            ] + [50])
            next_idx = max_idx + 1

            for gender, count in need_by_gender.items():
                # Candidate pool: same gender, not already used, unique speaker
                candidates = files_df[
                    (files_df["gender"] == gender) &
                    (~files_df["file_path"].apply(lambda p: Path(p).name).isin(used_basenames)) &
                    (~files_df.get("speaker_id", pd.Series(dtype=str)).str.lower().isin(global_speakers)) &
                    (~files_df.get("speaker_id", pd.Series(dtype=str)).str.lower().isin(set_speakers))
                ].sample(frac=1.0, random_state=args.replacement_seed + int(set_name[3:]))

                # Apply duration filter to candidates
                valid = []
                for _, cand in candidates.iterrows():
                    cand_path = Path(cand["file_path"])
                    dur = wav_duration_seconds(cand_path)
                    if dur and args.min_duration <= dur <= args.max_duration:
                        valid.append((cand_path, cand.get("speaker_id", "unknown")))
                        if len(valid) >= count:
                            break

                # Add replacements
                for src_path, spk in valid[:count]:
                    new_name = f"L{set_num}_{next_idx:02d}.wav"
                    next_idx += 1
                    dst = set_dir / new_name
                    shutil.copy2(src_path, dst)

                    sets_df = pd.concat([sets_df, pd.DataFrame([{
                        "new_filename": new_name,
                        "speaker_id": str(spk).lower(),
                        "gender": gender,
                        "set": set_name,
                    }])], ignore_index=True)

                    global_speakers.add(str(spk).lower())
                    set_speakers.add(str(spk).lower())

        # Re-sort after adding replacements
        sets_df['sort_key'] = sets_df['new_filename'].apply(
            lambda x: (x.split('_')[0], int(x.split('_')[1].split('.')[0]))
        )
        sets_df = sets_df.sort_values('sort_key').drop(columns=['sort_key'])

        sets_df.to_csv(SETS_CSV, index=False)
        print(f"  ✓ Replaced {len(problematic_rows)} files")
    else:
        print(f"  ✓ No problematic files found in current sets")

    # ── Step 4: Convert WAV -> MP3 (mono, 16 kHz, 192 kbps) ──────────────
    print("\n[4/6] Converting all WAVs to MP3...")

    converted = 0
    for wav in SETS_DIR.rglob("*.wav"):
        mp3 = wav.with_suffix(".mp3")
        if convert_to_mp3(wav, mp3, force=True):
            wav.unlink()
            converted += 1

    # Reflect the extension change in the metadata
    sets_df["new_filename"] = sets_df["new_filename"].str.replace(".wav", ".mp3")

    # Deterministic sort
    sets_df['sort_key'] = sets_df['new_filename'].apply(
        lambda x: (x.split('_')[0], int(x.split('_')[1].split('.')[0]))
    )
    sets_df = sets_df.sort_values('sort_key').drop(columns=['sort_key'])

    sets_df.to_csv(SETS_CSV, index=False)

    print(f"  ✓ Converted {converted} files to MP3")

    # ── Step 5: Validate dataset integrity ────────────────────────────────
    print("\n[5/6] Validating outputs...")

    problems = []

    # Verify that every file in the metadata exists on disk
    for _, row in sets_df.iterrows():
        filename = row['new_filename']
        set_path = SETS_DIR / row['set'] / filename
        if not set_path.exists():
            problems.append(f"{row['set']}/{filename}: MISSING FROM DISK")

    # Check that all MP3 durations fall within the specified range
    for mp3 in SETS_DIR.rglob("*.mp3"):
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(mp3)],
                capture_output=True, text=True, check=True
            )
            import json
            data = json.loads(result.stdout)
            duration = float(data["format"]["duration"])
            if duration < args.min_duration or duration > args.max_duration:
                problems.append(f"{mp3.parent.name}/{mp3.name}: {duration:.3f}s")
        except:
            problems.append(f"{mp3.parent.name}/{mp3.name}: ERROR")

    counts = sets_df["speaker_id"].value_counts()
    dups = counts[counts > 1]

    if problems:
        print(f"  ✗ Duration violations: {len(problems)}")
        for p in problems[:5]:
            print(f"    - {p}")
    else:
        print(f"  ✓ Duration compliance: 100%")

    if not dups.empty:
        print(f"  ✗ Duplicate speakers: {len(dups)}")
    else:
        print(f"  ✓ Speaker uniqueness: 100%")

    # ── Step 6: Summary ───────────────────────────────────────────────────
    print("\n[6/6] Generation complete!")
    print("=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)
    print(f"Total files: {len(list(SETS_DIR.rglob('*.mp3')))} MP3s")
    print(f"Files per set:")
    for s, c in sets_df.groupby("set")["new_filename"].count().items():
        print(f"  {s}: {c} files")
    print(f"\nGender balance:")
    gender_balance = sets_df.groupby(["set", "gender"])["new_filename"].count().unstack(fill_value=0)
    print(gender_balance)

    if not problems and dups.empty:
        print("\nALL CHECKS PASSED")
    else:
        print("\nVALIDATION FAILED - SEE ISSUES ABOVE")
    print("=" * 80)


if __name__ == "__main__":
    main()
