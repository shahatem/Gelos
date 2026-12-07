#!/usr/bin/env python3
"""
Corpus Indexing -- Scan raw laughter audio files and join with speaker metadata.

Walks a directory of WAV files, extracts a speaker identifier from each
filename (e.g. ``m12_laughter.wav`` -> speaker ``m12``), and merges the
result with demographic metadata (gender, age, country, health flag)
from ``all_meta.csv``.

Input
-----
--input-dir   Directory of raw laughter WAV files.
--meta        Speaker metadata CSV (speaker_id, gender, age, country,
              language, health flag).

Output
------
--out         ``data/interim/files.csv`` -- one row per audio file with
              speaker metadata attached.
"""

import argparse
import re
from pathlib import Path
from typing import Optional

import pandas as pd


# Matches corpus filenames of the form  <gender><id>_laughter[...].wav
# where gender ∈ {m, f, o} and id is numeric.  Trailing copy indicators
# (e.g. " 2", "(1)") produced by the OS are tolerated.
FILENAME_REGEX = re.compile(
    r"^([mfo])(\d+)(?:_([0-9]+))?_laughter(?:[\s\(]*\d+[\)]*)?\.wav$",
    re.IGNORECASE,
)


def parse_speaker_id(filename: str) -> Optional[str]:
    """Extract the speaker identifier (e.g. ``m12``) from a WAV filename.

    Two parsing strategies are attempted:
      1. Full regex match against the canonical filename pattern.
      2. Fallback: strip extension and OS-added decorations, then parse
         the leading ``<gender><digits>`` prefix.

    Returns None if neither strategy succeeds.
    """
    m = FILENAME_REGEX.match(filename)
    if m:
        prefix, digits, _ = m.groups()
        return f"{prefix.lower()}{digits}"

    # Fallback -- strip extension and trailing copy indicators
    base = re.sub(r"\.[Ww][Aa][Vv]$", "", filename)
    base = re.sub(r"[\s\(]*\d+[\)]*$", "", base)
    m2 = re.match(r"^([mfo])(\d+)", base, re.IGNORECASE)
    if m2:
        prefix, digits = m2.groups()
        return f"{prefix.lower()}{digits}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Index laughter-only files and join with speaker metadata.")
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing laughter-only WAV files")
    parser.add_argument("--meta", required=True, type=Path, help="Path to data/raw/meta/all_meta.csv")
    parser.add_argument("--out", required=True, type=Path, help="Output CSV path for data/interim/files.csv")
    args = parser.parse_args()

    input_dir: Path = args.input_dir
    meta_csv: Path = args.meta
    out_csv: Path = args.out

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not meta_csv.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_csv}")

    # ── Load speaker-level demographic metadata ──────────────────────────
    # The provided CSV has no header row; columns are assigned manually.
    speakers = pd.read_csv(
        meta_csv,
        header=None,
        names=["speaker_id", "gender", "age", "country", "language", "flag"],
        skip_blank_lines=True,
        skipinitialspace=True,
    )
    speakers["speaker_id"] = speakers["speaker_id"].astype(str).str.strip().str.lower()
    speakers["gender"] = speakers["gender"].astype(str).str.strip().str.lower()

    # Health flag: speakers marked "yes" have reported health conditions
    # and are excluded downstream (see curate_sets.py).
    speakers["flag"] = speakers["flag"].astype(str).str.strip().str.lower()
    speakers["health_issue"] = speakers["flag"].isin(["yes", "true", "1", "y"])

    # ── Scan the audio directory for WAV files ─────────────────────────
    files = []
    for path in input_dir.rglob("*.wav"):
        sid = parse_speaker_id(path.name)
        files.append({"file_path": str(path), "speaker_id": sid})
    df = pd.DataFrame(files)

    # Drop files whose filename could not be mapped to a speaker ID.
    before = len(df)
    df = df[df["speaker_id"].notna()].copy()
    df["speaker_id"] = df["speaker_id"].astype(str).str.strip().str.lower()
    df = df[df["speaker_id"] != ""]
    dropped = before - len(df)
    if dropped > 0:
        print(f"Dropped {dropped} files with unparseable speaker_id")

    # ── Merge audio index with speaker metadata ────────────────────────
    merged = df.merge(
        speakers[["speaker_id", "gender", "health_issue", "flag"]],
        on="speaker_id",
        how="left",
    )
    merged["has_speaker_meta"] = merged["gender"].notna()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"✓ Wrote file index: {out_csv} (rows: {len(merged)})")


if __name__ == "__main__":
    main()
