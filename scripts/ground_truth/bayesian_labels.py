#!/usr/bin/env python3
"""
Bayesian Ground-Truth Labels -- Authenticity classification from crowd ratings.



For each audio file, multiple annotators rated laughter as either
A (authentic) or B (posed / not authentic).  This script aggregates
those binary ratings using a Beta--Binomial model with a Jeffreys prior::

    posterior  ~  Beta(alpha0 + n_A,  beta0 + n_B)

where ``alpha0 = beta0 = 0.5`` (Jeffreys prior).

A file is labeled **A** (authentic) or **B** (not authentic) when the
posterior certainty ``max(P(p > 0.5), P(p < 0.5))`` exceeds a threshold
(default: 95 %); otherwise the file is labeled **unclear** and excluded
from downstream classification experiments.

Input
-----
data/raw/annotations/laughter_cleaned_all.xlsx
    Required columns: ID, Response (A | B), File (e.g. L1_01.mp3).

Output
------
outputs/analysis/file_classification_bayes.csv
    Full Bayesian aggregation with posterior statistics per file.
outputs/analysis/file_classification_bayes_labels_ab.csv
    Only files with clear A or B labels (unclear excluded).
outputs/classify_input/A/ and B/
    Labeled MP3 files copied for downstream LLM classification.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import beta


def compute_bayes_columns(
    df: pd.DataFrame, alpha0: float, beta0: float, thr: float,
) -> pd.DataFrame:
    """Compute Bayesian posterior statistics and assign labels (vectorized).

    For each file with ``n_A`` 'authentic' and ``n_B`` 'not authentic'
    votes, the posterior is ``Beta(alpha0 + n_A, beta0 + n_B)``.

    Columns added to *df*:
        alpha_post, beta_post  -- posterior parameters.
        pA_gt_0_5              -- P(p_authentic > 0.5).
        certainty              -- max(pA_gt_0_5, 1 - pA_gt_0_5).
        ci95_low, ci95_high    -- 95 % credible interval for p_authentic.
        label95                -- 'A', 'B', or 'unclear' at *thr* certainty.
    """
    alpha_post = alpha0 + df["A"]
    beta_post = beta0 + df["B"]

    df["alpha_post"] = alpha_post
    df["beta_post"] = beta_post
    df["pA_gt_0_5"] = 1.0 - beta.cdf(0.5, alpha_post, beta_post)
    df["certainty"] = np.maximum(df["pA_gt_0_5"], 1.0 - df["pA_gt_0_5"])
    df["ci95_low"] = beta.ppf(0.025, alpha_post, beta_post)
    df["ci95_high"] = beta.ppf(0.975, alpha_post, beta_post)

    df["label95"] = np.where(
        df["certainty"] >= thr,
        np.where(df["pA_gt_0_5"] >= 0.5, "A", "B"),
        "unclear",
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bayesian aggregation of crowd A/B ratings into per-file authenticity labels."
    )
    parser.add_argument(
        "--input-xlsx",
        type=Path,
        default=Path("data/raw/annotations/laughter_cleaned_all.xlsx"),
        help="Path to laughter_cleaned_all.xlsx.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("outputs/analysis/file_classification_bayes.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--sets-csv",
        type=Path,
        default=Path("data/interim/sets.csv"),
        help="Path to sets.csv to map File -> speaker_id.",
    )
    parser.add_argument(
        "--out-csv-ab",
        type=Path,
        default=Path("outputs/analysis/file_classification_bayes_labels_ab.csv"),
        help="Output CSV path with only label95 in {A,B} (no unclear).",
    )
    parser.add_argument(
        "--extract-audio",
        action="store_true",
        default=True,
        help="Extract A/B-labeled MP3 files into a testing folder for classify_laughter.py (default: on).",
    )
    parser.add_argument(
        "--audio-src-dir",
        type=Path,
        default=Path("data/processed/sets"),
        help="Root directory containing Set1..Set4 with MP3s.",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=Path("outputs/classify_input"),
        help="Destination root directory for extracted MP3s (subfolders A/ and B/ will be created).",
    )
    parser.add_argument(
        "--clean-extract",
        action="store_true",
        default=True,
        help="Remove existing extracted MP3s in extract-dir before copying (default: on).",
    )
    parser.add_argument("--alpha0", type=float, default=0.5,
                        help="Beta prior alpha parameter (Jeffreys: 0.5)")
    parser.add_argument("--beta0", type=float, default=0.5,
                        help="Beta prior beta parameter (Jeffreys: 0.5)")
    parser.add_argument("--thr", type=float, default=0.95,
                        help="Posterior certainty threshold for A/B labeling (paper: 0.95)")
    args = parser.parse_args()

    if not args.input_xlsx.exists():
        raise FileNotFoundError(f"Input XLSX not found: {args.input_xlsx}")

    df = pd.read_excel(args.input_xlsx)
    required = {"ID", "Response", "File"}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise ValueError(f"Missing required columns in XLSX: {missing}. Found: {list(df.columns)}")

    # Normalize raw annotation values
    df["Response"] = df["Response"].astype(str).str.strip().str.upper()
    df["File"] = df["File"].astype(str).str.strip()

    # Extract the set level from the filename (L1 / L2 / L3 / L4)
    df["Level"] = df["File"].str.extract(r"^(L\d)_")[0]
    df["Level"] = df["Level"].astype(str).str.strip()

    # Aggregate per-file: count A (authentic) and B (not authentic) votes
    file_counts = (
        df.pivot_table(index=["File", "Level"], columns="Response", aggfunc="size", fill_value=0)
        .reset_index()
        .rename_axis(None, axis=1)
    )
    for col in ["A", "B"]:
        if col not in file_counts.columns:
            file_counts[col] = 0

    file_counts["A"] = file_counts["A"].astype(int)
    file_counts["B"] = file_counts["B"].astype(int)
    file_counts["n"] = file_counts["A"] + file_counts["B"]
    file_counts["p_hat"] = file_counts["A"] / file_counts["n"]
    file_counts["Difference"] = file_counts["A"] - file_counts["B"]

    bayes_df = compute_bayes_columns(file_counts, args.alpha0, args.beta0, args.thr)

    # Join with speaker IDs from the set assignment metadata
    if not args.sets_csv.exists():
        raise FileNotFoundError(f"sets.csv not found: {args.sets_csv}")
    sets_df = pd.read_csv(args.sets_csv)
    required_sets_cols = {"new_filename", "speaker_id"}
    missing_sets_cols = sorted(list(required_sets_cols - set(sets_df.columns)))
    if missing_sets_cols:
        raise ValueError(
            f"sets.csv missing required columns: {missing_sets_cols}. Found: {list(sets_df.columns)}"
        )
    sets_map = sets_df[["new_filename", "speaker_id"]].copy()
    sets_map["new_filename"] = sets_map["new_filename"].astype(str).str.strip()
    sets_map["speaker_id"] = sets_map["speaker_id"].astype(str).str.strip().str.lower()
    sets_map = sets_map.rename(columns={"new_filename": "File"})

    bayes_df = bayes_df.merge(sets_map, on="File", how="left", validate="one_to_one")
    if bayes_df["speaker_id"].isna().any():
        missing = bayes_df.loc[bayes_df["speaker_id"].isna(), "File"].astype(str).head(10).tolist()
        raise ValueError(
            "Could not map some Files to speaker_id via sets.csv. "
            f"Example missing: {missing}"
        )

    # Certainty bins (for diagnostic inspection)
    bins = np.arange(0, 1.0001, 0.1)
    labels = [f"{int(b*100)}-{int((b+0.1)*100)}%" for b in bins[:-1]]
    bayes_df["certainty_bin"] = pd.cut(
        bayes_df["certainty"], bins=bins, include_lowest=True, right=False, labels=labels
    )
    bayes_df["p_median"] = beta.ppf(0.5, bayes_df["alpha_post"], bayes_df["beta_post"])
    bayes_df["p_mean"] = bayes_df["alpha_post"] / (bayes_df["alpha_post"] + bayes_df["beta_post"])

    export_cols = [
        "File",
        "Level",
        "speaker_id",
        "A",
        "B",
        "n",
        "p_hat",
        "pA_gt_0_5",
        "certainty",
        "ci95_low",
        "ci95_high",
        "label95",
    ]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    bayes_df[export_cols].to_csv(args.out_csv, index=False)

    # Secondary export: only files with clear A or B labels (exclude unclear)
    ab_df = bayes_df[bayes_df["label95"].isin(["A", "B"])].copy()
    ab_export_cols = ["File", "speaker_id", "label95"]
    args.out_csv_ab.parent.mkdir(parents=True, exist_ok=True)
    ab_df[ab_export_cols].to_csv(args.out_csv_ab, index=False)

    # Extract A/B-labeled files for classify_laughter.py
    if args.extract_audio:
        if not args.audio_src_dir.exists():
            raise FileNotFoundError(f"Audio source dir not found: {args.audio_src_dir}")

        dest_root = args.extract_dir
        dest_a = dest_root / "A"
        dest_b = dest_root / "B"

        if args.clean_extract and dest_root.exists():
            # Remove previously extracted MP3s (keep other artifacts)
            for p in dest_root.rglob("*.mp3"):
                p.unlink()

        dest_a.mkdir(parents=True, exist_ok=True)
        dest_b.mkdir(parents=True, exist_ok=True)

        missing_audio: list[str] = []
        copied = 0
        for _, r in ab_df.iterrows():
            fname = str(r["File"])
            label = str(r["label95"]).strip().upper()
            # Derive the source set directory from the filename (L{N}_xx -> SetN)
            try:
                set_num = int(fname[1])
            except Exception:
                missing_audio.append(fname)
                continue
            src = args.audio_src_dir / f"Set{set_num}" / fname
            if not src.exists():
                missing_audio.append(str(src))
                continue
            dst_dir = dest_a if label == "A" else dest_b
            dst = dst_dir / src.name
            shutil.copy2(src, dst)
            copied += 1

        # Write a label manifest alongside the extracted audio
        manifest_path = dest_root / "labels_ab.csv"
        ab_df[ab_export_cols].to_csv(manifest_path, index=False)

        if missing_audio:
            raise FileNotFoundError(
                f"Some audio files could not be found/copied (showing up to 10): {missing_audio[:10]}"
            )

    # Summary
    counts = bayes_df["label95"].value_counts().to_dict()
    print(f"✓ Wrote: {args.out_csv} (rows: {len(bayes_df)})")
    print(f"✓ Wrote: {args.out_csv_ab} (rows: {len(ab_df)})")
    if args.extract_audio:
        print(f"✓ Extracted: {copied} MP3s -> {args.extract_dir}/(A|B)/ and wrote labels -> {manifest_path}")
    print(f"Label counts (thr={args.thr}): {counts}")


if __name__ == "__main__":
    main()
