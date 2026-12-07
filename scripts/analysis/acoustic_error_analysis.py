#!/usr/bin/env python3
"""
Acoustic error analysis for MLLM laughter-authenticity classification.

Extracts acoustic features with parselmouth, merges with model predictions,
and tests whether classification errors correlate with specific acoustic profiles.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

# ── User-configurable paths / parameters ────────────────────────────────────
AUDIO_DIR = Path("outputs/audio_converted")
BAYES_PATH = Path("outputs/analysis/file_classification_bayes.csv")
WIDE_PATH = Path("outputs/analysis/llm_vs_groundtruth_wide.csv")
META_PATH = Path("data/raw/meta/all_meta.csv")
OUT_DIR = Path("outputs/analysis")
FEATURES_CACHE = OUT_DIR / "acoustic_features.csv"

MODELS = [
    "gemini-2.5-pro",
    "gpt-audio",
    "gpt-audio-mini",
    "gemini-3-pro-preview",
    "gpt-4o-audio-preview",
    "gemini-3-flash-preview",
]
OPENAI_FAMILY = {"gpt-audio", "gpt-4o-audio-preview", "gpt-audio-mini"}
GEMINI_FAMILY = {"gemini-2.5-pro", "gemini-3-pro-preview", "gemini-3-flash-preview"}

MIN_N_FOR_REGRESSION = 20
BASELINE_RANDOM_SEED = 42
BASELINE_CV_SPLITS = 5

LOGREG_FEATURES = [
    "f0_mean",
    "voicing_ratio",
    "hnr_mean",
    "duration_s",
    "spectral_centroid_hz",
]

FEATURE_ORDER = [
    "f0_mean",
    "f0_sd",
    "f0_cv",
    "voicing_ratio",
    "hnr_mean",
    "jitter_local",
    "shimmer_local",
    "spectral_centroid_hz",
    "duration_s",
    "intensity_mean",
]

AUTH_TOKENS = {"authentic", "a", "real", "genuine", "true"}
NOT_AUTH_TOKENS = {
    "not_authentic", "not authentic", "not-authentic", "b",
    "fake", "posed", "inauthentic", "non_authentic",
    "non-authentic", "non authentic",
}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _canonicalize(value: object) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower().replace("-", "_")
    s = " ".join(s.split())
    if s in AUTH_TOKENS:
        return "authentic"
    if s in NOT_AUTH_TOKENS:
        return "not_authentic"
    return None


def _label95_to_cat(label: str) -> Optional[str]:
    if label == "A":
        return "authentic"
    if label == "B":
        return "not_authentic"
    return None


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return np.nan
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    pooled_sd = np.sqrt(pooled_var)
    if pooled_sd == 0:
        return 0.0
    return (a.mean() - b.mean()) / pooled_sd


def _rank_biserial(u: float, n1: int, n2: int) -> float:
    return 1 - (2 * u) / (n1 * n2)


# ── Feature extraction (parselmouth) ────────────────────────────────────────

def extract_features_one(wav_path: Path) -> dict:
    """Extract all 10 acoustic features from a single WAV file via parselmouth."""
    import parselmouth
    from parselmouth import praat

    snd = parselmouth.Sound(str(wav_path))
    feats: dict = {}

    feats["duration_s"] = snd.duration

    intensity = snd.to_intensity()
    feats["intensity_mean"] = np.mean(intensity.values[intensity.values > 0]) if np.any(intensity.values > 0) else np.nan

    pitch = snd.to_pitch()
    f0_all = pitch.selected_array["frequency"]
    f0_voiced = f0_all[f0_all > 0]
    total_frames = len(f0_all)

    if len(f0_voiced) > 0:
        feats["f0_mean"] = float(np.mean(f0_voiced))
        feats["f0_sd"] = float(np.std(f0_voiced, ddof=1)) if len(f0_voiced) > 1 else 0.0
        feats["f0_cv"] = feats["f0_sd"] / feats["f0_mean"] if feats["f0_mean"] > 0 else 0.0
    else:
        feats["f0_mean"] = np.nan
        feats["f0_sd"] = np.nan
        feats["f0_cv"] = np.nan

    feats["voicing_ratio"] = len(f0_voiced) / total_frames if total_frames > 0 else 0.0

    harmonicity = snd.to_harmonicity()
    hnr_vals = harmonicity.values[harmonicity.values != -200]
    feats["hnr_mean"] = float(np.mean(hnr_vals)) if len(hnr_vals) > 0 else np.nan

    pp = praat.call(snd, "To PointProcess (periodic, cc)", 75, 600)
    try:
        feats["jitter_local"] = praat.call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    except Exception:
        feats["jitter_local"] = np.nan
    try:
        feats["shimmer_local"] = praat.call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except Exception:
        feats["shimmer_local"] = np.nan

    spec = snd.to_spectrum()
    feats["spectral_centroid_hz"] = spec.get_centre_of_gravity()

    return feats


def extract_all_features(audio_dir: Path, file_ids: list[str], force: bool = False) -> pd.DataFrame:
    """Extract features for all files, with caching."""
    if FEATURES_CACHE.exists() and not force:
        cached = pd.read_csv(FEATURES_CACHE)
        if set(file_ids).issubset(set(cached["file_id"])):
            print(f"  Loaded cached features from {FEATURES_CACHE} ({len(cached)} rows)")
            return cached

    print(f"  Extracting acoustic features for {len(file_ids)} files ...")
    rows = []
    failed = []
    for fid in file_ids:
        wav_path = audio_dir / f"{fid}.wav"
        if not wav_path.exists():
            failed.append((fid, "file not found"))
            rows.append({"file_id": fid})
            continue
        try:
            feats = extract_features_one(wav_path)
            feats["file_id"] = fid
            rows.append(feats)
        except Exception as exc:
            failed.append((fid, str(exc)))
            rows.append({"file_id": fid})

    if failed:
        print(f"  WARNING: feature extraction failed for {len(failed)} files:")
        for fid, reason in failed[:10]:
            print(f"    {fid}: {reason}")

    df = pd.DataFrame(rows)
    col_order = ["file_id"] + [c for c in FEATURE_ORDER if c in df.columns]
    df = df[col_order]
    FEATURES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEATURES_CACHE, index=False)
    print(f"  Saved features to {FEATURES_CACHE}")
    return df


# ── Data loading / merging ──────────────────────────────────────────────────

def load_merged(audio_dir: Path, force_features: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (features_df, merged_df) where merged has human labels + per-model predictions + speaker sex."""
    bayes = pd.read_csv(BAYES_PATH)
    bayes = bayes[bayes["label95"].isin(["A", "B"])].copy()
    bayes["human_label"] = bayes["label95"].map(_label95_to_cat)
    bayes["file_id"] = bayes["File"].str.replace(r"\.mp3$", "", regex=True)

    wide = pd.read_csv(WIDE_PATH)
    wide["file_id"] = wide["filename"].str.replace(r"\.mp3$", "", regex=True)

    file_ids = sorted(bayes["file_id"].unique())
    feat_df = extract_all_features(audio_dir, file_ids, force=force_features)

    bayes_cols = ["file_id", "human_label", "certainty"]
    if "speaker_id" in bayes.columns:
        bayes_cols.append("speaker_id")
    merged = bayes[bayes_cols].merge(feat_df, on="file_id", how="left")

    model_cols = [m for m in MODELS if m in wide.columns]
    merged = merged.merge(wide[["file_id"] + model_cols], on="file_id", how="left")

    for m in model_cols:
        merged[m] = merged[m].apply(_canonicalize)

    if META_PATH.exists() and "speaker_id" in merged.columns:
        meta = pd.read_csv(
            META_PATH, header=None,
            names=["speaker_id", "sex", "age", "country", "language", "health_issue"],
        )
        for col in meta.select_dtypes(include=["object", "string"]).columns:
            meta[col] = meta[col].str.strip()
        merged = merged.merge(meta[["speaker_id", "sex"]], on="speaker_id", how="left")
    else:
        merged["sex"] = np.nan

    return feat_df, merged


# ── Descriptive: f0 distribution by speaker sex ─────────────────────────────

F0_FEATURES_FOR_SEX_DESC = ["f0_mean", "f0_sd"]


def describe_f0_by_sex(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-sex descriptive stats for f0 features + MWU (male vs female)."""
    rows = []
    if "sex" not in merged.columns:
        return pd.DataFrame(rows)

    for feat in F0_FEATURES_FOR_SEX_DESC:
        if feat not in merged.columns:
            continue
        sub = merged[["sex", feat]].dropna()
        male_vals = sub.loc[sub["sex"] == "male", feat].values
        female_vals = sub.loc[sub["sex"] == "female", feat].values
        other_vals = sub.loc[sub["sex"] == "other", feat].values

        def _desc(v: np.ndarray, label: str) -> dict:
            return {
                "feature": feat, "sex": label, "n": int(len(v)),
                "mean": float(np.mean(v)) if len(v) else np.nan,
                "sd": float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                "median": float(np.median(v)) if len(v) else np.nan,
                "min": float(np.min(v)) if len(v) else np.nan,
                "max": float(np.max(v)) if len(v) else np.nan,
                "mwu_U": np.nan, "p_value": np.nan,
                "cohens_d_male_vs_female": np.nan,
                "rank_biserial_male_vs_female": np.nan,
            }

        row_m = _desc(male_vals, "male")
        row_f = _desc(female_vals, "female")
        row_o = _desc(other_vals, "other") if len(other_vals) else None

        if len(male_vals) >= 2 and len(female_vals) >= 2:
            u_stat, p_val = stats.mannwhitneyu(
                male_vals, female_vals, alternative="two-sided"
            )
            d = _cohens_d(male_vals, female_vals)
            rb = _rank_biserial(u_stat, len(male_vals), len(female_vals))
            for r in (row_m, row_f):
                r["mwu_U"] = float(u_stat)
                r["p_value"] = float(p_val)
                r["cohens_d_male_vs_female"] = float(d) if not np.isnan(d) else np.nan
                r["rank_biserial_male_vs_female"] = float(rb)

        rows.append(row_m)
        rows.append(row_f)
        if row_o is not None:
            rows.append(row_o)

    return pd.DataFrame(rows)


def render_f0_by_sex_svg(merged: pd.DataFrame, path: Path) -> None:
    """Side-by-side boxplots of f0_mean and f0_sd by speaker sex (male/female)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    if "sex" not in merged.columns:
        return
    plot_df = merged[merged["sex"].isin(["male", "female"])].copy()
    if plot_df.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=False)
    for ax, feat, title in zip(
        axes,
        F0_FEATURES_FOR_SEX_DESC,
        ["Mean F0 (Hz)", "F0 SD (Hz)"],
    ):
        if feat not in plot_df.columns:
            ax.set_visible(False)
            continue
        sns.boxplot(
            data=plot_df, x="sex", y=feat, ax=ax,
            order=["male", "female"],
            palette=["#5B8DBE", "#E07B54"],
            showfliers=True, width=0.5,
        )
        sns.stripplot(
            data=plot_df, x="sex", y=feat, ax=ax,
            order=["male", "female"],
            color="black", alpha=0.35, size=3, jitter=0.15,
        )
        ax.set_xlabel("")
        ax.set_ylabel(title)
        ax.set_title(title)

    fig.suptitle("F0 distribution by speaker sex")
    plt.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


# ── Per-model MWU analysis ──────────────────────────────────────────────────

def per_model_mwu(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        if model not in merged.columns:
            continue
        sub = merged.dropna(subset=[model]).copy()
        sub["is_correct"] = (sub[model] == sub["human_label"]).astype(int)
        n_valid = len(sub)
        n_err = (sub["is_correct"] == 0).sum()

        for feat in FEATURE_ORDER:
            if feat not in sub.columns:
                continue
            vals = sub[[feat, "is_correct"]].dropna()
            correct_vals = vals.loc[vals["is_correct"] == 1, feat].values
            incorrect_vals = vals.loc[vals["is_correct"] == 0, feat].values

            n_c, n_i = len(correct_vals), len(incorrect_vals)
            if n_c < 2 or n_i < 2:
                rows.append({
                    "model": model, "feature": feat,
                    "n_correct": n_c, "n_incorrect": n_i,
                    "mean_correct": np.nan, "sd_correct": np.nan,
                    "mean_incorrect": np.nan, "sd_incorrect": np.nan,
                    "cohens_d": np.nan, "rank_biserial": np.nan,
                    "mwu_U": np.nan, "p_value": np.nan,
                    "significant": False, "insufficient_n": True,
                })
                continue

            d = _cohens_d(correct_vals, incorrect_vals)
            u_stat, p_val = stats.mannwhitneyu(correct_vals, incorrect_vals, alternative="two-sided")
            rb = _rank_biserial(u_stat, n_c, n_i)

            rows.append({
                "model": model, "feature": feat,
                "n_correct": n_c, "n_incorrect": n_i,
                "mean_correct": np.mean(correct_vals),
                "sd_correct": np.std(correct_vals, ddof=1),
                "mean_incorrect": np.mean(incorrect_vals),
                "sd_incorrect": np.std(incorrect_vals, ddof=1),
                "cohens_d": d, "rank_biserial": rb,
                "mwu_U": u_stat, "p_value": p_val,
                "significant": p_val < 0.05,
                "insufficient_n": False,
            })

    return pd.DataFrame(rows)


# ── Stratified MWU (within-sex) ─────────────────────────────────────────────

def per_model_mwu_stratified(merged: pd.DataFrame) -> pd.DataFrame:
    """Repeat per-model MWU separately within male and female subsets."""
    if "sex" not in merged.columns:
        return pd.DataFrame()

    out_frames: list[pd.DataFrame] = []
    for stratum in ("male", "female"):
        sub = merged[merged["sex"] == stratum].copy()
        if sub.empty:
            continue
        strat_df = per_model_mwu(sub)
        if strat_df.empty:
            continue
        strat_df.insert(0, "stratum", stratum)
        out_frames.append(strat_df)

    if not out_frames:
        return pd.DataFrame()
    return pd.concat(out_frames, ignore_index=True)


def stratification_summary(
    mwu_df: pd.DataFrame,
    mwu_strat_df: pd.DataFrame,
) -> pd.DataFrame:
    """Classify each (model, feature) pair as survived / confounded / stratum_only / never_sig."""
    if mwu_df.empty:
        return pd.DataFrame()

    def _sig_lookup(df: pd.DataFrame) -> dict:
        out: dict = {}
        for _, r in df.iterrows():
            key = (r["model"], r["feature"])
            out[key] = {
                "significant": bool(r["significant"]) if pd.notna(r.get("significant")) else False,
                "insufficient_n": bool(r.get("insufficient_n", False)),
                "cohens_d": r.get("cohens_d", np.nan),
                "p_value": r.get("p_value", np.nan),
                "n_correct": r.get("n_correct", np.nan),
                "n_incorrect": r.get("n_incorrect", np.nan),
            }
        return out

    overall = _sig_lookup(mwu_df)
    strat_lookups: dict = {}
    if not mwu_strat_df.empty and "stratum" in mwu_strat_df.columns:
        for stratum, g in mwu_strat_df.groupby("stratum"):
            strat_lookups[stratum] = _sig_lookup(g)

    rows = []
    all_keys = set(overall.keys())
    for lookup in strat_lookups.values():
        all_keys.update(lookup.keys())

    for (model, feat) in sorted(all_keys):
        ov = overall.get((model, feat), {})
        ma = strat_lookups.get("male", {}).get((model, feat), {})
        fe = strat_lookups.get("female", {}).get((model, feat), {})

        sig_overall = bool(ov.get("significant", False))
        sig_male = bool(ma.get("significant", False))
        sig_female = bool(fe.get("significant", False))

        if sig_male and sig_female:
            classification = "survived_both"
        elif sig_male or sig_female:
            classification = "survived_one" if sig_overall else "stratum_only"
        else:
            classification = "confounded" if sig_overall else "never_sig"

        rows.append({
            "model": model, "feature": feat,
            "sig_overall": sig_overall,
            "sig_male": sig_male,
            "sig_female": sig_female,
            "p_overall": ov.get("p_value", np.nan),
            "p_male": ma.get("p_value", np.nan),
            "p_female": fe.get("p_value", np.nan),
            "d_overall": ov.get("cohens_d", np.nan),
            "d_male": ma.get("cohens_d", np.nan),
            "d_female": fe.get("cohens_d", np.nan),
            "insufficient_male": bool(ma.get("insufficient_n", True)) if ma else True,
            "insufficient_female": bool(fe.get("insufficient_n", True)) if fe else True,
            "classification": classification,
        })

    return pd.DataFrame(rows)


# ── Logistic regression ─────────────────────────────────────────────────────

def per_model_logreg(merged: pd.DataFrame) -> pd.DataFrame:
    try:
        import statsmodels.api as sm
    except Exception as exc:
        warnings.warn(
            f"Skipping per-model statsmodels logistic regression: {exc}",
            RuntimeWarning,
        )
        return pd.DataFrame(columns=[
            "model", "predictor", "n", "mcfadden_r2", "converged",
            "coef", "or", "ci_low", "ci_high", "p_value",
            "skipped_insufficient_n",
        ])

    rows = []
    for model in MODELS:
        if model not in merged.columns:
            continue
        sub = merged.dropna(subset=[model]).copy()
        sub["is_correct"] = (sub[model] == sub["human_label"]).astype(int)

        available = [f for f in LOGREG_FEATURES if f in sub.columns]
        sub_clean = sub[["is_correct"] + available].dropna()
        n = len(sub_clean)

        if n < MIN_N_FOR_REGRESSION:
            rows.append({
                "model": model, "predictor": "MODEL_LEVEL",
                "n": n, "mcfadden_r2": np.nan, "converged": False,
                "coef": np.nan, "or": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                "skipped_insufficient_n": True,
            })
            continue

        y = sub_clean["is_correct"].values
        if y.sum() == 0 or y.sum() == n:
            rows.append({
                "model": model, "predictor": "MODEL_LEVEL",
                "n": n, "mcfadden_r2": np.nan, "converged": False,
                "coef": np.nan, "or": np.nan,
                "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                "skipped_insufficient_n": False,
            })
            continue

        X = sub_clean[available].apply(stats.zscore).values
        X = sm.add_constant(X)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                logit = sm.Logit(y, X).fit(disp=0, maxiter=100)
                converged = logit.mle_retvals.get("converged", True) if hasattr(logit, "mle_retvals") else True
            except Exception:
                rows.append({
                    "model": model, "predictor": "MODEL_LEVEL",
                    "n": n, "mcfadden_r2": np.nan, "converged": False,
                    "coef": np.nan, "or": np.nan,
                    "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan,
                    "skipped_insufficient_n": False,
                })
                continue

        mcf = 1 - logit.llf / logit.llnull if logit.llnull != 0 else np.nan
        conf = logit.conf_int()
        pvals = logit.pvalues

        predictor_names = ["const"] + available
        for i, pred in enumerate(predictor_names):
            rows.append({
                "model": model, "predictor": pred,
                "n": n, "mcfadden_r2": mcf if i == 0 else np.nan,
                "converged": converged,
                "coef": logit.params[i],
                "or": np.exp(logit.params[i]),
                "ci_low": np.exp(conf[i, 0]),
                "ci_high": np.exp(conf[i, 1]),
                "p_value": pvals[i],
                "skipped_insufficient_n": False,
            })

    return pd.DataFrame(rows)


# ── Acoustic baseline classifier ─────────────────────────────────────────────

def acoustic_baseline_logreg(
    merged: pd.DataFrame,
    seed: int = BASELINE_RANDOM_SEED,
    n_splits: int = BASELINE_CV_SPLITS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate a reproducible logistic-regression baseline on acoustic features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    available = [feature for feature in FEATURE_ORDER if feature in merged.columns]
    baseline_df = merged[["human_label"] + available].dropna().copy()
    baseline_df["target_authentic"] = (baseline_df["human_label"] == "authentic").astype(int)

    X = baseline_df[available].values
    y = baseline_df["target_authentic"].values
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=5000, solver="liblinear", random_state=seed)),
    ])
    scoring = {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision_authentic": "precision",
        "recall_authentic": "recall",
        "f1_authentic": "f1",
    }

    cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)
    predictions = cross_val_predict(pipeline, X, y, cv=cv)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=[1, 0], zero_division=0
    )
    confusion = confusion_matrix(y, predictions, labels=[1, 0])

    fold_rows = [
        {
            "fold": fold_index + 1,
            "seed": seed,
            "accuracy": cv_results["test_accuracy"][fold_index],
            "balanced_accuracy": cv_results["test_balanced_accuracy"][fold_index],
            "precision_authentic": cv_results["test_precision_authentic"][fold_index],
            "recall_authentic": cv_results["test_recall_authentic"][fold_index],
            "f1_authentic": cv_results["test_f1_authentic"][fold_index],
        }
        for fold_index in range(n_splits)
    ]

    summary = {
        "model": "acoustic_logistic_regression",
        "seed": seed,
        "cv_splits": n_splits,
        "n": len(baseline_df),
        "n_authentic": int((y == 1).sum()),
        "n_non_authentic": int((y == 0).sum()),
        "n_features": len(available),
        "accuracy_mean": cv_results["test_accuracy"].mean(),
        "accuracy_sd": cv_results["test_accuracy"].std(ddof=1),
        "balanced_accuracy_mean": cv_results["test_balanced_accuracy"].mean(),
        "balanced_accuracy_sd": cv_results["test_balanced_accuracy"].std(ddof=1),
        "f1_authentic_mean": cv_results["test_f1_authentic"].mean(),
        "f1_authentic_sd": cv_results["test_f1_authentic"].std(ddof=1),
        "pooled_accuracy": accuracy_score(y, predictions),
        "pooled_balanced_accuracy": balanced_accuracy_score(y, predictions),
        "pooled_precision_authentic": precision[0],
        "pooled_recall_authentic": recall[0],
        "pooled_f1_authentic": f1[0],
        "pooled_precision_non_authentic": precision[1],
        "pooled_recall_non_authentic": recall[1],
        "pooled_f1_non_authentic": f1[1],
        "true_auth_pred_auth": int(confusion[0, 0]),
        "true_auth_pred_non_auth": int(confusion[0, 1]),
        "true_non_auth_pred_auth": int(confusion[1, 0]),
        "true_non_auth_pred_non_auth": int(confusion[1, 1]),
    }

    pipeline.fit(X, y)
    coefficients = pipeline.named_steps["classifier"].coef_[0]
    coef_df = pd.DataFrame({
        "feature": available,
        "standardized_coef": coefficients,
        "abs_standardized_coef": np.abs(coefficients),
        "positive_class": "authentic",
        "seed": seed,
    }).sort_values("abs_standardized_coef", ascending=False)

    return pd.DataFrame([summary]), pd.DataFrame(fold_rows), coef_df


# ── Cross-model heatmap ─────────────────────────────────────────────────────

def build_heatmap(mwu_df: pd.DataFrame) -> pd.DataFrame:
    """Signed -log10(p) * sign(d) matrix: rows=features, cols=models."""
    valid = mwu_df[~mwu_df["insufficient_n"]].copy()
    valid["signed_logp"] = valid.apply(
        lambda r: -np.log10(max(r["p_value"], 1e-20)) * np.sign(r["cohens_d"])
        if pd.notna(r["p_value"]) and pd.notna(r["cohens_d"]) else np.nan,
        axis=1,
    )
    pivot = valid.pivot_table(index="feature", columns="model", values="signed_logp")
    pivot = pivot.reindex(index=[f for f in FEATURE_ORDER if f in pivot.index])
    pivot = pivot[[m for m in MODELS if m in pivot.columns]]
    return pivot


def render_heatmap_svg(pivot: pd.DataFrame, path: Path, title: str = "Acoustic error signatures across models") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(10, 6))
    vmax = max(abs(pivot.min().min()), abs(pivot.max().max()), 2)
    sns.heatmap(
        pivot, annot=True, fmt=".1f", center=0,
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        linewidths=0.5, ax=ax,
        cbar_kws={"label": "signed −log₁₀(p)"},
    )
    ax.set_xlabel("")
    ax.set_ylabel("Acoustic feature")
    ax.set_title(title)
    plt.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def build_heatmap_stratified(mwu_strat_df: pd.DataFrame, stratum: str) -> pd.DataFrame:
    """Same signed -log10(p) pivot as build_heatmap, but restricted to one sex stratum."""
    if mwu_strat_df.empty or "stratum" not in mwu_strat_df.columns:
        return pd.DataFrame()
    sub = mwu_strat_df[mwu_strat_df["stratum"] == stratum].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.drop(columns=["stratum"])
    return build_heatmap(sub)


# ── Shared-vs-family analysis ───────────────────────────────────────────────

def shared_and_family(mwu_df: pd.DataFrame, merged: pd.DataFrame) -> dict:
    """Return a dict of summary statistics for narrative generation."""
    valid = mwu_df[~mwu_df["insufficient_n"]].copy()
    sig = valid[valid["significant"]]

    shared_feats = (
        sig.groupby("feature")["model"].nunique()
        .loc[lambda x: x >= 3]
        .index.tolist()
    )

    openai_sig = sig[sig["model"].isin(OPENAI_FAMILY)].groupby("feature").size()
    gemini_sig = sig[sig["model"].isin(GEMINI_FAMILY)].groupby("feature").size()

    hypothesis_results = {}
    for model in sorted(OPENAI_FAMILY):
        if model not in merged.columns:
            continue
        sub = merged.dropna(subset=[model]).copy()
        sub["is_correct"] = (sub[model] == sub["human_label"]).astype(int)
        na_only = sub[sub["human_label"] == "not_authentic"]
        if len(na_only) < 5:
            continue

        for feat in ["voicing_ratio", "hnr_mean"]:
            if feat not in na_only.columns:
                continue
            vals = na_only[[feat, "is_correct"]].dropna()
            c = vals.loc[vals["is_correct"] == 1, feat].values
            i = vals.loc[vals["is_correct"] == 0, feat].values
            if len(c) < 2 or len(i) < 2:
                continue
            u, p = stats.mannwhitneyu(i, c, alternative="less")
            hypothesis_results[f"{model}__{feat}"] = {
                "model": model, "feature": feat,
                "mean_correct": float(np.mean(c)), "mean_incorrect": float(np.mean(i)),
                "U": float(u), "p_one_sided": float(p),
            }

    return {
        "shared_features": shared_feats,
        "openai_sig_counts": openai_sig.to_dict(),
        "gemini_sig_counts": gemini_sig.to_dict(),
        "hypothesis_results": hypothesis_results,
    }


# ── Narrative generation ────────────────────────────────────────────────────

def generate_narrative(mwu_df: pd.DataFrame, logreg_df: pd.DataFrame,
                       family_info: dict,
                       baseline_summary_df: Optional[pd.DataFrame] = None,
                       f0_by_sex_df: Optional[pd.DataFrame] = None,
                       strat_summary_df: Optional[pd.DataFrame] = None,
                       n_other_sex: int = 0) -> str:
    lines: list[str] = ["## Acoustic Correlates of Classification Errors\n"]

    valid = mwu_df[~mwu_df["insufficient_n"]].copy()
    n_models = valid["model"].nunique()
    n_tests = len(valid)
    n_sig = valid["significant"].sum()
    lines.append(
        f"Across {n_models} models and {len(FEATURE_ORDER)} acoustic features "
        f"({n_tests} model–feature tests), {n_sig} comparisons reached "
        f"nominal significance (p < .05, uncorrected). "
    )

    per_model_sig = valid[valid["significant"]].groupby("model")["feature"].apply(list)
    if not per_model_sig.empty:
        summaries = []
        for model, feats in per_model_sig.items():
            summaries.append(f"{model} ({', '.join(feats)})")
        lines.append(
            "Significant feature–error associations by model: " +
            "; ".join(summaries) + ". "
        )

    top_effects = valid.dropna(subset=["cohens_d"]).copy()
    top_effects["abs_d"] = top_effects["cohens_d"].abs()
    top3 = top_effects.nlargest(3, "abs_d")
    if not top3.empty:
        descs = []
        for _, r in top3.iterrows():
            direction = "higher" if r["cohens_d"] > 0 else "lower"
            descs.append(
                f"{r['feature']} was {direction} for correct predictions by "
                f"{r['model']} (d = {r['cohens_d']:.2f}, p = {r['p_value']:.3f})"
            )
        lines.append("The largest effect sizes were: " + "; ".join(descs) + ".\n")

    lines.append("")

    shared = family_info["shared_features"]
    if shared:
        lines.append(
            f"Features associated with errors across three or more models "
            f"(shared acoustic difficulty): {', '.join(shared)}. "
        )
    else:
        lines.append(
            "No single acoustic feature reached significance for three or more models, "
            "suggesting model-specific rather than universal acoustic difficulty profiles. "
        )

    oa_sig = family_info["openai_sig_counts"]
    gm_sig = family_info["gemini_sig_counts"]
    lines.append(
        f"Within the OpenAI family, significant associations were found for "
        f"{len(oa_sig)} feature(s); within the Gemini family, for "
        f"{len(gm_sig)} feature(s).\n"
    )

    lines.append("")

    hyp = family_info["hypothesis_results"]
    if hyp:
        lines.append(
            "Directional hypothesis (OpenAI models misclassify unvoiced, low-HNR "
            "non-authentic laughter as authentic): "
        )
        for key, r in sorted(hyp.items()):
            sig_str = "p = {:.3f}".format(r["p_one_sided"])
            lines.append(
                f"  {r['model']} — {r['feature']}: "
                f"incorrect M = {r['mean_incorrect']:.3f}, "
                f"correct M = {r['mean_correct']:.3f} "
                f"(one-sided MWU {sig_str}). "
            )
    else:
        lines.append(
            "The directional hypothesis could not be tested (insufficient data "
            "for OpenAI models on non-authentic files)."
        )

    lr_required = {"predictor", "skipped_insufficient_n", "mcfadden_r2"}
    if not logreg_df.empty and lr_required.issubset(logreg_df.columns):
        lr_models = logreg_df[logreg_df["predictor"] == "MODEL_LEVEL"].copy()
        lr_valid = lr_models[~lr_models["skipped_insufficient_n"]].dropna(subset=["mcfadden_r2"])
    else:
        lr_valid = pd.DataFrame()
    if not lr_valid.empty:
        lines.append("\n")
        lines.append(
            "Logistic regression of classification correctness on five key acoustic "
            "features (z-scored F0 mean, voicing ratio, HNR, duration, spectral centroid) "
        )
        for _, r in lr_valid.iterrows():
            conv = "converged" if r["converged"] else "did not converge"
            lines.append(
                f"yielded McFadden pseudo-R² = {r['mcfadden_r2']:.3f} for {r['model']} ({conv}). "
            )
        sig_preds = logreg_df[
            (logreg_df["predictor"] != "const") &
            (logreg_df["predictor"] != "MODEL_LEVEL") &
            (logreg_df["p_value"] < 0.05) &
            (~logreg_df["skipped_insufficient_n"])
        ]
        if not sig_preds.empty:
            for _, r in sig_preds.iterrows():
                lines.append(
                    f"  {r['model']}: {r['predictor']} (OR = {r['or']:.2f}, "
                    f"95% CI [{r['ci_low']:.2f}, {r['ci_high']:.2f}], "
                    f"p = {r['p_value']:.3f}). "
                )
        else:
            lines.append(
                "No individual predictor reached significance in any model's regression. "
            )

    if baseline_summary_df is not None and not baseline_summary_df.empty:
        baseline = baseline_summary_df.iloc[0]
        lines.append("\n")
        lines.append("### Acoustic baseline classifier\n")
        lines.append(
            "A standardised logistic-regression baseline using all ten acoustic "
            f"features reached mean balanced accuracy = {baseline['balanced_accuracy_mean']:.3f} "
            f"(SD = {baseline['balanced_accuracy_sd']:.3f}) under "
            f"{int(baseline['cv_splits'])}-fold stratified cross-validation "
            f"(seed = {int(baseline['seed'])}). "
        )
        lines.append(
            f"Pooled out-of-fold balanced accuracy was {baseline['pooled_balanced_accuracy']:.3f} "
            f"on n = {int(baseline['n'])} files. "
        )

    if f0_by_sex_df is not None and not f0_by_sex_df.empty:
        lines.append("\n")
        lines.append("### f0 and speaker sex are tightly coupled in this dataset\n")
        for feat in F0_FEATURES_FOR_SEX_DESC:
            fsub = f0_by_sex_df[f0_by_sex_df["feature"] == feat]
            if fsub.empty:
                continue
            male = fsub[fsub["sex"] == "male"]
            female = fsub[fsub["sex"] == "female"]
            if male.empty or female.empty:
                continue
            m = male.iloc[0]
            f = female.iloc[0]
            p_val = m.get("p_value", np.nan)
            d = m.get("cohens_d_male_vs_female", np.nan)
            rb = m.get("rank_biserial_male_vs_female", np.nan)
            sig_str = (
                f"Mann–Whitney p = {p_val:.3g}"
                if pd.notna(p_val) else "Mann–Whitney p unavailable"
            )
            d_str = f"Cohen's d = {d:+.2f}" if pd.notna(d) else "d unavailable"
            rb_str = f"rank-biserial = {rb:+.2f}" if pd.notna(rb) else ""
            lines.append(
                f"{feat}: male M = {m['mean']:.1f} Hz (SD = {m['sd']:.1f}, n = {int(m['n'])}), "
                f"female M = {f['mean']:.1f} Hz (SD = {f['sd']:.1f}, n = {int(f['n'])}); "
                f"{sig_str}, {d_str}"
                + (f", {rb_str}" if rb_str else "")
                + ". "
            )
        if n_other_sex:
            lines.append(
                f"Note: {n_other_sex} 'other'-sex speaker(s) are shown descriptively "
                "but excluded from inferential sex comparisons. "
            )
        lines.append(
            "This strong sex–pitch coupling means any model effect driven by f0 "
            "will look like a sex effect at the aggregate level. The stratified "
            "analysis below disentangles the two. "
        )

    if strat_summary_df is not None and not strat_summary_df.empty:
        lines.append("\n")
        lines.append("### Which acoustic effects survive within-sex stratification?\n")

        survived_both = strat_summary_df[strat_summary_df["classification"] == "survived_both"]
        survived_one = strat_summary_df[strat_summary_df["classification"] == "survived_one"]
        confounded = strat_summary_df[strat_summary_df["classification"] == "confounded"]
        stratum_only = strat_summary_df[strat_summary_df["classification"] == "stratum_only"]

        def _fmt(pairs: pd.DataFrame) -> str:
            if pairs.empty:
                return "none"
            return ", ".join(
                f"{r['model']}×{r['feature']}" for _, r in pairs.iterrows()
            )

        lines.append(
            f"Survived in BOTH sex strata (robust acoustic effect): {_fmt(survived_both)}. "
        )
        lines.append(
            f"Survived in ONE stratum only (partial robustness): {_fmt(survived_one)}. "
        )
        lines.append(
            f"Significant overall but NOT in either stratum (likely confounded with sex): "
            f"{_fmt(confounded)}. "
        )
        lines.append(
            f"Not overall-significant but appeared in a single stratum (stratum-specific): "
            f"{_fmt(stratum_only)}. "
        )

        f0_any = strat_summary_df[
            (strat_summary_df["feature"].isin(["f0_mean", "f0_sd"])) &
            ((strat_summary_df["sig_male"]) | (strat_summary_df["sig_female"]))
        ]
        if not f0_any.empty:
            lines.append(
                "Crucially, f0_mean and/or f0_sd continue to differentiate correct "
                "from incorrect predictions inside at least one sex stratum, which is why "
                "the pitch finding is reported as the primary acoustic signal rather than "
                "as a secondary consequence of the sex bias. "
            )
        else:
            lines.append(
                "Neither f0_mean nor f0_sd remained significant inside either sex stratum, "
                "so the overall f0 effect should be read as a consequence of the sex "
                "composition of the dataset rather than as an independent pitch signal. "
            )

    return "\n".join(lines) + "\n"


# ── CLI / main ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--force", action="store_true", help="Re-extract features even if cache exists")
    p.add_argument(
        "--skip-stratified", action="store_true",
        help="Skip the sex-stratified f0 analysis (only run the core acoustic error pipeline)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    audio_dir = args.audio_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Acoustic Error Analysis ===")
    print(f"Audio dir: {audio_dir}")

    feat_df, merged = load_merged(audio_dir, force_features=args.force)
    print(f"  Merged dataset: {len(merged)} files, {merged['human_label'].value_counts().to_dict()}")

    print("\n1) Per-model MWU analysis ...")
    mwu_df = per_model_mwu(merged)
    mwu_path = out_dir / "acoustic_error_by_model.csv"
    mwu_df.to_csv(mwu_path, index=False)
    print(f"  Saved {mwu_path} ({len(mwu_df)} rows)")
    sig_count = mwu_df[mwu_df["significant"]].groupby("model").size()
    for model, cnt in sig_count.items():
        print(f"    {model}: {cnt} significant feature(s)")

    print("\n2) Logistic regression ...")
    logreg_df = per_model_logreg(merged)
    logreg_path = out_dir / "acoustic_error_logreg.csv"
    if logreg_df.empty:
        print(
            "  Skipped saving acoustic_error_logreg.csv because the "
            "statsmodels regression returned no rows"
        )
    else:
        logreg_df.to_csv(logreg_path, index=False)
        print(f"  Saved {logreg_path} ({len(logreg_df)} rows)")

    print("\n3) Acoustic baseline classifier ...")
    baseline_summary_df, baseline_folds_df, baseline_coef_df = acoustic_baseline_logreg(merged)
    baseline_summary_path = out_dir / "acoustic_baseline_logreg_summary.csv"
    baseline_folds_path = out_dir / "acoustic_baseline_logreg_folds.csv"
    baseline_coef_path = out_dir / "acoustic_baseline_logreg_coefficients.csv"
    baseline_summary_df.to_csv(baseline_summary_path, index=False)
    baseline_folds_df.to_csv(baseline_folds_path, index=False)
    baseline_coef_df.to_csv(baseline_coef_path, index=False)
    baseline = baseline_summary_df.iloc[0]
    print(
        "  Balanced accuracy: "
        f"{baseline['balanced_accuracy_mean']:.3f} ± {baseline['balanced_accuracy_sd']:.3f} "
        f"(seed={int(baseline['seed'])}, {int(baseline['cv_splits'])}-fold CV)"
    )
    print(f"  Saved {baseline_summary_path}")
    print(f"  Saved {baseline_folds_path}")
    print(f"  Saved {baseline_coef_path}")

    print("\n4) Cross-model heatmap ...")
    heatmap_pivot = build_heatmap(mwu_df)
    heatmap_csv = out_dir / "acoustic_error_heatmap.csv"
    heatmap_pivot.to_csv(heatmap_csv)
    heatmap_svg = out_dir / "acoustic_error_heatmap.svg"
    render_heatmap_svg(heatmap_pivot, heatmap_svg)
    print(f"  Saved {heatmap_csv}")
    print(f"  Saved {heatmap_svg}")

    print("\n5) Shared-vs-family analysis ...")
    family_info = shared_and_family(mwu_df, merged)
    shared = family_info["shared_features"]
    print(f"  Shared features (sig in ≥3 models): {shared if shared else 'none'}")

    f0_by_sex_df: Optional[pd.DataFrame] = None
    strat_summary_df: Optional[pd.DataFrame] = None
    n_other_sex = 0

    if not args.skip_stratified and "sex" in merged.columns:
        sex_values = merged["sex"].dropna()
        n_other_sex = int((sex_values == "other").sum())
        print(
            f"\n6) Sex-stratified f0 analysis ... "
            f"(sex distribution: {sex_values.value_counts().to_dict()})"
        )

        f0_by_sex_df = describe_f0_by_sex(merged)
        if not f0_by_sex_df.empty:
            f0_path = out_dir / "acoustic_f0_by_sex.csv"
            f0_by_sex_df.to_csv(f0_path, index=False)
            print(f"  Saved {f0_path}")

            f0_svg = out_dir / "acoustic_f0_by_sex.svg"
            render_f0_by_sex_svg(merged, f0_svg)
            print(f"  Saved {f0_svg}")

        mwu_strat_df = per_model_mwu_stratified(merged)
        if not mwu_strat_df.empty:
            strat_path = out_dir / "acoustic_error_by_model_stratified.csv"
            mwu_strat_df.to_csv(strat_path, index=False)
            print(f"  Saved {strat_path} ({len(mwu_strat_df)} rows)")

            strat_summary_df = stratification_summary(mwu_df, mwu_strat_df)
            if not strat_summary_df.empty:
                summary_path = out_dir / "acoustic_stratification_summary.csv"
                strat_summary_df.to_csv(summary_path, index=False)
                print(f"  Saved {summary_path}")
                cls_counts = strat_summary_df["classification"].value_counts().to_dict()
                print(f"  Classification counts: {cls_counts}")

            for stratum in ("male", "female"):
                pivot = build_heatmap_stratified(mwu_strat_df, stratum)
                if pivot.empty:
                    continue
                hm_csv = out_dir / f"acoustic_error_heatmap_{stratum}.csv"
                hm_svg = out_dir / f"acoustic_error_heatmap_{stratum}.svg"
                pivot.to_csv(hm_csv)
                render_heatmap_svg(
                    pivot, hm_svg,
                    title=f"Acoustic error signatures — {stratum} speakers",
                )
                print(f"  Saved {hm_csv}")
                print(f"  Saved {hm_svg}")
    elif args.skip_stratified:
        print("\n6) Sex-stratified f0 analysis ... skipped (--skip-stratified set)")
    else:
        print("\n6) Sex-stratified f0 analysis ... skipped (no sex column available)")

    print("\n7) Generating narrative ...")
    narrative = generate_narrative(
        mwu_df, logreg_df, family_info,
        baseline_summary_df=baseline_summary_df,
        f0_by_sex_df=f0_by_sex_df,
        strat_summary_df=strat_summary_df,
        n_other_sex=n_other_sex,
    )
    narrative_path = out_dir / "acoustic_error_narrative.md"
    narrative_path.write_text(narrative)
    print(f"  Saved {narrative_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
