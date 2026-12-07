#!/usr/bin/env python3
"""
Rerun reproducibility analysis for audio classification models.

Computes metric stability, ranking stability, disagreement/boundary analysis,
and bootstrap ranking robustness across multiple reruns.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)



# ── User-configurable paths/parameters ──────────────────────────────────────
RUNS_DIR = Path("outputs/reruns/classification")
REF_PATH = Path("outputs/analysis/file_classification_bayes.csv")
OUT_DIR = Path("outputs/reruns/analysis")
MODELS = ["gpt-audio", "gemini-2.5-pro"]
N_RUNS = 5

BOOTSTRAP_ENABLED = True
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 67


# ── Label normalization ──────────────────────────────────────────────────────
AUTH_TOKENS = {
    "authentic",
    "a",
    "real",
    "genuine",
    "true",
}
NOT_AUTH_TOKENS = {
    "not_authentic",
    "not authentic",
    "not-authentic",
    "b",
    "fake",
    "posed",
    "inauthentic",
    "non_authentic",
    "non-authentic",
    "non authentic",
}


def _canonicalize_label(value: object) -> Optional[str]:
    """Map raw labels to {'authentic','not_authentic'} else None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower()
    if not s:
        return None
    s = s.replace("-", "_")
    s = " ".join(s.split())
    if s in AUTH_TOKENS:
        return "authentic"
    if s in NOT_AUTH_TOKENS:
        return "not_authentic"
    return None


def _detect_id_col(df: pd.DataFrame) -> str:
    if "id" in df.columns:
        return "id"
    if "filename" in df.columns:
        return "filename"
    if "File" in df.columns:
        return "File"
    raise ValueError("Could not detect identifier column. Expected 'id' or 'filename'.")


def _detect_reference_label_col(df: pd.DataFrame) -> str:
    # Requested priority
    preferred = ["label", "reference_label", "majority_label"]
    for c in preferred:
        if c in df.columns:
            return c
    # Practical fallbacks used in this repository
    fallbacks = ["label95", "gt_cat", "gt_ab"]
    for c in fallbacks:
        if c in df.columns:
            return c
    raise ValueError(
        "Could not detect reference label column. "
        "Expected one of: label/reference_label/majority_label."
    )


def _detect_certainty_col(df: pd.DataFrame) -> Optional[str]:
    for c in ["certainty", "confidence", "cert", "pA_gt_0_5"]:
        if c in df.columns:
            return c
    return None


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else np.nan


def _normalize_identifier(value: object) -> str:
    """Normalize identifiers across formats like L1_05, L1_05.mp3, L1_05.wav."""
    s = str(value).strip()
    if not s:
        return s
    s = Path(s).name.strip().lower()
    for ext in [".mp3", ".wav"]:
        if s.endswith(ext):
            s = s[: -len(ext)]
    return s


@dataclass
class RefData:
    df: pd.DataFrame
    id_col: str
    label_col: str
    certainty_col: Optional[str]


def load_reference(ref_path: Path) -> RefData:
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference file not found: {ref_path}")
    ref_raw = pd.read_csv(ref_path)
    id_col = _detect_id_col(ref_raw)
    label_col = _detect_reference_label_col(ref_raw)
    certainty_col = _detect_certainty_col(ref_raw)

    ref = ref_raw[[id_col, label_col] + ([certainty_col] if certainty_col else [])].copy()
    ref["ref_label"] = ref[label_col].map(_canonicalize_label)

    # Keep only clear binary labels
    ref = ref[ref["ref_label"].notna()].copy()
    ref[id_col] = ref[id_col].astype(str)
    ref["join_key"] = ref[id_col].map(_normalize_identifier)
    ref = ref.drop_duplicates(subset=[id_col]).reset_index(drop=True)

    return RefData(df=ref, id_col=id_col, label_col=label_col, certainty_col=certainty_col)


def load_single_run(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Run file missing: {path}")
    df = pd.read_csv(path)
    id_col = _detect_id_col(df)
    if "category" not in df.columns:
        raise ValueError(f"Run file missing 'category' column: {path}")

    out = df[[id_col, "category"]].copy()
    out[id_col] = out[id_col].astype(str)
    out["pred_label"] = out["category"].map(_canonicalize_label)
    out["join_key"] = out[id_col].map(_normalize_identifier)
    out = out.drop_duplicates(subset=[id_col]).reset_index(drop=True)
    out = out.rename(columns={id_col: "sample_id_raw"})
    return out


def discover_common_runs(runs_dir: Path, models: List[str], expected_n_runs: int) -> List[int]:
    """Find run indices that exist for all requested models."""
    pattern = re.compile(r"^(?P<model>.+)_run(?P<run>\d+)\.csv$")
    runs_per_model: Dict[str, set[int]] = {m: set() for m in models}

    for p in runs_dir.glob("*.csv"):
        m = pattern.match(p.name)
        if not m:
            continue
        model = m.group("model")
        run_idx = int(m.group("run"))
        if model in runs_per_model:
            runs_per_model[model].add(run_idx)

    common: Optional[set[int]] = None
    for model in models:
        model_runs = runs_per_model[model]
        common = model_runs if common is None else common.intersection(model_runs)

    common_runs = sorted(common) if common else []
    if not common_runs:
        raise FileNotFoundError(
            f"No common rerun files found in {runs_dir} for models={models}. "
            f"Expected files like <model>_run1.csv .. <model>_run{expected_n_runs}.csv"
        )
    return common_runs


def align_run_with_reference(run_df: pd.DataFrame, ref: RefData) -> pd.DataFrame:
    ref_df = ref.df.rename(columns={ref.id_col: "sample_id_ref"}).copy()
    merged = ref_df.merge(run_df, on="join_key", how="inner")
    merged = merged.rename(columns={"join_key": "sample_id"})
    return merged


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """
    Metrics over rows where both reference and prediction are valid binary labels.
    Unknown/malformed predictions are excluded row-wise.
    """
    valid = df[df["pred_label"].notna() & df["ref_label"].notna()].copy()
    if len(valid) == 0:
        return {
            "n_eval": 0,
            "n_missing_pred": int(df["pred_label"].isna().sum()),
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "precision_authentic": np.nan,
            "recall_authentic": np.nan,
            "f1_authentic": np.nan,
            "precision_not_authentic": np.nan,
            "recall_not_authentic": np.nan,
            "f1_not_authentic": np.nan,
        }

    y_true = valid["ref_label"].to_numpy()
    y_pred = valid["pred_label"].to_numpy()

    labels = ["authentic", "not_authentic"]
    metrics = {
        "n_eval": len(valid),
        "n_missing_pred": int(df["pred_label"].isna().sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_authentic": precision_score(
            y_true, y_pred, labels=labels, pos_label="authentic", zero_division=0
        ),
        "recall_authentic": recall_score(
            y_true, y_pred, labels=labels, pos_label="authentic", zero_division=0
        ),
        "f1_authentic": f1_score(
            y_true, y_pred, labels=labels, pos_label="authentic", zero_division=0
        ),
        "precision_not_authentic": precision_score(
            y_true, y_pred, labels=labels, pos_label="not_authentic", zero_division=0
        ),
        "recall_not_authentic": recall_score(
            y_true, y_pred, labels=labels, pos_label="not_authentic", zero_division=0
        ),
        "f1_not_authentic": f1_score(
            y_true, y_pred, labels=labels, pos_label="not_authentic", zero_division=0
        ),
    }
    return metrics


def summarize_metrics(per_run_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision_authentic",
        "recall_authentic",
        "f1_authentic",
        "precision_not_authentic",
        "recall_not_authentic",
        "f1_not_authentic",
    ]
    rows = []
    for model, g in per_run_df.groupby("model"):
        for metric in metric_cols:
            vals = g[metric].astype(float)
            rows.append(
                {
                    "model": model,
                    "metric": metric,
                    "mean": vals.mean(),
                    "std": vals.std(ddof=1),
                    "min": vals.min(),
                    "max": vals.max(),
                    "range": vals.max() - vals.min(),
                }
            )
    return pd.DataFrame(rows).sort_values(["model", "metric"]).reset_index(drop=True)


def ranking_stability(per_run_df: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    rows = []
    for run_idx, g in per_run_df.groupby("run"):
        g = g.sort_values("balanced_accuracy", ascending=False).reset_index(drop=True)
        order = " > ".join(g["model"].tolist())
        ba = {r["model"]: r["balanced_accuracy"] for _, r in g.iterrows()}
        delta = ba.get("gemini-2.5-pro", np.nan) - ba.get("gpt-audio", np.nan)
        rows.append(
            {
                "run": int(run_idx),
                "ranking_by_balanced_accuracy": order,
                "gpt_balanced_accuracy": ba.get("gpt-audio", np.nan),
                "gemini_balanced_accuracy": ba.get("gemini-2.5-pro", np.nan),
                "delta_balanced_accuracy_gemini_minus_gpt": delta,
            }
        )
    out = pd.DataFrame(rows).sort_values("run").reset_index(drop=True)
    out["ranking_identical_all_runs"] = (
        out["ranking_by_balanced_accuracy"].nunique() == 1
    )
    return out


def disagreement_analysis(
    runs_by_model: Dict[str, Dict[int, pd.DataFrame]],
    ref: RefData,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Return per-file disagreement table and optional boundary summary."""
    all_rows = []
    boundary_rows = []
    ref_df = ref.df.copy()
    ref_df["sample_id"] = ref_df["join_key"]

    for model, runs in runs_by_model.items():
        merged = None
        for run_idx in sorted(runs):
            run = runs[run_idx][["sample_id", "pred_label"]].rename(
                columns={"pred_label": f"run{run_idx}"}
            )
            merged = run if merged is None else merged.merge(run, on="sample_id", how="inner")

        if merged is None or merged.empty:
            continue

        run_cols = [c for c in merged.columns if c.startswith("run")]
        n_runs_used = len(run_cols)
        merged["n_valid_preds"] = merged[run_cols].notna().sum(axis=1)
        merged["n_unique_preds"] = (
            merged[run_cols]
            .apply(lambda r: len({x for x in r.tolist() if pd.notna(x)}), axis=1)
            .astype(int)
        )
        # Instability magnitude (order-independent):
        # - max_count: highest vote count among 5 reruns
        # - deviations_from_majority_over_5: 5 - max_count
        # These quantify whether instability is mostly 1/5 flips or stronger.
        def _majority_stats(row: pd.Series) -> pd.Series:
            vals = [x for x in row.tolist() if pd.notna(x)]
            if not vals:
                return pd.Series(
                    {
                        "majority_label": np.nan,
                        "max_count": 0,
                        "majority_share_over_runs": 0.0,
                        "majority_share_valid": np.nan,
                        "deviations_from_majority": n_runs_used,
                    }
                )
            vc = pd.Series(vals).value_counts()
            max_count = int(vc.iloc[0])
            return pd.Series(
                {
                    "majority_label": vc.index[0],
                    "max_count": max_count,
                    "majority_share_over_runs": float(max_count / n_runs_used),
                    "majority_share_valid": float(max_count / len(vals)),
                    "deviations_from_majority": int(n_runs_used - max_count),
                }
            )

        merged = pd.concat([merged, merged[run_cols].apply(_majority_stats, axis=1)], axis=1)
        merged["unstable"] = merged["n_unique_preds"] > 1
        merged["model"] = model

        with_ref = merged.merge(
            ref_df[["sample_id", "ref_label"] + ([ref.certainty_col] if ref.certainty_col else [])],
            on="sample_id",
            how="left",
        )

        all_rows.append(with_ref)

        if ref.certainty_col and ref.certainty_col in with_ref.columns:
            stable_mask = ~with_ref["unstable"]
            unstable_mask = with_ref["unstable"]
            stable_c = with_ref.loc[stable_mask, ref.certainty_col].dropna().astype(float)
            unstable_c = with_ref.loc[unstable_mask, ref.certainty_col].dropna().astype(float)
            n_unstable = len(unstable_c)

            boundary_rows.append(
                {
                    "model": model,
                    "n_files": len(with_ref),
                    "n_unstable": int(unstable_mask.sum()),
                    "median_certainty_stable": stable_c.median() if len(stable_c) else np.nan,
                    "median_certainty_unstable": unstable_c.median() if len(unstable_c) else np.nan,
                    "prop_unstable_certainty_lt_0_96": _safe_div((unstable_c < 0.96).sum(), n_unstable),
                    "prop_unstable_certainty_lt_0_98": _safe_div((unstable_c < 0.98).sum(), n_unstable),
                    "prop_unstable_certainty_lt_0_99": _safe_div((unstable_c < 0.99).sum(), n_unstable),
                }
            )

    disag = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    boundary = (
        pd.DataFrame(boundary_rows).sort_values("model").reset_index(drop=True)
        if boundary_rows
        else None
    )
    return disag, boundary


def instability_appendix_summary(disag_df: pd.DataFrame) -> pd.DataFrame:
    """Compact appendix summary for instability magnitude per model."""
    if disag_df is None or disag_df.empty:
        return pd.DataFrame()

    unstable = disag_df[disag_df["unstable"]].copy()
    if unstable.empty:
        return pd.DataFrame()

    rows = []
    for model, g in unstable.groupby("model"):
        dist = g["deviations_from_majority"].value_counts().to_dict()
        rows.append(
            {
                "model": model,
                "n_unstable": int(len(g)),
                "mean_majority_share_over_runs": float(g["majority_share_over_runs"].mean()),
                "median_majority_share_over_runs": float(g["majority_share_over_runs"].median()),
                "mean_deviations_from_majority": float(g["deviations_from_majority"].mean()),
                "n_dev_1": int(dist.get(1, 0)),
                "n_dev_2": int(dist.get(2, 0)),
                "n_dev_3": int(dist.get(3, 0)),
                "n_dev_4": int(dist.get(4, 0)),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def bootstrap_ranking(
    runs_by_model: Dict[str, Dict[int, pd.DataFrame]],
    ref: RefData,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """
    Per run, bootstrap files and compare balanced accuracy between models.
    Uses only rows where both models and reference are non-missing in that run.
    """
    rng = np.random.default_rng(seed)
    rows = []
    ref_df = ref.df[["join_key", "ref_label"]].copy()
    ref_df = ref_df.rename(columns={"join_key": "sample_id"})

    per_model_run_sets = [set(model_runs.keys()) for model_runs in runs_by_model.values() if model_runs]
    if not per_model_run_sets:
        return pd.DataFrame()
    run_ids = sorted(set.intersection(*per_model_run_sets))
    for run_idx in run_ids:
        m1 = runs_by_model["gpt-audio"][run_idx][["sample_id", "pred_label"]].rename(
            columns={"pred_label": "pred_gpt"}
        )
        m2 = runs_by_model["gemini-2.5-pro"][run_idx][["sample_id", "pred_label"]].rename(
            columns={"pred_label": "pred_gemini"}
        )
        d = ref_df.merge(m1, on="sample_id", how="inner").merge(m2, on="sample_id", how="inner")
        d = d[d["pred_gpt"].notna() & d["pred_gemini"].notna() & d["ref_label"].notna()].copy()
        if d.empty:
            rows.append(
                {
                    "run": run_idx,
                    "n_eval": 0,
                    "p_gemini_gt_gpt": np.nan,
                    "p_gpt_gt_gemini": np.nan,
                    "p_equal": np.nan,
                    "delta_ba_boot_mean": np.nan,
                    "delta_ba_boot_std": np.nan,
                    "delta_ba_boot_min": np.nan,
                    "delta_ba_boot_max": np.nan,
                }
            )
            continue

        y = d["ref_label"].to_numpy()
        pg = d["pred_gpt"].to_numpy()
        pm = d["pred_gemini"].to_numpy()
        n = len(d)

        deltas = np.empty(n_boot, dtype=float)
        gem_gt = 0
        gpt_gt = 0
        eq = 0
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y[idx]
            pgb = pg[idx]
            pmb = pm[idx]
            ba_gpt = balanced_accuracy_score(yb, pgb)
            ba_gem = balanced_accuracy_score(yb, pmb)
            delta = ba_gem - ba_gpt
            deltas[b] = delta
            if np.isclose(delta, 0.0, atol=1e-12):
                eq += 1
            elif delta > 0:
                gem_gt += 1
            else:
                gpt_gt += 1

        rows.append(
            {
                "run": run_idx,
                "n_eval": n,
                "p_gemini_gt_gpt": gem_gt / n_boot,
                "p_gpt_gt_gemini": gpt_gt / n_boot,
                "p_equal": eq / n_boot,
                "delta_ba_boot_mean": float(deltas.mean()),
                "delta_ba_boot_std": float(deltas.std(ddof=1)),
                "delta_ba_boot_min": float(deltas.min()),
                "delta_ba_boot_max": float(deltas.max()),
            }
        )

    return pd.DataFrame(rows).sort_values("run").reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ref = load_reference(REF_PATH)

    common_runs = discover_common_runs(RUNS_DIR, MODELS, N_RUNS)
    n_runs_used = len(common_runs)
    if len(common_runs) < N_RUNS:
        print(
            f"[WARN] Expected {N_RUNS} runs, but found only {len(common_runs)} common runs "
            f"for models {MODELS}: {common_runs}"
        )

    runs_by_model: Dict[str, Dict[int, pd.DataFrame]] = {m: {} for m in MODELS}
    per_run_rows = []

    for model in MODELS:
        for run_idx in common_runs:
            run_path = RUNS_DIR / f"{model}_run{run_idx}.csv"
            run_df = load_single_run(run_path)
            aligned = align_run_with_reference(run_df, ref)
            runs_by_model[model][run_idx] = aligned[["sample_id", "ref_label", "pred_label"]].copy()
            m = compute_metrics(aligned)
            m.update({"model": model, "run": run_idx, "run_file": run_path.name})
            per_run_rows.append(m)

    per_run_df = pd.DataFrame(per_run_rows).sort_values(["run", "model"]).reset_index(drop=True)
    summary_df = summarize_metrics(per_run_df)
    ranking_df = ranking_stability(per_run_df, MODELS)

    disag_df, boundary_df = disagreement_analysis(runs_by_model, ref)
    instability_df = instability_appendix_summary(disag_df)

    boot_df = None
    if BOOTSTRAP_ENABLED:
        boot_df = bootstrap_ranking(
            runs_by_model=runs_by_model,
            ref=ref,
            n_boot=BOOTSTRAP_N,
            seed=BOOTSTRAP_SEED,
        )

    # Save outputs
    per_run_path = OUT_DIR / "rerun_metrics_per_run.csv"
    summary_path = OUT_DIR / "rerun_metrics_summary.csv"
    ranking_path = OUT_DIR / "rerun_ranking_stability.csv"
    disag_path = OUT_DIR / "rerun_disagreement_files.csv"
    boundary_path = OUT_DIR / "rerun_boundary_analysis.csv"
    instability_path = OUT_DIR / "rerun_instability_appendix.csv"
    bootstrap_path = OUT_DIR / "rerun_bootstrap_ranking.csv"

    per_run_df.to_csv(per_run_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    ranking_df.to_csv(ranking_path, index=False)
    disag_df.to_csv(disag_path, index=False)
    if boundary_df is not None:
        boundary_df.to_csv(boundary_path, index=False)
    if instability_df is not None and not instability_df.empty:
        instability_df.to_csv(instability_path, index=False)
    if boot_df is not None:
        boot_df.to_csv(bootstrap_path, index=False)

    # Concise terminal report
    ba_summary = summary_df[summary_df["metric"] == "balanced_accuracy"].copy()
    ba_range = {
        r["model"]: (r["min"], r["max"], r["range"], r["std"])
        for _, r in ba_summary.iterrows()
    }
    rank_identical = bool(ranking_df["ranking_identical_all_runs"].iloc[0]) if not ranking_df.empty else False
    delta_vals = ranking_df["delta_balanced_accuracy_gemini_minus_gpt"].astype(float)

    print("\n=== Rerun Reproducibility Analysis ===")
    print(f"Reference file: {REF_PATH}")
    print(f"Reference id col: {ref.id_col}, label col: {ref.label_col}")
    if ref.certainty_col:
        print(f"Reference certainty col: {ref.certainty_col}")
    else:
        print("Reference certainty col: not found (boundary certainty analysis skipped).")

    print("\nA) Metric variation (balanced_accuracy):")
    for model in MODELS:
        if model in ba_range:
            mn, mx, rg, sd = ba_range[model]
            print(f"  {model}: min={mn:.4f}, max={mx:.4f}, range={rg:.4f}, std={sd:.4f}")

    print("\nB) Ranking stability:")
    print(f"  Ranking identical across all runs: {rank_identical}")
    print(
        "  Delta BA (gemini - gpt): "
        f"mean={delta_vals.mean():.4f}, std={delta_vals.std(ddof=1):.4f}, "
        f"min={delta_vals.min():.4f}, max={delta_vals.max():.4f}"
    )

    print("\nC) Boundary / certainty concentration:")
    if boundary_df is None or boundary_df.empty:
        print("  Certainty column absent or no analyzable rows; boundary certainty analysis skipped.")
    else:
        for _, r in boundary_df.iterrows():
            print(
                f"  {r['model']}: unstable={int(r['n_unstable'])}/{int(r['n_files'])}, "
                f"median certainty stable={r['median_certainty_stable']:.4f}, "
                f"unstable={r['median_certainty_unstable']:.4f}, "
                f"<0.96={r['prop_unstable_certainty_lt_0_96']:.3f}, "
                f"<0.98={r['prop_unstable_certainty_lt_0_98']:.3f}, "
                f"<0.99={r['prop_unstable_certainty_lt_0_99']:.3f}"
            )

    print("\nD) Instability magnitude (appendix):")
    if instability_df is None or instability_df.empty:
        print("  No unstable files found.")
    else:
        for _, r in instability_df.iterrows():
            print(
                f"  {r['model']}: n_unstable={int(r['n_unstable'])}, "
                f"mean max_count/runs={r['mean_majority_share_over_runs']:.3f}, "
                f"mean deviations={r['mean_deviations_from_majority']:.3f}, "
                f"dev=1:{int(r['n_dev_1'])}, dev=2:{int(r['n_dev_2'])}, "
                f"dev=3:{int(r['n_dev_3'])}, dev=4:{int(r['n_dev_4'])}"
            )

    print("\nSaved files:")
    print(f"  - {per_run_path}")
    print(f"  - {summary_path}")
    print(f"  - {ranking_path}")
    print(f"  - {disag_path}")
    if boundary_df is not None:
        print(f"  - {boundary_path}")
    if instability_df is not None and not instability_df.empty:
        print(f"  - {instability_path}")
    if boot_df is not None:
        print(f"  - {bootstrap_path}")


if __name__ == "__main__":
    main()
