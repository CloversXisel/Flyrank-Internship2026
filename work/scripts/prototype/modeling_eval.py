"""Controlled ranking evaluation and ablation prototype for content refresh triage.

Implements `evaluate_ranking()` and `run_experiments()` per `work/outputs/contract.md`:
- Single source of truth: delegates data loading, feature-set partitioning, leakage
  assertions, and sklearn preprocessing pipelines to ``data_pipeline.py``.
- Single baseline: evaluates ``hitl_engine.score_baseline()`` (ML-07 formula) on the
  identical out-of-fold indices used for ML models.
- Primary validation: 5-fold StratifiedGroupKFold grouped by ``client_id``.
- Diagnostic validation: 5-fold StratifiedKFold explicitly labeled ``diagnostic_only``.
- Models: balanced LogisticRegression (with split-isolated StandardScaler) and
  RandomForestClassifier (fixed seed=42), both wrapped with split-isolated
  ``data_pipeline.build_preprocessor()`` inside sklearn Pipelines.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from . import data_pipeline, hitl_engine
except ImportError:
    _PROTOTYPE_DIR = Path(__file__).resolve().parent
    if str(_PROTOTYPE_DIR) not in sys.path:
        sys.path.insert(0, str(_PROTOTYPE_DIR))
    import data_pipeline
    import hitl_engine


FeatureTier = data_pipeline.FeatureTier
RANDOM_STATE = 42
DEFAULT_RAW_PATH = data_pipeline.DEFAULT_RAW_PATH


def build_candidate_models(
    *,
    feature_tier: FeatureTier = "tier1",
    include_engineered: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, BaseEstimator]:
    """Instantiate balanced LogisticRegression and fixed-seed RandomForestClassifier Pipelines.

    Median imputation, numeric scaling (for LogisticRegression), and one-hot encoding are
    encapsulated inside ``sklearn.pipeline.Pipeline`` via ``data_pipeline.build_preprocessor()``
    so every CV fold fits strictly on training data with zero leakage.
    """
    num_cols, cat_cols, bin_cols = data_pipeline.get_feature_columns(
        feature_tier,
        include_engineered=include_engineered,
    )
    return {
        "logistic_regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    data_pipeline.build_preprocessor(
                        num_cols,
                        cat_cols,
                        bin_cols,
                        scale_numeric=True,
                    ),
                ),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    data_pipeline.build_preprocessor(
                        num_cols,
                        cat_cols,
                        bin_cols,
                        scale_numeric=False,
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=25,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def precision_at_k(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    k: int,
) -> float:
    """Compute fraction of true positives among the top-`k` items ranked descending by `scores`."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    if y_arr.shape[0] != s_arr.shape[0]:
        raise ValueError("y_true and scores must have the same length.")
    if y_arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("scores contains NaN or infinite values.")

    top_idx = np.argsort(-s_arr, kind="mergesort")[: min(k, y_arr.size)]
    return float(np.mean(y_arr[top_idx]))


def evaluate_ranking(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    *,
    k_values: tuple[int, ...] = (20, 50, 100),
    threshold: float = 0.50,
    prefix: str = "",
) -> dict[str, float]:
    """Evaluate ranking and probability discrimination quality.

    Returns Precision@k for each `k` in `k_values`, ROC-AUC, Average Precision,
    base positive rate, and Brier score.
    """
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_score, dtype=float)
    if y_arr.ndim != 1 or s_arr.ndim != 1 or y_arr.shape[0] != s_arr.shape[0]:
        raise ValueError("y_true and y_score must be 1D arrays of equal length.")
    if y_arr.size == 0:
        raise ValueError("Cannot evaluate ranking on empty inputs.")
    if not np.all(np.isfinite(s_arr)):
        raise ValueError("y_score contains NaN or infinite values.")

    metrics: dict[str, float] = {
        f"{prefix}n_samples": float(y_arr.size),
        f"{prefix}n_positives": float(np.sum(y_arr == 1)),
        f"{prefix}base_rate": float(np.mean(y_arr == 1)),
    }
    for k in k_values:
        metrics[f"{prefix}precision_at_{k}"] = precision_at_k(y_arr, s_arr, k)

    if np.unique(y_arr).size == 2:
        metrics[f"{prefix}roc_auc"] = float(roc_auc_score(y_arr, s_arr))
        metrics[f"{prefix}average_precision"] = float(average_precision_score(y_arr, s_arr))
    else:
        metrics[f"{prefix}roc_auc"] = 0.0
        metrics[f"{prefix}average_precision"] = 0.0

    clipped_probs = np.clip(s_arr, 0.0, 1.0)
    metrics[f"{prefix}brier_score"] = float(brier_score_loss(y_arr, clipped_probs))
    metrics[f"{prefix}positive_pred_rate_at_{threshold:.2f}"] = float(np.mean(s_arr >= threshold))
    return metrics


def _generate_verified_folds(
    df: pd.DataFrame,
    y: np.ndarray,
    *,
    split_mode: Literal["primary_grouped", "diagnostic_only"],
    n_splits: int,
    random_state: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Build deterministic CV folds and assert exact OOF coverage and group isolation."""
    groups = df["client_id"].to_numpy()
    if split_mode == "primary_grouped":
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = list(splitter.split(df, y, groups=groups))
    elif split_mode == "diagnostic_only":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        folds = list(splitter.split(df, y))
    else:
        raise ValueError(f"Unknown split_mode: {split_mode!r}")

    seen_val = np.zeros(len(df), dtype=int)
    group_overlap_folds = 0
    fold_sizes: list[int] = []
    for train_idx, val_idx in folds:
        seen_val[val_idx] += 1
        fold_sizes.append(int(len(val_idx)))
        if np.unique(y[train_idx]).size < 2 or np.unique(y[val_idx]).size < 2:
            raise ValueError(f"Fold in {split_mode} has fewer than 2 target classes.")
        if set(groups[train_idx]).intersection(set(groups[val_idx])):
            group_overlap_folds += 1

    if not np.all(seen_val == 1):
        raise AssertionError(f"OOF coverage check failed for {split_mode}: expected every row once.")
    if split_mode == "primary_grouped" and group_overlap_folds > 0:
        raise AssertionError(
            f"Client leakage detected in primary_grouped split across {group_overlap_folds} folds."
        )

    return folds, {
        "n_splits": n_splits,
        "fold_val_sizes": fold_sizes,
        "client_overlap_folds": group_overlap_folds,
        "oof_exact_once": True,
    }


def _summarize_fold_metrics(
    fold_metrics: list[dict[str, float]],
    k_values: tuple[int, ...],
) -> dict[str, float]:
    """Aggregate per-fold mean and standard deviation for key ranking metrics."""
    keys = ["roc_auc", "average_precision", *(f"precision_at_{k}" for k in k_values)]
    summary: dict[str, float] = {}
    for key in keys:
        vals = [m[key] for m in fold_metrics]
        summary[f"{key}_fold_mean"] = float(np.mean(vals))
        summary[f"{key}_fold_std"] = float(np.std(vals))
    return summary


def _safe_int(value: Any) -> int | None:
    """Convert numeric value to int or return None when missing/non-finite."""
    if value is None or pd.isna(value):
        return None
    fval = float(value)
    if not np.isfinite(fval):
        return None
    return int(round(fval))


def _safe_float(value: Any) -> float | None:
    """Convert numeric value to float or return None when missing/non-finite."""
    if value is None or pd.isna(value):
        return None
    fval = float(value)
    if not np.isfinite(fval):
        return None
    return fval


def _describe_false_positive(row: pd.Series, *, feature_tier: str | None = None) -> str:
    """Build a concise, data-grounded explanation for why a non-declining item scored high.

    When ``feature_tier="tier1"``, the diagnosis references only Tier-1 leak-free
    features (content_age_days, days_since_last_update, word_count, content_type,
    keyword data) and never Tier-2 90-day diagnostic columns (impressions_90d,
    avg_position, ctr, sessions_90d, etc.).
    """
    cues: list[str] = []
    days_upd = _safe_float(row.get("days_since_last_update"))
    age_days = _safe_int(row.get("content_age_days"))
    word_cnt = _safe_float(row.get("word_count"))
    has_wc = _safe_int(row.get("has_word_count"))
    has_kw = _safe_int(row.get("has_keyword_data"))

    # --- Tier-1 leak-free cues (always included) ---
    if days_upd is not None and age_days is not None:
        ratio = days_upd / max(age_days, 1)
        if days_upd >= 180:
            cues.append(f"stale update age ({int(days_upd)}d)")
        elif ratio > 0.5:
            cues.append(f"high update_lag_ratio ({ratio:.2f}, {int(days_upd)}d / {age_days}d)")
    elif days_upd is not None and days_upd >= 180:
        cues.append(f"stale update age ({int(days_upd)}d)")

    if age_days is not None and age_days >= 365:
        cues.append(f"old content ({age_days}d)")

    if has_wc == 0 or word_cnt is None:
        cues.append("missing word_count")
    elif word_cnt < 1200:
        cues.append(f"short word_count ({int(word_cnt)})")

    if has_kw is not None and has_kw == 0:
        cues.append("missing keyword data")

    # --- Tier-2 diagnostic cues (only when tier allows) ---
    if feature_tier != "tier1":
        imp_90d = _safe_float(row.get("impressions_90d"))
        avg_pos = _safe_float(row.get("avg_position"))
        has_pos = _safe_int(row.get("has_position_data")) or 0
        ctr_val = _safe_float(row.get("ctr"))

        if imp_90d is not None and imp_90d >= 1000:
            cues.append(f"high 90d visibility ({int(imp_90d):,} imp)")
        if has_pos == 1 and avg_pos is not None and avg_pos > 10:
            cues.append(f"off-page-1 avg_position ({avg_pos:.1f})")
        elif has_pos == 0 or avg_pos is None:
            cues.append("unranked / missing avg_position")
        if ctr_val is not None and imp_90d is not None and ctr_val < 0.5 and imp_90d >= 500:
            cues.append(f"low ctr ({ctr_val:.2f}%)")

    if not cues:
        age_str = f"{age_days}d" if age_days is not None else "N/A"
        ctype = row.get("content_type")
        ctype_str = "unknown" if pd.isna(ctype) else str(ctype)
        cues.append(f"content_age={age_str}, type={ctype_str}")

    trend_raw = row.get("trend_direction")
    trend = "unknown" if pd.isna(trend_raw) else str(trend_raw)
    trend_pct = _safe_float(row.get("trend_pct"))
    pct_note = f" ({trend_pct:+.1f}%)" if trend_pct is not None else ""
    return f"Signals ({'; '.join(cues)}) resembled declining items, but observed 30d trend was '{trend}'{pct_note}."


def extract_false_positive_cases(
    df: pd.DataFrame,
    y_true: np.ndarray,
    oof_scores: np.ndarray,
    *,
    split_name: str,
    regime_name: str,
    model_name: str,
    feature_tier: str | None = None,
    top_n: int = 3,
) -> list[dict[str, Any]]:
    """Extract the top-`top_n` highest-scoring false-positive error cases from OOF predictions."""
    audit_df = df.copy()
    audit_df["oof_score"] = oof_scores
    audit_df["true_label"] = y_true
    audit_df = audit_df.sort_values("oof_score", ascending=False, kind="mergesort").reset_index(drop=True)
    audit_df["oof_rank"] = audit_df.index + 1

    fp_df = audit_df[audit_df["true_label"] == 0].head(top_n)
    cases: list[dict[str, Any]] = []
    for idx in range(len(fp_df)):
        row_series = fp_df.iloc[idx]
        content_type_val = row_series.get("content_type")
        trend_dir_val = row_series.get("trend_direction")
        cases.append(
            {
                "fp_case": idx + 1,
                "split": split_name,
                "regime": regime_name,
                "model": model_name,
                "oof_rank": int(row_series["oof_rank"]),
                "oof_score": float(row_series["oof_score"]),
                "true_label": int(row_series["true_label"]),
                "trend_direction": "unknown" if pd.isna(trend_dir_val) else str(trend_dir_val),
                "trend_pct": _safe_float(row_series.get("trend_pct")),
                "content_id": str(row_series["content_id"]),
                "client_id": str(row_series["client_id"]),
                "content_type": "unknown" if pd.isna(content_type_val) else str(content_type_val),
                "content_age_days": _safe_int(row_series.get("content_age_days")),
                "days_since_last_update": _safe_int(row_series.get("days_since_last_update")),
                "word_count": _safe_int(row_series.get("word_count")),
                "has_word_count": _safe_int(row_series.get("has_word_count")),
                "has_keyword_data": _safe_int(row_series.get("has_keyword_data")),
                "impressions_90d": _safe_int(row_series.get("impressions_90d")),
                "clicks_90d": _safe_int(row_series.get("clicks_90d")),
                "sessions_90d": _safe_int(row_series.get("sessions_90d")),
                "avg_position": _safe_float(row_series.get("avg_position")),
                "ctr": _safe_float(row_series.get("ctr")),
                "why_hard": _describe_false_positive(row_series, feature_tier=feature_tier),
            }
        )
    return cases


def _align_baseline_vector(
    prepared_df: pd.DataFrame,
    baseline_scores: pd.Series | np.ndarray | Sequence[float] | None,
) -> np.ndarray:
    """Resolve and validate the ML-07 baseline score vector aligned to ``prepared_df``."""
    if baseline_scores is None:
        scores_series = hitl_engine.score_baseline(prepared_df)
    elif isinstance(baseline_scores, pd.Series):
        if len(baseline_scores) == len(prepared_df) and baseline_scores.index.equals(prepared_df.index):
            scores_series = baseline_scores
        elif baseline_scores.index.is_unique and prepared_df["content_id"].isin(baseline_scores.index).any():
            scores_series = prepared_df["content_id"].map(baseline_scores)
        elif len(baseline_scores) == len(prepared_df):
            scores_series = pd.Series(baseline_scores.to_numpy(), index=prepared_df.index)
        else:
            raise ValueError(
                f"baseline_scores length ({len(baseline_scores)}) does not match prepared_df ({len(prepared_df)})."
            )
    else:
        arr = np.asarray(baseline_scores, dtype=float)
        if arr.ndim != 1 or len(arr) != len(prepared_df):
            raise ValueError(
                f"baseline_scores must be 1D with length {len(prepared_df)}, got shape {arr.shape}."
            )
        scores_series = pd.Series(arr, index=prepared_df.index)

    vec = pd.to_numeric(scores_series, errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(vec)):
        raise ValueError("baseline_scores contains NaN or infinite values.")
    return vec


def run_experiments(
    df: pd.DataFrame | None = None,
    *,
    data_path: Path | str | None = None,
    baseline_scores: pd.Series | np.ndarray | Sequence[float] | None = None,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
    k_values: tuple[int, ...] = (20, 50, 100),
    top_n_false_positives: int = 3,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run controlled ablation (ML-07 Baseline vs. Tier-1 Leak-Free vs. Tier-2 Diagnostic) on identical OOF indices.

    Evaluates both:
    - Primary split: 5-fold ``StratifiedGroupKFold`` grouped by ``client_id``.
    - Diagnostic split: 5-fold ``StratifiedKFold`` explicitly labeled ``diagnostic_only``.
    """
    validation_report: dict[str, Any] | None = None
    if df is None:
        resolved_path = Path(data_path) if data_path is not None else DEFAULT_RAW_PATH
        prepared_df, validation_report = data_pipeline.load_and_validate(resolved_path)
    else:
        prepared_df = df.reset_index(drop=True)

    target_col = data_pipeline.TARGET_COLUMN
    if target_col not in prepared_df.columns:
        raise ValueError(f"Prepared DataFrame must contain '{target_col}'.")

    feature_sets = data_pipeline.build_feature_sets(
        prepared_df,
        target_col=target_col,
        include_engineered=True,
    )
    y = feature_sets["y"].to_numpy(dtype=int)
    base_rate = float(np.mean(y))
    n_rows = len(prepared_df)

    baseline_vector = _align_baseline_vector(prepared_df, baseline_scores)

    split_specs: list[tuple[str, str, Literal["primary_grouped", "diagnostic_only"]]] = [
        ("stratified_group_kfold", "primary", "primary_grouped"),
        ("stratified_kfold_diagnostic_only", "diagnostic_only", "diagnostic_only"),
    ]

    ablation_rows: list[dict[str, Any]] = []
    split_integrity: dict[str, Any] = {}
    oof_store: dict[str, np.ndarray] = {}

    for split_name, split_role, split_mode in split_specs:
        folds, integrity = _generate_verified_folds(
            prepared_df,
            y,
            split_mode=split_mode,
            n_splits=n_splits,
            random_state=random_state,
        )
        split_integrity[split_name] = {"split_role": split_role, **integrity}

        # 1. ML-07 baseline rules (hitl_engine.score_baseline) on the exact same OOF fold indices.
        baseline_oof = np.zeros(n_rows, dtype=float)
        baseline_fold_metrics: list[dict[str, float]] = []
        for _, val_idx in folds:
            val_scores = baseline_vector[val_idx]
            baseline_oof[val_idx] = val_scores
            baseline_fold_metrics.append(evaluate_ranking(y[val_idx], val_scores, k_values=k_values))

        oof_store[f"{split_name}__baseline__baseline_rules"] = baseline_oof
        ablation_rows.append(
            {
                "split": split_name,
                "split_role": split_role,
                "regime": "baseline",
                "model": "baseline_rules",
                **evaluate_ranking(y, baseline_oof, k_values=k_values),
                **_summarize_fold_metrics(baseline_fold_metrics, k_values),
            }
        )

        # 2 & 3. Controlled ML ablation on identical OOF indices: Tier-1 Leak-Free vs. Tier-2 Diagnostic.
        tier_specs: list[tuple[str, FeatureTier]] = [
            ("tier1_leak_free", "tier1"),
            ("tier2_diagnostic", "tier1_plus_tier2"),
        ]
        for regime_name, feature_tier in tier_specs:
            tier_bundle = feature_sets[feature_tier]
            x_all: pd.DataFrame = tier_bundle["X"]
            data_pipeline.assert_no_leakage(
                tier_bundle["feature_columns"],
                allow_tier2=(feature_tier == "tier1_plus_tier2"),
            )

            candidate_templates = build_candidate_models(
                feature_tier=feature_tier,
                include_engineered=True,
                random_state=random_state,
            )
            model_oof = {name: np.zeros(n_rows, dtype=float) for name in candidate_templates}
            model_fold_metrics: dict[str, list[dict[str, float]]] = {
                name: [] for name in candidate_templates
            }

            for train_idx, val_idx in folds:
                x_train = x_all.iloc[train_idx]
                x_val = x_all.iloc[val_idx]
                y_train = y[train_idx]
                y_val = y[val_idx]

                for model_name, template in candidate_templates.items():
                    estimator = clone(template)
                    estimator.fit(x_train, y_train)
                    val_probs = np.asarray(estimator.predict_proba(x_val)[:, 1], dtype=float)
                    model_oof[model_name][val_idx] = val_probs
                    model_fold_metrics[model_name].append(
                        evaluate_ranking(y_val, val_probs, k_values=k_values)
                    )

            for model_name, oof_probs in model_oof.items():
                oof_store[f"{split_name}__{regime_name}__{model_name}"] = oof_probs
                ablation_rows.append(
                    {
                        "split": split_name,
                        "split_role": split_role,
                        "regime": regime_name,
                        "model": model_name,
                        **evaluate_ranking(y, oof_probs, k_values=k_values),
                        **_summarize_fold_metrics(model_fold_metrics[model_name], k_values),
                    }
                )

    results_df = pd.DataFrame(ablation_rows)

    # Identify best primary ML model (StratifiedGroupKFold) by P@50 (or largest k), AP, ROC-AUC.
    selection_k = 50 if 50 in k_values else k_values[-1]
    selection_col = f"precision_at_{selection_k}"
    primary_ml_df = results_df[
        (results_df["split_role"] == "primary") & (results_df["regime"] != "baseline")
    ].sort_values(
        [selection_col, "average_precision", "roc_auc"],
        ascending=[False, False, False],
        kind="mergesort",
    )
    best_primary = primary_ml_df.iloc[0]
    best_oof_key = (
        f"{best_primary['split']}__{best_primary['regime']}__{best_primary['model']}"
    )
    _regime_to_tier = {
        "tier1_leak_free": "tier1",
        "tier2_diagnostic": "tier1_plus_tier2",
    }
    false_positive_cases = extract_false_positive_cases(
        prepared_df,
        y,
        oof_store[best_oof_key],
        split_name=str(best_primary["split"]),
        regime_name=str(best_primary["regime"]),
        model_name=str(best_primary["model"]),
        feature_tier=_regime_to_tier.get(str(best_primary["regime"])),
        top_n=top_n_false_positives,
    )

    # Also extract top-N FP cases for Tier-1 Leak-Free (strictly pre-outcome primary best).
    primary_t1_best = results_df[
        (results_df["split_role"] == "primary") & (results_df["regime"] == "tier1_leak_free")
    ].sort_values(
        [selection_col, "average_precision", "roc_auc"],
        ascending=[False, False, False],
        kind="mergesort",
    ).iloc[0]
    t1_oof_key = (
        f"{primary_t1_best['split']}__{primary_t1_best['regime']}__{primary_t1_best['model']}"
    )
    tier1_false_positive_cases = extract_false_positive_cases(
        prepared_df,
        y,
        oof_store[t1_oof_key],
        split_name=str(primary_t1_best["split"]),
        regime_name=str(primary_t1_best["regime"]),
        model_name=str(primary_t1_best["model"]),
        feature_tier="tier1",
        top_n=top_n_false_positives,
    )

    oof_predictions_df = prepared_df[["content_id", "client_id", target_col]].copy()
    for key, values in oof_store.items():
        oof_predictions_df[key] = values

    def _selected_summary(row: pd.Series, oof_key: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "split": str(row["split"]),
            "regime": str(row["regime"]),
            "model": str(row["model"]),
            "oof_key": oof_key,
            "selection_metric": selection_col,
        }
        for k in k_values:
            p_col = f"precision_at_{k}"
            payload[p_col] = float(row[p_col])
        payload["roc_auc"] = float(row["roc_auc"])
        payload["average_precision"] = float(row["average_precision"])
        return payload

    summary: dict[str, Any] = {
        "dataset_summary": {
            "rows": int(n_rows),
            "unique_clients": int(prepared_df["client_id"].nunique()),
            "positive_rows": int(np.sum(y == 1)),
            "base_rate": base_rate,
            "random_state": random_state,
        },
        "validation_report": validation_report,
        "split_integrity": split_integrity,
        "results_df": results_df,
        "comparison_table": results_df.to_dict(orient="records"),
        "best_primary_model": _selected_summary(best_primary, best_oof_key),
        "best_tier1_model": _selected_summary(primary_t1_best, t1_oof_key),
        "false_positive_cases": false_positive_cases,
        "tier1_false_positive_cases": tier1_false_positive_cases,
        "oof_predictions": oof_predictions_df,
    }

    if verbose:
        _print_experiment_report(summary)

    return summary


def _fmt_opt(value: Any, fmt: str = "") -> str:
    """Format optional numeric values safely as 'N/A' when None."""
    if value is None:
        return "N/A"
    return format(value, fmt) if fmt else str(value)


def _print_experiment_report(summary: dict[str, Any]) -> None:
    """Print controlled ablation results and concrete false-positive error cases."""
    ds = summary["dataset_summary"]
    print("=== Controlled OOF Ranking & Ablation Report ===")
    print(
        f"Rows: {ds['rows']:,} | Clients: {ds['unique_clients']} | "
        f"Positives: {ds['positive_rows']:,} | Base rate: {ds['base_rate']:.4f} | Seed: {ds['random_state']}"
    )
    for split_name, info in summary["split_integrity"].items():
        print(
            f"Split [{split_name}] (role={info['split_role']}): "
            f"folds={info['n_splits']}, val_sizes={info['fold_val_sizes']}, "
            f"client_overlap_folds={info['client_overlap_folds']}, oof_exact_once={info['oof_exact_once']}"
        )

    p_cols = [
        col
        for col in summary["results_df"].columns
        if col.startswith("precision_at_") and not col.endswith(("_fold_mean", "_fold_std"))
    ]
    metric_cols = ["base_rate", *p_cols, "roc_auc", "average_precision"]
    cols = ["split", "split_role", "regime", "model", *metric_cols]
    display_df = summary["results_df"][cols].copy()
    for metric_col in metric_cols:
        display_df[metric_col] = display_df[metric_col].map(lambda v: f"{v:.4f}")

    print("\n--- Identical-OOF Controlled Ablation Table ---")
    print(display_df.to_string(index=False))

    best = summary["best_primary_model"]
    p_summary = ", ".join(
        f"P@{col.split('_')[-1]}={best[col]:.4f}" for col in p_cols if col in best
    )
    print(
        f"\nBest Primary Model (StratifiedGroupKFold): "
        f"{best['regime']} / {best['model']} "
        f"({p_summary}, ROC-AUC={best['roc_auc']:.4f}, "
        f"AP={best['average_precision']:.4f})"
    )

    print("\n--- 3 Concrete False-Positive Error Cases (Primary StratifiedGroupKFold OOF) ---")
    for case in summary["false_positive_cases"]:
        imp_str = _fmt_opt(case["impressions_90d"], ",")
        clicks_str = _fmt_opt(case["clicks_90d"])
        pos_str = _fmt_opt(case["avg_position"], ".1f")
        ctr_str = f"{case['ctr']:.2f}%" if case["ctr"] is not None else "N/A"
        age_str = f"{case['content_age_days']}d" if case["content_age_days"] is not None else "N/A"
        upd_str = (
            f"{case['days_since_last_update']}d"
            if case["days_since_last_update"] is not None
            else "N/A"
        )
        wc_str = _fmt_opt(case["word_count"])
        print(
            f"[FP #{case['fp_case']}] {case['content_id']} (client={case['client_id']}) | "
            f"oof_rank={case['oof_rank']} | prob={case['oof_score']:.4f} | "
            f"true_label={case['true_label']} ({case['trend_direction']}) | "
            f"imp_90d={imp_str}, clicks_90d={clicks_str}, "
            f"pos={pos_str}, ctr={ctr_str}, wc={wc_str}, "
            f"age={age_str}, upd={upd_str} | "
            f"{case['why_hard']}"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled OOF ranking ablation for content refresh triage."
    )
    parser.add_argument("--input", default=str(DEFAULT_RAW_PATH), help="Path to raw CSV.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_experiments(
        data_path=Path(args.input),
        n_splits=args.n_splits,
        random_state=args.seed,
        verbose=True,
    )
