"""Prototype HITL scoring and decision-support queue engine.

Implements:
1. ``score_baseline(df)``: Transparent fixed-threshold rule score matching
   ML-07 logic (``work/notebooks/w04_baseline_score.ipynb``) with zero target
   leakage.
2. ``build_hitl_queue(df, model_scores, baseline_scores)``: Combines model
   probabilities and ML-07 baseline scores into a ranked, auditable
   decision-support queue with confidence tiers, reason codes, suggested
   editorial actions, provenance metadata, and blank/pending human-in-the-loop
   review columns.

Contract alignment:
- ``work/outputs/contract.md``
- Zero target leakage: forbidden Target-Derived columns (``trend_direction``,
  ``trend_pct``, ``*_last_30d``, ``*_prev_30d``, ``is_declining_label``) are
  never read by scoring, reason-code, confidence, or action logic.
- Rate columns (``ctr``, ``engagement_rate``, ``scroll_rate``) are on a 0-100
  percentage scale (e.g. ``1.0`` = 1.0%).
- ``avg_position == 0`` is treated as missing position data, never rank 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Union

import numpy as np
import pandas as pd


ScoreInput = Union[
    pd.Series,
    pd.DataFrame,
    np.ndarray,
    Sequence[float],
    Mapping[str, float],
]

# ---------------------------------------------------------------------------
# Contract & Leakage-Guard Constants (work/outputs/contract.md Section 1.2)
# ---------------------------------------------------------------------------

FORBIDDEN_TARGET_COLUMNS: frozenset[str] = frozenset(
    {
        "trend_direction",
        "trend_pct",
        "impressions_last_30d",
        "impressions_prev_30d",
        "clicks_last_30d",
        "sessions_last_30d",
        "clicks_prev_30d",
        "sessions_prev_30d",
        "is_declining_label",
    }
)

# ---------------------------------------------------------------------------
# ML-07 Fixed Baseline Thresholds (work/notebooks/w04_baseline_score.ipynb)
# ---------------------------------------------------------------------------

BASELINE_VERSION = "ml07_v1"
BASELINE_MIN_IMPRESSIONS = 500
BASELINE_STALE_DAYS = 180
BASELINE_LOW_CTR = 1.0  # 0-100 scale: 1.0 == 1.0%
BASELINE_POSITION_MIN = 4.0
BASELINE_POSITION_MAX = 20.0
# Fixed cap for normalizing log1p(impressions) * signal_count (0..3 signals)
# onto [0, 1] without slice-dependent min-max distortion.
BASELINE_SCORE_CAP = 30.0

# ---------------------------------------------------------------------------
# Diagnostic, Action & Confidence Thresholds (zero target leakage)
# ---------------------------------------------------------------------------

THIN_CONTENT_MAX_WORDS = 1200
THIN_CONTENT_MIN_IMPRESSIONS = 250
CTR_REVIEW_MAX_CTR = 0.5  # 0-100 scale: 0.5 == 0.5%
CTR_REVIEW_MAX_POSITION = 20.0
ENGAGEMENT_REVIEW_MIN_SESSIONS = 30
ENGAGEMENT_REVIEW_MAX_RATE = 30.0  # 0-100 scale: 30.0 == 30%

MODEL_DECLINE_RISK_THRESHOLD = 0.65
MODEL_OPPORTUNITY_THRESHOLD = 0.50

HIGH_AGREEMENT_MAX_GAP = 0.25
DISAGREEMENT_MIN_GAP = 0.40
HIGH_COMPLETENESS_THRESHOLD = 0.80
LOW_COMPLETENESS_THRESHOLD = 0.60

VALID_CONFIDENCE_TIERS: tuple[str, ...] = ("High", "Medium", "Low")
VALID_ACTIONS: tuple[str, ...] = (
    "expand_and_refresh",
    "refresh_and_review_ctr",
    "refresh_and_review_engagement",
    "refresh",
    "monitor",
)
VALID_HUMAN_DECISIONS: tuple[str, ...] = ("PENDING", "APPROVE", "REJECT", "DEFER")

CORE_QUEUE_COLUMNS: list[str] = [
    "content_id",
    "priority_rank",
    "opportunity_score",
    "confidence_tier",
    "suggested_action",
    "reason_codes",
    "provenance",
    "human_decision",
    "human_override_action",
    "analyst_notes",
]

DIAGNOSTIC_CONTEXT_COLUMNS: list[str] = [
    "model_score",
    "baseline_score",
    "baseline_score_normalized",
    "data_completeness",
    "model_baseline_agreement",
    "impressions_90d",
    "sessions_90d",
    "ctr",
    "avg_position",
    "days_since_last_update",
    "word_count",
]


def _resolve_column(
    columns: pd.Index | Sequence[str],
    candidates: Sequence[str],
) -> str | None:
    """Return the first matching non-forbidden column from ``candidates``."""
    col_set = set(columns)
    for candidate in candidates:
        if candidate in FORBIDDEN_TARGET_COLUMNS:
            continue
        if candidate in col_set:
            return candidate
    return None


def _to_numeric_clean(series: pd.Series) -> pd.Series:
    """Coerce a Series to float64 with +/-inf converted to NaN."""
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.replace([np.inf, -np.inf], np.nan).astype(float)


def _extract_ml07_components(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ML-07 baseline signals and score without target leakage."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df)!r}")

    impressions_col = _resolve_column(df.columns, ("impressions_90d", "impressions"))
    ctr_col = _resolve_column(df.columns, ("ctr",))
    position_col = _resolve_column(df.columns, ("avg_position", "gsc_avg_position"))
    update_age_col = _resolve_column(
        df.columns,
        ("days_since_last_update", "days_since_update", "days_since_content_update"),
    )

    required_map = {
        "impressions": impressions_col,
        "ctr": ctr_col,
        "avg_position": position_col,
        "days_since_last_update": update_age_col,
    }
    missing_cols = [name for name, resolved in required_map.items() if resolved is None]
    if missing_cols:
        raise ValueError(
            f"Missing required baseline columns: {missing_cols}. "
            "Expected leak-free columns matching contract.md."
        )

    if df.empty:
        return pd.DataFrame(
            {
                "_impressions": pd.Series(dtype="float64", index=df.index),
                "_ctr": pd.Series(dtype="float64", index=df.index),
                "_position": pd.Series(dtype="float64", index=df.index),
                "_update_age": pd.Series(dtype="float64", index=df.index),
                "signal_visible": pd.Series(dtype="bool", index=df.index),
                "signal_stale": pd.Series(dtype="bool", index=df.index),
                "signal_low_ctr": pd.Series(dtype="bool", index=df.index),
                "signal_position_opportunity": pd.Series(dtype="bool", index=df.index),
                "signal_count": pd.Series(dtype="int64", index=df.index),
                "baseline_action_score": pd.Series(dtype="float64", index=df.index),
            },
            index=df.index,
        )

    impressions = _to_numeric_clean(df[impressions_col])
    ctr = _to_numeric_clean(df[ctr_col])
    position_raw = _to_numeric_clean(df[position_col])
    # Contract gotcha: avg_position == 0 means missing position data, not rank 0.
    position = position_raw.mask(position_raw <= 0, np.nan)
    update_age = _to_numeric_clean(df[update_age_col])

    signal_visible = (impressions >= BASELINE_MIN_IMPRESSIONS) & impressions.notna()
    signal_stale = (update_age >= BASELINE_STALE_DAYS) & update_age.notna()
    signal_low_ctr = (ctr < BASELINE_LOW_CTR) & ctr.notna()
    signal_position_opportunity = (
        position.between(BASELINE_POSITION_MIN, BASELINE_POSITION_MAX, inclusive="both")
        & position.notna()
    )

    signal_count = (
        signal_stale.astype(int)
        + signal_low_ctr.astype(int)
        + signal_position_opportunity.astype(int)
    )

    baseline_action_score = (
        np.log1p(impressions.clip(lower=0.0).fillna(0.0))
        * signal_count
        * signal_visible.astype(int)
    ).astype(float)

    return pd.DataFrame(
        {
            "_impressions": impressions,
            "_ctr": ctr,
            "_position": position,
            "_update_age": update_age,
            "signal_visible": signal_visible.astype(bool),
            "signal_stale": signal_stale.astype(bool),
            "signal_low_ctr": signal_low_ctr.astype(bool),
            "signal_position_opportunity": signal_position_opportunity.astype(bool),
            "signal_count": signal_count.astype(int),
            "baseline_action_score": baseline_action_score,
        },
        index=df.index,
    )


def score_baseline(df: pd.DataFrame) -> pd.Series:
    """Compute the transparent fixed-threshold ML-07 baseline action score.

    Rules (zero target leakage, fixed thresholds):
      - Eligibility gate: ``impressions_90d >= 500`` (otherwise score is ``0.0``).
      - Signal 1 (stale): ``days_since_last_update >= 180``.
      - Signal 2 (low CTR): ``ctr < 1.0`` (on the dataset's 0-100 scale = 1.0%).
      - Signal 3 (position opportunity): ``4.0 <= avg_position <= 20.0``
        (with ``avg_position <= 0`` treated as missing data, not rank 0).
      - Score: ``log1p(impressions_90d) * signal_count * visible``.

    Returns:
        ``pd.Series`` of float64 scores named ``"baseline_action_score"``,
        aligned to ``df.index``.
    """
    components = _extract_ml07_components(df)
    scores = components["baseline_action_score"].copy()
    scores.name = "baseline_action_score"
    return scores


def _align_scores(
    df: pd.DataFrame,
    scores: ScoreInput,
    *,
    label: str,
    candidate_cols: tuple[str, ...],
) -> pd.Series:
    """Align model or baseline score inputs to ``df.index``."""
    if isinstance(scores, pd.DataFrame):
        score_col = _resolve_column(scores.columns, candidate_cols)
        if score_col is None:
            numeric_cols = [
                col
                for col in scores.columns
                if col not in FORBIDDEN_TARGET_COLUMNS
                and col != "content_id"
                and pd.api.types.is_numeric_dtype(scores[col])
            ]
            if len(numeric_cols) == 1:
                score_col = numeric_cols[0]
            else:
                raise ValueError(
                    f"Could not identify score column for {label} in DataFrame "
                    f"columns {list(scores.columns)}. Expected one of {candidate_cols}."
                )
        if "content_id" in scores.columns and scores["content_id"].is_unique:
            lookup = scores.set_index("content_id")[score_col]
            aligned = df["content_id"].map(lookup)
            return _to_numeric_clean(aligned)
        scores = scores[score_col]

    if isinstance(scores, pd.Series):
        if len(scores) == len(df) and scores.index.equals(df.index):
            return _to_numeric_clean(scores)
        if (
            scores.index.is_unique
            and df["content_id"].isin(scores.index).any()
        ):
            return _to_numeric_clean(df["content_id"].map(scores))
        if len(scores) == len(df):
            return _to_numeric_clean(pd.Series(scores.to_numpy(), index=df.index))
        raise ValueError(
            f"{label} Series length ({len(scores)}) and index do not align with df ({len(df)})."
        )

    if isinstance(scores, Mapping):
        return _to_numeric_clean(df["content_id"].map(scores))

    if isinstance(scores, (str, bytes)):
        raise TypeError(f"{label} must be numeric scores, not {type(scores)!r}")

    arr = np.asarray(scores)
    if arr.ndim != 1 or len(arr) != len(df):
        raise ValueError(
            f"{label} must be 1D with length {len(df)}, got shape {arr.shape}."
        )
    return _to_numeric_clean(pd.Series(arr, index=df.index))


def _normalize_model_probabilities(raw_model: pd.Series) -> pd.Series:
    """Keep valid [0, 1] probabilities unchanged; scale out-of-range scores."""
    valid = raw_model.dropna()
    if valid.empty:
        return pd.Series(np.zeros(len(raw_model)), index=raw_model.index, dtype=float)
    min_val = float(valid.min())
    max_val = float(valid.max())
    if min_val >= 0.0 and max_val <= 1.0:
        return raw_model.clip(0.0, 1.0)
    if max_val == min_val:
        fill_val = 1.0 if max_val > 0.0 else 0.0
        return pd.Series(
            np.where(raw_model.notna(), fill_val, np.nan),
            index=raw_model.index,
            dtype=float,
        )
    return ((raw_model - min_val) / (max_val - min_val)).clip(0.0, 1.0)


def _normalize_baseline_scores(raw_baseline: pd.Series) -> pd.Series:
    """Normalize ML-07 baseline scores onto [0, 1] with a fixed transparent cap."""
    valid = raw_baseline.dropna()
    if valid.empty:
        return pd.Series(np.zeros(len(raw_baseline)), index=raw_baseline.index, dtype=float)
    min_val = float(valid.min())
    max_val = float(valid.max())
    if min_val >= 0.0 and max_val <= 1.0:
        return raw_baseline.clip(0.0, 1.0)
    scale_cap = max(BASELINE_SCORE_CAP, max_val)
    return (raw_baseline.clip(lower=0.0) / scale_cap).clip(0.0, 1.0)


def _build_reason_codes_row(
    *,
    is_visible: bool,
    has_core_metrics: bool,
    signal_stale: bool,
    signal_low_ctr: bool,
    signal_position_opportunity: bool,
    thin_visible_page: bool,
    ctr_review_candidate: bool,
    engagement_review_candidate: bool,
    model_decline_risk: bool,
    visible_model_opportunity: bool,
    model_baseline_disagreement: bool,
) -> str:
    """Assemble ordered, deduplicated, pipe-delimited leak-free reason codes."""
    reasons: list[str] = []

    if not is_visible:
        reasons.append("low_visibility")
    elif not has_core_metrics:
        reasons.append("missing_metrics")

    if is_visible:
        if signal_stale:
            reasons.append("visible_stale")
        if signal_low_ctr:
            reasons.append("visible_low_ctr")
        if signal_position_opportunity:
            reasons.append("visible_position_opportunity")

    if thin_visible_page:
        reasons.append("thin_visible_page")
    if ctr_review_candidate:
        reasons.append("ctr_review_candidate")
    if engagement_review_candidate:
        reasons.append("engagement_review_candidate")
    if model_decline_risk:
        reasons.append("model_decline_risk")
    if visible_model_opportunity:
        reasons.append("visible_model_opportunity")
    if model_baseline_disagreement:
        reasons.append("model_baseline_disagreement")

    if is_visible and has_core_metrics and not any(
        code in reasons
        for code in (
            "visible_stale",
            "visible_low_ctr",
            "visible_position_opportunity",
            "thin_visible_page",
            "ctr_review_candidate",
            "engagement_review_candidate",
            "model_decline_risk",
            "visible_model_opportunity",
        )
    ):
        reasons.append("visible_no_clear_issue")

    deduped = list(dict.fromkeys(reasons))
    return "|".join(deduped or ["visible_no_clear_issue"])


def _assign_suggested_action(reason_codes_str: str, is_visible: bool) -> str:
    """Map leak-free reason tokens to discrete editorial actions."""
    if not is_visible:
        return "monitor"

    reasons = set(reason_codes_str.split("|"))
    has_refresh_driver = bool(
        reasons.intersection(
            {
                "model_decline_risk",
                "visible_model_opportunity",
                "visible_stale",
                "visible_low_ctr",
                "visible_position_opportunity",
            }
        )
    )

    if "thin_visible_page" in reasons and (has_refresh_driver or "visible_stale" in reasons):
        return "expand_and_refresh"
    if "thin_visible_page" in reasons and "missing_metrics" not in reasons:
        return "expand_and_refresh"
    if "ctr_review_candidate" in reasons and reasons.intersection(
        {"model_decline_risk", "visible_model_opportunity", "visible_stale"}
    ):
        return "refresh_and_review_ctr"
    if "engagement_review_candidate" in reasons and reasons.intersection(
        {"model_decline_risk", "visible_model_opportunity", "visible_stale"}
    ):
        return "refresh_and_review_engagement"
    if has_refresh_driver:
        return "refresh"
    return "monitor"


def _assign_confidence_tier(
    *,
    is_visible: bool,
    has_core_metrics: bool,
    has_valid_scores: bool,
    completeness: float,
    model_prob: float,
    baseline_norm: float,
) -> str:
    """Assign High / Medium / Low confidence via model-baseline agreement + completeness."""
    if not has_valid_scores or completeness < LOW_COMPLETENESS_THRESHOLD:
        return "Low"

    gap = abs(model_prob - baseline_norm)
    if gap > DISAGREEMENT_MIN_GAP:
        return "Low"

    if not is_visible and model_prob < MODEL_DECLINE_RISK_THRESHOLD:
        return "Low"

    if not has_core_metrics and gap > HIGH_AGREEMENT_MAX_GAP:
        return "Low"

    both_high = (
        model_prob >= MODEL_OPPORTUNITY_THRESHOLD
        and baseline_norm >= 0.35
    )
    both_low = (
        model_prob < 0.40
        and baseline_norm < 0.25
    )
    if (
        has_core_metrics
        and completeness >= HIGH_COMPLETENESS_THRESHOLD
        and is_visible
        and gap <= HIGH_AGREEMENT_MAX_GAP
        and (both_high or both_low)
    ):
        return "High"

    return "Medium"


def build_hitl_queue(
    df: pd.DataFrame,
    model_scores: ScoreInput,
    baseline_scores: ScoreInput | None = None,
    *,
    model_weight: float = 0.70,
    baseline_weight: float = 0.30,
    model_name: str = "model",
    baseline_name: str = BASELINE_VERSION,
    include_context_columns: bool = True,
) -> pd.DataFrame:
    """Build a prioritized, auditable HITL decision-support queue.

    Args:
        df: Prepared or raw dataset containing ``content_id`` and Tier-1 /
            Tier-2 diagnostic columns (forbidden Target-Derived columns are
            never read).
        model_scores: Predicted decline probabilities in ``[0, 1]`` (or
            Series/DataFrame/Mapping aligned to ``df``).
        baseline_scores: ML-07 baseline scores (defaults to ``score_baseline(df)``
            if ``None``).
        model_weight: Blend weight for normalized model score (default ``0.70``).
        baseline_weight: Blend weight for normalized baseline score (default ``0.30``).
        model_name: Label recorded in ``provenance`` for the model source.
        baseline_name: Label recorded in ``provenance`` for the baseline rule.
        include_context_columns: If ``True``, append safe diagnostic context
            columns after the core HITL queue columns.

    Returns:
        Ranked ``pd.DataFrame`` with required columns:
        ``content_id``, ``priority_rank``, ``opportunity_score``,
        ``confidence_tier``, ``suggested_action``, ``reason_codes``,
        ``provenance``, ``human_decision``, ``human_override_action``,
        ``analyst_notes`` (plus safe diagnostic columns when enabled).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df)!r}")
    if "content_id" not in df.columns:
        raise ValueError("Input DataFrame must contain 'content_id'.")
    if df["content_id"].isna().any():
        raise ValueError("Input DataFrame contains null 'content_id' values.")
    if df["content_id"].duplicated().any():
        raise ValueError("Input DataFrame contains duplicate 'content_id' values.")
    if model_weight < 0 or baseline_weight < 0 or (model_weight + baseline_weight) <= 0:
        raise ValueError("model_weight and baseline_weight must be non-negative with positive sum.")

    total_weight = float(model_weight + baseline_weight)
    mw = float(model_weight) / total_weight
    bw = float(baseline_weight) / total_weight

    if df.empty:
        empty_cols = list(CORE_QUEUE_COLUMNS)
        if include_context_columns:
            empty_cols.extend(DIAGNOSTIC_CONTEXT_COLUMNS)
        return pd.DataFrame(columns=empty_cols)

    components = _extract_ml07_components(df)
    raw_model = _align_scores(
        df,
        model_scores,
        label="model_scores",
        candidate_cols=("best_model_probability", "model_score", "probability", "score"),
    )
    if baseline_scores is None:
        raw_baseline = components["baseline_action_score"].copy()
    else:
        raw_baseline = _align_scores(
            df,
            baseline_scores,
            label="baseline_scores",
            candidate_cols=("baseline_action_score", "baseline_score", "baseline_refresh_score", "score"),
        )

    has_valid_model = raw_model.notna()
    has_valid_baseline = raw_baseline.notna()
    has_valid_scores = has_valid_model & has_valid_baseline

    model_prob = _normalize_model_probabilities(raw_model).fillna(0.0)
    baseline_norm = _normalize_baseline_scores(raw_baseline).fillna(0.0)

    opportunity_score = ((mw * model_prob + bw * baseline_norm) * 100.0).clip(0.0, 100.0).round(4)
    model_baseline_agreement = (1.0 - (model_prob - baseline_norm).abs()).clip(0.0, 1.0).round(4)

    impressions = components["_impressions"]
    ctr = components["_ctr"]
    position = components["_position"]
    update_age = components["_update_age"]

    impressions_ok = impressions.notna() & (impressions >= 0)
    ctr_ok = ctr.notna() & (ctr >= 0)
    position_ok = position.notna()
    update_age_ok = update_age.notna() & (update_age >= 0)
    has_core_metrics = impressions_ok & ctr_ok & position_ok & update_age_ok

    # Optional leak-free Tier-1 / Tier-2 diagnostic columns
    word_count = (
        _to_numeric_clean(df["word_count"])
        if "word_count" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    sessions = (
        _to_numeric_clean(df["sessions_90d"])
        if "sessions_90d" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    engagement_rate = (
        _to_numeric_clean(df["engagement_rate"])
        if "engagement_rate" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    scroll_rate = (
        _to_numeric_clean(df["scroll_rate"])
        if "scroll_rate" in df.columns
        else pd.Series(np.nan, index=df.index, dtype=float)
    )

    completeness_checks: list[pd.Series] = [
        impressions_ok,
        ctr_ok,
        position_ok,
        update_age_ok,
        has_valid_model,
        has_valid_baseline,
    ]
    if "word_count" in df.columns:
        completeness_checks.append(word_count.notna() & (word_count > 0))
    if "sessions_90d" in df.columns:
        completeness_checks.append(sessions.notna() & (sessions >= 0))
    if "scroll_rate" in df.columns:
        completeness_checks.append(scroll_rate.notna() & (scroll_rate >= 0))

    total_checks = len(completeness_checks)
    valid_check_counts = sum(check.astype(int) for check in completeness_checks)
    data_completeness = (valid_check_counts / float(total_checks)).round(4)

    # Diagnostic trigger flags (zero target leakage)
    is_visible = components["signal_visible"]
    signal_stale = components["signal_stale"]
    signal_low_ctr = components["signal_low_ctr"]
    signal_position_opportunity = components["signal_position_opportunity"]
    signal_count = components["signal_count"]

    thin_visible_page = (
        word_count.notna()
        & (word_count > 0)
        & (word_count < THIN_CONTENT_MAX_WORDS)
        & impressions.notna()
        & (impressions >= THIN_CONTENT_MIN_IMPRESSIONS)
    )
    ctr_review_candidate = (
        is_visible
        & position.notna()
        & (position <= CTR_REVIEW_MAX_POSITION)
        & ctr.notna()
        & (ctr < CTR_REVIEW_MAX_CTR)
    )
    engagement_review_candidate = (
        sessions.notna()
        & (sessions >= ENGAGEMENT_REVIEW_MIN_SESSIONS)
        & (
            (engagement_rate.notna() & (engagement_rate > 0) & (engagement_rate < ENGAGEMENT_REVIEW_MAX_RATE))
            | (scroll_rate.notna() & (scroll_rate > 0) & (scroll_rate < ENGAGEMENT_REVIEW_MAX_RATE))
        )
    )
    model_decline_risk = model_prob >= MODEL_DECLINE_RISK_THRESHOLD
    visible_model_opportunity = is_visible & (model_prob >= MODEL_OPPORTUNITY_THRESHOLD)
    model_baseline_disagreement = (model_prob - baseline_norm).abs() > DISAGREEMENT_MIN_GAP

    reason_codes_list: list[str] = []
    suggested_actions_list: list[str] = []
    confidence_tiers_list: list[str] = []
    provenance_list: list[str] = []

    for idx in range(len(df)):
        row_visible = bool(is_visible.iloc[idx])
        row_core = bool(has_core_metrics.iloc[idx])
        row_reason = _build_reason_codes_row(
            is_visible=row_visible,
            has_core_metrics=row_core,
            signal_stale=bool(signal_stale.iloc[idx]),
            signal_low_ctr=bool(signal_low_ctr.iloc[idx]),
            signal_position_opportunity=bool(signal_position_opportunity.iloc[idx]),
            thin_visible_page=bool(thin_visible_page.iloc[idx]),
            ctr_review_candidate=bool(ctr_review_candidate.iloc[idx]),
            engagement_review_candidate=bool(engagement_review_candidate.iloc[idx]),
            model_decline_risk=bool(model_decline_risk.iloc[idx]),
            visible_model_opportunity=bool(visible_model_opportunity.iloc[idx]),
            model_baseline_disagreement=bool(model_baseline_disagreement.iloc[idx]),
        )
        row_action = _assign_suggested_action(row_reason, row_visible)
        row_m = float(model_prob.iloc[idx])
        row_b_norm = float(baseline_norm.iloc[idx])
        row_b_raw = float(raw_baseline.iloc[idx]) if bool(has_valid_baseline.iloc[idx]) else float("nan")
        row_comp = float(data_completeness.iloc[idx])
        row_conf = _assign_confidence_tier(
            is_visible=row_visible,
            has_core_metrics=row_core,
            has_valid_scores=bool(has_valid_scores.iloc[idx]),
            completeness=row_comp,
            model_prob=row_m,
            baseline_norm=row_b_norm,
        )
        row_prov = (
            f"baseline={baseline_name}(raw={row_b_raw:.3f},norm={row_b_norm:.3f},"
            f"signals={int(signal_count.iloc[idx])}/3);"
            f"model={model_name}({row_m:.3f});"
            f"blend={mw:.2f}m+{bw:.2f}b;"
            f"completeness={int(valid_check_counts.iloc[idx])}/{total_checks}"
        )

        reason_codes_list.append(row_reason)
        suggested_actions_list.append(row_action)
        confidence_tiers_list.append(row_conf)
        provenance_list.append(row_prov)

    queue = pd.DataFrame(
        {
            "content_id": df["content_id"].astype(str),
            "opportunity_score": opportunity_score,
            "confidence_tier": pd.Series(confidence_tiers_list, index=df.index, dtype="object"),
            "suggested_action": pd.Series(suggested_actions_list, index=df.index, dtype="object"),
            "reason_codes": pd.Series(reason_codes_list, index=df.index, dtype="object"),
            "provenance": pd.Series(provenance_list, index=df.index, dtype="object"),
            # Human-in-the-loop review columns pre-populated as pending / blank
            "human_decision": pd.Series("PENDING", index=df.index, dtype="object"),
            "human_override_action": pd.Series("", index=df.index, dtype="object"),
            "analyst_notes": pd.Series("", index=df.index, dtype="object"),
            # Diagnostic context & tie-break helpers
            "model_score": model_prob.round(4),
            "baseline_score": raw_baseline.round(4),
            "baseline_score_normalized": baseline_norm.round(4),
            "data_completeness": data_completeness,
            "model_baseline_agreement": model_baseline_agreement,
            "impressions_90d": impressions,
            "sessions_90d": sessions,
            "ctr": ctr,
            "avg_position": components["_position"].fillna(0.0),
            "days_since_last_update": update_age,
            "word_count": word_count,
        },
        index=df.index,
    )

    queue = queue.sort_values(
        by=["opportunity_score", "impressions_90d", "sessions_90d", "content_id"],
        ascending=[False, False, False, True],
        na_position="last",
        kind="mergesort",
    ).reset_index(drop=True)
    queue["priority_rank"] = np.arange(1, len(queue) + 1, dtype=int)

    selected_columns = list(CORE_QUEUE_COLUMNS)
    if include_context_columns:
        selected_columns.extend(DIAGNOSTIC_CONTEXT_COLUMNS)
    return queue[selected_columns]
