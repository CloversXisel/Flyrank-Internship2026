"""Prototype leak-free data loading, validation, feature-set partitioning, and preprocessing.

Implements the contract defined in ``work/outputs/contract.md`` for
``data/raw/content_refresh_anonymized.csv``:
- Keeps ``content_id`` and ``client_id`` strictly as metadata (never in model ``X``).
- Excludes ``provider_used``, ``model_used``, and all target-derived/30d-window columns.
- Converts sentinel ``avg_position == 0`` to ``NaN`` and adds ``is_unranked`` (plus ``has_position_data``).
- Flags cross-system ratios > 100 in ``has_metric_anomaly``.
- Extracts missingness flags for ``word_count`` and keyword fields before any imputation.
- Fits median imputation and scaling strictly inside ``sklearn`` Pipelines (no pre-split imputation).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FeatureTier = Literal["tier1", "tier1_plus_tier2"]

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "content_refresh_anonymized.csv"

TARGET_COLUMN = "is_declining_label"

# ---------------------------------------------------------------------------
# Exact 44-column contract groups (2 + 8 + 17 + 17 = 44)
# ---------------------------------------------------------------------------

IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "content_id",
    "client_id",
)

FORBIDDEN_TARGET_DERIVED_COLUMNS: tuple[str, ...] = (
    "trend_direction",
    "trend_pct",
    "impressions_last_30d",
    "clicks_last_30d",
    "sessions_last_30d",
    "impressions_prev_30d",
    "clicks_prev_30d",
    "sessions_prev_30d",
)

EXCLUDED_METADATA_COLUMNS: tuple[str, ...] = (
    "provider_used",
    "model_used",
)

TIER1_RAW_NUMERIC_COLUMNS: tuple[str, ...] = (
    "search_volume",
    "competition",
    "cpc",
    "word_count",
    "char_count",
    "content_age_days",
    "age_tier_order",
    "days_since_last_update",
)

TIER1_RAW_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "competition_level",
    "content_type",
    "main_intent",
    "age_tier",
    "freshness_tier",
    "word_count_tier",
    "char_count_tier",
)

TIER2_RAW_NUMERIC_COLUMNS: tuple[str, ...] = (
    "impressions_90d",
    "clicks_90d",
    "pageviews_90d",
    "sessions_90d",
    "users_90d",
    "engaged_sessions_90d",
    "ai_sessions_90d",
    "scroll_events_90d",
    "days_with_impressions",
    "days_with_sessions",
    "ctr",
    "avg_position",
    "engagement_rate",
    "scroll_rate",
    "ai_traffic_pct",
)

TIER2_RAW_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "impression_tier",
    "position_tier",
)

ALL_RAW_CONTRACT_COLUMNS: tuple[str, ...] = (
    IDENTIFIER_COLUMNS
    + FORBIDDEN_TARGET_DERIVED_COLUMNS
    + TIER1_RAW_NUMERIC_COLUMNS
    + TIER1_RAW_CATEGORICAL_COLUMNS
    + EXCLUDED_METADATA_COLUMNS
    + TIER2_RAW_NUMERIC_COLUMNS
    + TIER2_RAW_CATEGORICAL_COLUMNS
)

ALL_RAW_NUMERIC_COLUMNS: tuple[str, ...] = (
    TIER1_RAW_NUMERIC_COLUMNS
    + TIER2_RAW_NUMERIC_COLUMNS
    + (
        "trend_pct",
        "impressions_last_30d",
        "clicks_last_30d",
        "sessions_last_30d",
        "impressions_prev_30d",
        "clicks_prev_30d",
        "sessions_prev_30d",
    )
)

ALL_RAW_CATEGORICAL_COLUMNS: tuple[str, ...] = (
    TIER1_RAW_CATEGORICAL_COLUMNS
    + EXCLUDED_METADATA_COLUMNS
    + TIER2_RAW_CATEGORICAL_COLUMNS
    + ("trend_direction",)
)

# Engineered feature groups
TIER1_ENGINEERED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "log_search_volume",
    "update_lag_ratio",
)

TIER1_ENGINEERED_FLAG_COLUMNS: tuple[str, ...] = (
    "has_word_count",
    "has_keyword_data",
    "has_competition_level",
    "has_intent",
)

TIER2_ENGINEERED_NUMERIC_COLUMNS: tuple[str, ...] = (
    "log_impressions_90d",
    "log_clicks_90d",
    "log_sessions_90d",
    "log_ai_sessions_90d",
)

TIER2_ENGINEERED_FLAG_COLUMNS: tuple[str, ...] = (
    "is_unranked",
    "has_position_data",
    "has_metric_anomaly",
    "has_scroll_rate",
    "has_clicks",
    "has_ai_sessions",
    "measurable_opportunity",
)

RATE_RATIO_COLUMNS: tuple[str, ...] = (
    "ctr",
    "engagement_rate",
    "scroll_rate",
    "ai_traffic_pct",
)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "content_id",
    "client_id",
    "impressions_90d",
    "sessions_90d",
    "content_age_days",
    "trend_direction",
)


def _clean_categorical_series(series: pd.Series) -> pd.Series:
    """Normalize blank/nan-like categorical strings to true ``np.nan``."""
    cleaned = series.where(series.notna(), np.nan)
    non_null = cleaned.dropna().astype(str).str.strip()
    empty_mask = non_null.isin(["", "nan", "NaN", "None", "null"])
    result = pd.Series(np.nan, index=series.index, dtype="object")
    valid_idx = non_null.index[~empty_mask]
    result.loc[valid_idx] = non_null.loc[valid_idx]
    return result


def validate_raw_schema(
    df: pd.DataFrame,
    required_columns: Sequence[str] = REQUIRED_COLUMNS,
) -> dict[str, Any]:
    """Validate grain, required columns, non-null IDs, and 44-column contract coverage."""
    if df.empty:
        raise ValueError("Input dataset is empty.")

    missing_required = [col for col in required_columns if col not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    missing_contract = [col for col in ALL_RAW_CONTRACT_COLUMNS if col not in df.columns]
    if missing_contract:
        raise ValueError(f"Dataset violates 44-column contract; missing: {missing_contract}")

    if df["content_id"].isna().any():
        raise ValueError("Identifier column `content_id` contains null values.")
    if df["client_id"].isna().any():
        raise ValueError("Identifier column `client_id` contains null values.")
    if df["content_id"].duplicated().any():
        dup_count = int(df["content_id"].duplicated().sum())
        raise ValueError(f"Duplicate `content_id` values found: {dup_count}")

    trend_counts = df["trend_direction"].astype(str).str.strip().str.lower().value_counts().to_dict()
    declining_count = int(trend_counts.get("down", 0))
    row_count = int(len(df))

    return {
        "row_count": row_count,
        "column_count": int(df.shape[1]),
        "unique_content_ids": int(df["content_id"].nunique()),
        "unique_clients": int(df["client_id"].nunique()),
        "extra_columns": [col for col in df.columns if col not in ALL_RAW_CONTRACT_COLUMNS],
        "missing_counts": {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0},
        "trend_direction_counts": {str(k): int(v) for k, v in trend_counts.items()},
        "declining_count": declining_count,
        "declining_rate": float(declining_count / row_count) if row_count else 0.0,
    }


def _collect_anomaly_summary(raw_df: pd.DataFrame, prepared_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize observed data anomalies without exposing row-level or client-level records."""
    avg_pos_raw = pd.to_numeric(raw_df["avg_position"], errors="coerce")
    unranked_mask = avg_pos_raw == 0
    unranked_tier_counts = (
        raw_df.loc[unranked_mask, "position_tier"].astype(str).value_counts().to_dict()
    )

    scroll_rate = pd.to_numeric(raw_df["scroll_rate"], errors="coerce")
    ai_traffic_pct = pd.to_numeric(raw_df["ai_traffic_pct"], errors="coerce")
    ctr = pd.to_numeric(raw_df["ctr"], errors="coerce")
    engagement_rate = pd.to_numeric(raw_df["engagement_rate"], errors="coerce")
    pageviews = pd.to_numeric(raw_df["pageviews_90d"], errors="coerce")
    scroll_events = pd.to_numeric(raw_df["scroll_events_90d"], errors="coerce")
    sessions = pd.to_numeric(raw_df["sessions_90d"], errors="coerce")
    users = pd.to_numeric(raw_df["users_90d"], errors="coerce")
    clicks = pd.to_numeric(raw_df["clicks_90d"], errors="coerce")
    search_vol = pd.to_numeric(raw_df["search_volume"], errors="coerce")

    return {
        "avg_position_zero_rows": int(unranked_mask.sum()),
        "avg_position_zero_position_tier_counts": {
            str(k): int(v) for k, v in unranked_tier_counts.items()
        },
        "avg_position_zero_with_clicks_rows": int((unranked_mask & (clicks > 0)).sum()),
        "scroll_rate_gt_100_rows": int((scroll_rate > 100).sum()),
        "ai_traffic_pct_gt_100_rows": int((ai_traffic_pct > 100).sum()),
        "ctr_gt_100_rows": int((ctr > 100).sum()),
        "engagement_rate_gt_100_rows": int((engagement_rate > 100).sum()),
        "has_metric_anomaly_rows": int(prepared_df["has_metric_anomaly"].sum()),
        "scroll_rate_missing_with_zero_pageviews_and_positive_scrolls": int(
            (scroll_rate.isna() & (pageviews == 0) & (scroll_events > 0)).sum()
        ),
        "sessions_gt_pageviews_rows": int((sessions > pageviews).sum()),
        "users_gt_sessions_rows": int((users > sessions).sum()),
        "competition_present_level_missing_rows": int(
            (raw_df["competition"].notna() & raw_df["competition_level"].isna()).sum()
        ),
        "search_volume_present_intent_missing_rows": int(
            (raw_df["search_volume"].notna() & raw_df["main_intent"].isna()).sum()
        ),
        "search_volume_missing_intent_present_rows": int(
            (raw_df["search_volume"].isna() & raw_df["main_intent"].notna()).sum()
        ),
        "search_volume_zero_non_null_rows": int((search_vol == 0).sum()),
        "model_used_literal_unknown_rows": int(
            (raw_df["model_used"].astype(str).str.strip().str.lower() == "unknown").sum()
        ),
    }


def audit_missingness_by_group(
    df: pd.DataFrame,
    group_col: str = "content_type",
) -> pd.DataFrame:
    """Compute per-column missing counts and rates grouped by ``group_col`` (aggregates only)."""
    if group_col not in df.columns:
        raise ValueError(f"Grouping column `{group_col}` not found in DataFrame.")
    group_sizes = df.groupby(group_col, dropna=False).size().rename("row_count")
    missing_counts = df.isna().groupby(df[group_col]).sum()
    missing_rates = missing_counts.div(group_sizes, axis=0).add_suffix("_missing_rate")
    summary = pd.concat([group_sizes, missing_counts, missing_rates], axis=1)
    return summary


def load_and_validate(
    input_path: Path | str = DEFAULT_RAW_PATH,
    *,
    min_impressions_90d: int = 1,
    min_content_age_days: int = 90,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw CSV, validate against ``contract.md``, extract flags/transforms, and preserve NaNs.

    Numeric and categorical missing values are intentionally preserved as ``NaN`` (not pre-filled)
    so ``SimpleImputer`` inside ``sklearn`` Pipelines fits strictly on training splits.
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")

    raw_df = pd.read_csv(path)
    schema_audit = validate_raw_schema(raw_df)

    df = raw_df.copy()

    # Coerce numeric and categorical dtypes without filling missing values.
    for col in ALL_RAW_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    for col in ALL_RAW_CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = _clean_categorical_series(df[col])

    # Apply contract eligibility filter and deduplicate by content_id.
    eligible_mask = (
        (df["impressions_90d"] >= min_impressions_90d)
        & (df["content_age_days"] >= min_content_age_days)
    )
    dropped_ineligible = int((~eligible_mask).sum())
    df = df.loc[eligible_mask].drop_duplicates(subset=["content_id"]).reset_index(drop=True)

    # 1. Extract missingness flags BEFORE any imputation.
    df["has_word_count"] = df["word_count"].notna().astype("int64")
    df["has_keyword_data"] = (
        df["search_volume"].notna() & df["competition"].notna() & df["cpc"].notna()
    ).astype("int64")
    df["has_competition_level"] = df["competition_level"].notna().astype("int64")
    df["has_intent"] = df["main_intent"].notna().astype("int64")
    df["has_scroll_rate"] = df["scroll_rate"].notna().astype("int64")

    # 2. Convert avg_position == 0 sentinel to NaN after setting ranking flags.
    raw_avg_position = df["avg_position"]
    df["is_unranked"] = (raw_avg_position == 0).fillna(False).astype("int64")
    df["has_position_data"] = (raw_avg_position > 0).fillna(False).astype("int64")
    df["avg_position"] = raw_avg_position.mask(raw_avg_position == 0, np.nan)

    # 3. Flag cross-system ratios > 100 (scroll_rate, ai_traffic_pct, ctr, engagement_rate).
    anomaly_mask = pd.Series(False, index=df.index)
    for ratio_col in RATE_RATIO_COLUMNS:
        if ratio_col in df.columns:
            anomaly_mask = anomaly_mask | (df[ratio_col] > 100).fillna(False)
    df["has_metric_anomaly"] = anomaly_mask.astype("int64")

    # 4. Target & leak-safe engineered numeric/flag features (preserving NaNs for Pipeline imputation).
    df[TARGET_COLUMN] = (
        df["trend_direction"].astype(str).str.strip().str.lower().eq("down").astype("int64")
    )

    df["log_search_volume"] = np.where(
        df["search_volume"].notna(),
        np.log1p(df["search_volume"].clip(lower=0)),
        np.nan,
    )
    df["update_lag_ratio"] = df["days_since_last_update"] / df["content_age_days"].clip(lower=1)

    df["log_impressions_90d"] = np.log1p(df["impressions_90d"].clip(lower=0))
    df["log_clicks_90d"] = np.log1p(df["clicks_90d"].clip(lower=0))
    df["log_sessions_90d"] = np.log1p(df["sessions_90d"].clip(lower=0))
    df["log_ai_sessions_90d"] = np.log1p(df["ai_sessions_90d"].clip(lower=0))
    df["has_clicks"] = (df["clicks_90d"] > 0).fillna(False).astype("int64")
    df["has_ai_sessions"] = (df["ai_sessions_90d"] > 0).fillna(False).astype("int64")
    df["measurable_opportunity"] = (
        (df["impressions_90d"] >= 100) & (df["sessions_90d"] > 0)
    ).fillna(False).astype("int64")

    anomaly_summary = _collect_anomaly_summary(raw_df, df)
    validation_report: dict[str, Any] = {
        **schema_audit,
        "prepared_row_count": int(len(df)),
        "dropped_ineligible_rows": dropped_ineligible,
        "anomalies": anomaly_summary,
    }
    return df, validation_report


def get_feature_columns(
    tier: FeatureTier = "tier1",
    *,
    include_engineered: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(numeric_columns, categorical_columns, binary_flag_columns)`` for ``tier``."""
    if tier not in ("tier1", "tier1_plus_tier2"):
        raise ValueError(f"Unsupported feature tier: {tier!r}")

    numeric_cols = list(TIER1_RAW_NUMERIC_COLUMNS)
    categorical_cols = list(TIER1_RAW_CATEGORICAL_COLUMNS)
    binary_cols: list[str] = []

    if include_engineered:
        numeric_cols.extend(TIER1_ENGINEERED_NUMERIC_COLUMNS)
        binary_cols.extend(TIER1_ENGINEERED_FLAG_COLUMNS)

    if tier == "tier1_plus_tier2":
        numeric_cols.extend(TIER2_RAW_NUMERIC_COLUMNS)
        categorical_cols.extend(TIER2_RAW_CATEGORICAL_COLUMNS)
        if include_engineered:
            numeric_cols.extend(TIER2_ENGINEERED_NUMERIC_COLUMNS)
            binary_cols.extend(TIER2_ENGINEERED_FLAG_COLUMNS)

    return numeric_cols, categorical_cols, binary_cols


def assert_no_leakage(
    feature_columns: Sequence[str],
    *,
    allow_tier2: bool = False,
) -> None:
    """Verify ``feature_columns`` contains zero identifiers, forbidden target columns, or leaked metadata."""
    col_set = set(feature_columns)

    leaked_ids = sorted(col_set.intersection(IDENTIFIER_COLUMNS))
    if leaked_ids:
        raise ValueError(f"Identifier columns leaked into features: {leaked_ids}")

    leaked_target = sorted(
        col_set.intersection(FORBIDDEN_TARGET_DERIVED_COLUMNS + (TARGET_COLUMN,))
    )
    if leaked_target:
        raise ValueError(f"Target-derived (forbidden) columns leaked into features: {leaked_target}")

    leaked_metadata = sorted(col_set.intersection(EXCLUDED_METADATA_COLUMNS))
    if leaked_metadata:
        raise ValueError(f"Excluded metadata columns leaked into features: {leaked_metadata}")

    if not allow_tier2:
        tier2_all = (
            TIER2_RAW_NUMERIC_COLUMNS
            + TIER2_RAW_CATEGORICAL_COLUMNS
            + TIER2_ENGINEERED_NUMERIC_COLUMNS
            + TIER2_ENGINEERED_FLAG_COLUMNS
        )
        leaked_tier2 = sorted(col_set.intersection(tier2_all))
        if leaked_tier2:
            raise ValueError(f"Tier-2 diagnostic columns leaked into Tier-1 features: {leaked_tier2}")


def _extract_tier_bundle(
    df: pd.DataFrame,
    *,
    tier: FeatureTier,
    include_engineered: bool,
) -> dict[str, Any]:
    """Slice validated feature columns for a single tier and verify leakage invariants."""
    numeric_cols, categorical_cols, binary_cols = get_feature_columns(
        tier,
        include_engineered=include_engineered,
    )
    all_cols = numeric_cols + categorical_cols + binary_cols
    missing_cols = [col for col in all_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame is missing expected {tier} feature columns: {missing_cols}")

    assert_no_leakage(all_cols, allow_tier2=(tier == "tier1_plus_tier2"))

    return {
        "X": df[all_cols].copy(),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "binary_features": binary_cols,
        "feature_columns": all_cols,
    }


def build_feature_sets(
    df: pd.DataFrame,
    *,
    target_col: str = TARGET_COLUMN,
    include_engineered: bool = True,
) -> dict[str, Any]:
    """Partition prepared DataFrame into metadata, target, and leak-checked Tier-1 / Tier-1+2 feature sets.

    ``content_id`` and ``client_id`` are returned strictly in ``metadata`` (and ``groups``) and
    never appear in ``tier1["X"]`` or ``tier1_plus_tier2["X"]``.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column `{target_col}` not found in DataFrame.")
    for id_col in IDENTIFIER_COLUMNS:
        if id_col not in df.columns:
            raise ValueError(f"Identifier column `{id_col}` not found in DataFrame.")

    metadata_cols = list(IDENTIFIER_COLUMNS) + [
        col for col in EXCLUDED_METADATA_COLUMNS if col in df.columns
    ]

    return {
        "tier1": _extract_tier_bundle(df, tier="tier1", include_engineered=include_engineered),
        "tier1_plus_tier2": _extract_tier_bundle(
            df, tier="tier1_plus_tier2", include_engineered=include_engineered
        ),
        "y": df[target_col].astype("int64").copy(),
        "metadata": df[metadata_cols].copy(),
        "groups": df["client_id"].copy(),
        "excluded_columns": {
            "identifiers": list(IDENTIFIER_COLUMNS),
            "forbidden_target_derived": list(FORBIDDEN_TARGET_DERIVED_COLUMNS) + [target_col],
            "excluded_metadata": list(EXCLUDED_METADATA_COLUMNS),
        },
    }


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    binary_features: Sequence[str] | None = None,
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ``ColumnTransformer`` with median imputation + scaling inside ``Pipeline``s.

    Because imputation and scaling happen inside ``sklearn.pipeline.Pipeline``, fitting on a
    training fold never leaks test-fold medians, scalers, or category vocabularies.
    """
    num_cols = list(numeric_features)
    cat_cols = list(categorical_features)
    bin_cols = list(binary_features) if binary_features is not None else []

    assert_no_leakage(num_cols + cat_cols + bin_cols, allow_tier2=True)

    numeric_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("numeric", numeric_pipeline, num_cols))
    if cat_cols:
        transformers.append(("categorical", categorical_pipeline, cat_cols))
    if bin_cols:
        binary_pipeline = Pipeline(
            steps=[("imputer", SimpleImputer(strategy="constant", fill_value=0))]
        )
        transformers.append(("binary", binary_pipeline, bin_cols))

    if not transformers:
        raise ValueError("At least one numeric, categorical, or binary feature must be provided.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    prepared_df, report = load_and_validate()
    feature_sets = build_feature_sets(prepared_df)
    pre_t1 = build_preprocessor(
        feature_sets["tier1"]["numeric_features"],
        feature_sets["tier1"]["categorical_features"],
        feature_sets["tier1"]["binary_features"],
    )
    pre_t2 = build_preprocessor(
        feature_sets["tier1_plus_tier2"]["numeric_features"],
        feature_sets["tier1_plus_tier2"]["categorical_features"],
        feature_sets["tier1_plus_tier2"]["binary_features"],
    )
    print(f"Validated rows: {report['prepared_row_count']:,} | Clients: {report['unique_clients']}")
    print(f"Tier-1 raw feature columns: {len(feature_sets['tier1']['feature_columns'])}")
    print(f"Tier-1+2 raw feature columns: {len(feature_sets['tier1_plus_tier2']['feature_columns'])}")
    print("Preprocessors constructed:", type(pre_t1).__name__, type(pre_t2).__name__)
