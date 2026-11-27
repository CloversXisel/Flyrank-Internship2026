# Data & Module Contract

**Project:** FlyRank Applied Search Intelligence — Content Refresh & HITL Triage Pipeline  
**Input Dataset:** `data/raw/content_refresh_anonymized.csv` (read-only; `30,000` rows × `44` columns, `30,000` unique `content_id`, `32` unique `client_id`)  
**Unit of Analysis (Grain):** One row = one pseudonymized content item (`content_id`) belonging to one pseudonymized client (`client_id`), with static metadata and trailing 90-day / 30-day search & engagement aggregates.  
**Compliance:** Governed by [`DATA_USE.md`](../../DATA_USE.md) and [`requirements.txt`](../../requirements.txt) (`pandas>=2.2`, `numpy>=1.26`, `scikit-learn>=1.4`, `matplotlib>=3.8`, `reportlab>=4.0`, `duckdb>=1.0`, `huggingface_hub>=0.24`). All outputs remain public-safe (pseudonymized IDs and aggregates only; decision-support framing only).

---

## 0. Dataset Audit Summary (Observed from `content_refresh_anonymized.csv`)

- **Shape & Grain:** `30,000` rows × `44` columns; `content_id` is unique across all `30,000` rows (`0` duplicates); `32` unique `client_id` values.
- **Target & Class Balance:**
  - `is_declining_label = (trend_direction == "down")`
  - `trend_direction` distribution: `down`: `16,262` (`54.21%`), `stable`: `5,962` (`19.87%`), `up`: `4,388` (`14.63%`), `new`: `2,236` (`7.45%`), `flat`: `1,152` (`3.84%`).
  - Binary target balance: `1` (`declining`) = `16,262` (`54.21%`), `0` (`non-declining`) = `13,738` (`45.79%`).
- **Critical Gotchas Verified:**
  - **Rate scale:** `ctr`, `engagement_rate`, `scroll_rate`, `ai_traffic_pct`, and `trend_pct` are percentages on a `0–100` scale (`0.76` = `0.76%`). `scroll_rate > 100` occurs on `119` rows and `ai_traffic_pct > 100` occurs on `23` rows due to independent measurement denominators.
  - **Sentinel zero on `avg_position`:** `1,205` rows have `avg_position == 0` (means *"no position data"*, not rank 0).
  - **Window containment:** For all `30,000` rows, `impressions_last_30d + impressions_prev_30d <= impressions_90d` (`0` violations), confirming `*_90d` totals overlap the `last_30d` and `prev_30d` label windows.
  - **Patterned missingness by `content_type`** (`keyword article`: `27,207`, `feedly article`: `2,096`, `comparison article`: `697`):
    - `feedly article` (`2,096` rows) is `100%` missing (`2,096`) on `search_volume`, `competition`, `competition_level`, `cpc`, and `main_intent`.
    - `keyword article` accounts for all `7,699` missing values in `word_count`, `char_count`, `word_count_tier`, and `char_count_tier`.
    - Missingness flags (`has_keyword_data`, `has_word_count`, `has_intent`, `has_scroll_rate`, `has_position_data`) **must** be extracted before numeric imputation so `fillna(0)` does not silently encode `content_type`.

---

## 1. Exact CSV Column Groups (All 44 Columns)

Every column in `data/raw/content_refresh_anonymized.csv` belongs to **exactly one** of the four disjoint groups below (`2 + 8 + 17 + 17 = 44`).

### 1.1 Identifiers (`2` columns)
Pseudonymous keys reserved strictly for deduplication, grouped train/test splitting (`client_holdout`), and joining outputs. **Never** permitted in feature matrices (`X`).

| Column | Pandas Dtype | Missing | Cardinality / Notes |
|---|---|---:|---|
| `content_id` | `object` | `0` | `30,000` unique (`content_` + 12 hex). Row primary key. |
| `client_id` | `object` | `0` | `32` unique (`client_` + 10 hex). Grouping key for `client_holdout` / `GroupKFold`. |

### 1.2 Target-Derived (`forbidden`) (`8` columns)
Columns that define the target, algebraically construct `trend_pct` / `trend_direction`, or expose the 30-day comparison sub-windows (`last_30d` vs `prev_30d`) overlapping the label boundary. **Strictly forbidden** from all Tier-1 and Tier-2 model feature matrices and baseline rules (except `trend_direction` solely to derive `is_declining_label` and for post-hoc evaluation/reporting).

| Column | Pandas Dtype | Missing | Reason Forbidden |
|---|---|---:|---|
| `trend_direction` | `object` | `0` | Direct label source (`is_declining_label = (trend_direction == "down")`). |
| `trend_pct` | `float64` | `3,388` | Exact formula `(impressions_last_30d - impressions_prev_30d) / impressions_prev_30d * 100` thresholded into `trend_direction`. |
| `impressions_last_30d` | `int64` | `0` | Direct numerator input to `trend_pct` and `trend_direction` (days 1–30). |
| `impressions_prev_30d` | `int64` | `0` | Direct denominator input to `trend_pct` and `trend_direction` (days 31–60). |
| `clicks_last_30d` | `int64` | `0` | Co-temporal last-30d outcome metric overlapping the label period (days 1–30). |
| `sessions_last_30d` | `int64` | `0` | Co-temporal last-30d outcome metric overlapping the label period (days 1–30). |
| `clicks_prev_30d` | `int64` | `0` | Comparison-window metric (days 31–60) paired with `clicks_last_30d`. |
| `sessions_prev_30d` | `int64` | `0` | Comparison-window metric (days 31–60) paired with `sessions_last_30d`. |

### 1.3 Tier-1 Leak-Free (`17` columns)
Pre-outcome, intrinsic content metadata, keyword-context estimates, and lifecycle age/freshness properties that do not aggregate traffic from the `last_30d` / `prev_30d` label window.

- **Active Tier-1 Model Features (`15` raw columns: `8` numeric + `7` categorical) + `2` excluded metadata columns:**

| Column | Pandas Dtype | Missing | Sub-role |
|---|---|---:|---|
| `search_volume` | `float64` | `2,468` | Tier-1 Numeric feature (keyword context; missing on all `feedly article` + `372` `keyword article`). |
| `competition` | `float64` | `2,468` | Tier-1 Numeric feature (0–1 keyword competition). |
| `cpc` | `float64` | `2,468` | Tier-1 Numeric feature (target keyword CPC estimate). |
| `word_count` | `float64` | `7,699` | Tier-1 Numeric feature (missing only on `keyword article`). |
| `char_count` | `float64` | `7,699` | Tier-1 Numeric feature (missing alongside `word_count`). |
| `content_age_days` | `int64` | `0` | Tier-1 Numeric feature (days since creation). |
| `age_tier_order` | `int64` | `0` | Tier-1 Numeric ordinal feature (`1–6`). |
| `days_since_last_update` | `int64` | `0` | Tier-1 Numeric feature (days since last content update). |
| `competition_level` | `object` | `2,610` | Tier-1 Categorical feature (`LOW` / `MEDIUM` / `HIGH`). |
| `content_type` | `object` | `0` | Tier-1 Categorical feature (`keyword article` / `feedly article` / `comparison article`). |
| `main_intent` | `object` | `2,374` | Tier-1 Categorical feature (`informational` / `transactional` / `commercial` / `navigational`). |
| `age_tier` | `object` | `0` | Tier-1 Categorical feature (`31-90`, `91-180`, `181-365`, `365+` present in slice). |
| `freshness_tier` | `object` | `0` | Tier-1 Categorical feature (`0-30`, `31-90`, `91-180`, `181+` present in slice). |
| `word_count_tier` | `object` | `7,699` | Tier-1 Categorical feature (`<1000`, `1000-2000`, `2000-3500`, `3500+`). |
| `char_count_tier` | `object` | `7,699` | Tier-1 Categorical feature (`<8000`, `8000-15000`, `15000-25000`, `25000+`). |
| `provider_used` | `object` | `21,438` | Tier-1 Metadata only — **excluded from ML features** per `docs/data-dictionary.md` (`71.5%` missing). |
| `model_used` | `object` | `5,733` | Tier-1 Metadata only — **excluded from ML features** per `docs/data-dictionary.md` (`5,733` blank + `752` `"unknown"`). |

### 1.4 Tier-2 90-day Diagnostic (`17` columns)
Trailing 90-day GSC and GA4 activity totals, derived rates, and volume/position buckets. Because the 90-day window sums across days `1–90` (including the `last_30d` and `prev_30d` label sub-windows), these signals are **NOT strictly pre-outcome**. They are segregated as **Tier-2 90-day Diagnostic** for:
1. HITL triage rules, volume gating, reason codes, and editorial action routing (`hitl_engine.py`), and
2. Controlled diagnostic ablation (`tier1` vs `tier1_plus_tier2` in `modeling_eval.py`).

| Column | Pandas Dtype | Missing | Sub-role / Notes |
|---|---|---:|---|
| `impressions_90d` | `int64` | `0` | Tier-2 Numeric total (`log1p` transformed as `log_impressions_90d`). |
| `clicks_90d` | `int64` | `0` | Tier-2 Numeric total (`log1p` transformed as `log_clicks_90d`). |
| `pageviews_90d` | `int64` | `0` | Tier-2 Numeric total (GA4 pageviews). |
| `sessions_90d` | `int64` | `0` | Tier-2 Numeric total (`log1p` transformed as `log_sessions_90d`). |
| `users_90d` | `int64` | `0` | Tier-2 Numeric total (GA4 users). |
| `engaged_sessions_90d` | `int64` | `0` | Tier-2 Numeric total (GA4 engaged sessions). |
| `ai_sessions_90d` | `int64` | `0` | Tier-2 Numeric total (`log1p` transformed as `log_ai_sessions_90d`). |
| `scroll_events_90d` | `int64` | `0` | Tier-2 Numeric total (GA4 scroll events). |
| `days_with_impressions` | `int64` | `0` | Tier-2 Numeric activity count (`0–90`). |
| `days_with_sessions` | `int64` | `0` | Tier-2 Numeric activity count (`0–90`). |
| `ctr` | `float64` | `0` | Tier-2 Derived rate (`0–100` scale). |
| `avg_position` | `float64` | `0` | Tier-2 Derived rank (`0.0` = no position data on `1,205` rows). |
| `engagement_rate` | `float64` | `0` | Tier-2 Derived rate (`0–100` scale). |
| `scroll_rate` | `float64` | `125` | Tier-2 Derived rate (can exceed `100`; missing when `pageviews_90d == 0`). |
| `ai_traffic_pct` | `float64` | `0` | Tier-2 Derived rate (can exceed `100`). |
| `impression_tier` | `object` | `0` | Tier-2 Categorical bucket (`low`, `moderate`, `good`, `excellent` in slice). |
| `position_tier` | `object` | `0` | Tier-2 Categorical bucket (`top_3`, `page_1`, `striking`, `page_3_5`, `deep`). |

### 1.5 Engineered Columns Produced by `data_pipeline.py`
Derived strictly from Tier-1 / Tier-2 columns (plus the single binary label from `trend_direction`):
- **Target (`1`):** `is_declining_label` (`int64`: `1` if `trend_direction == "down"` else `0`).
- **Tier-1 Leak-Free Engineered (`5`):**
  - `has_keyword_data` (`int64`: `1` if `search_volume` was non-null before imputation)
  - `has_word_count` (`int64`: `1` if `word_count` was non-null before imputation)
  - `has_intent` (`int64`: `1` if `main_intent` was non-null before imputation)
  - `log_search_volume` (`float64`: `np.log1p(search_volume.clip(lower=0))`)
  - `update_lag_ratio` (`float64`: `days_since_last_update / content_age_days.clip(lower=1)`)
- **Tier-2 Diagnostic Engineered (`9`):**
  - `has_position_data` (`int64`: `1` if `avg_position > 0` else `0`)
  - `has_scroll_rate` (`int64`: `1` if `scroll_rate` was non-null before imputation)
  - `has_clicks` (`int64`: `1` if `clicks_90d > 0` else `0`)
  - `has_ai_sessions` (`int64`: `1` if `ai_sessions_90d > 0` else `0`)
  - `measurable_opportunity` (`int64`: `1` if `impressions_90d >= 100` and `sessions_90d > 0` else `0`)
  - `log_impressions_90d`, `log_clicks_90d`, `log_sessions_90d`, `log_ai_sessions_90d` (`float64`: `np.log1p(...)`)

---

## 2. Module Contracts (Function Signatures & Return Types)

All three modules live under `work/src/` (keeping `scripts/` pristine per `GUIDE.md` and `work/README.md`) and use `from __future__ import annotations`, explicit type annotations, and standard types (`pathlib.Path`, `typing`, `numpy`, `pandas`, `scikit-learn`).

### 2.1 `data_pipeline.py`
Responsible for schema validation, missingness audit, patterned missingness flag extraction, leakage-safe column partitioning, and deterministic feature preparation.

```python
from pathlib import Path
from typing import Any, Literal
import pandas as pd

FeatureTier = Literal["tier1", "tier1_plus_tier2"]

def validate_raw_schema(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = (
        "content_id",
        "client_id",
        "impressions_90d",
        "sessions_90d",
        "content_age_days",
        "trend_direction",
    ),
) -> dict[str, Any]:
    """Validate grain, required columns, non-null IDs, and 44-column contract coverage.
    Raises ValueError on missing columns, duplicate content_id, or empty DataFrame.
    Returns an aggregate audit dict (row_count, unique_clients, missing_counts, class_balance)."""

def audit_missingness_by_group(
    df: pd.DataFrame,
    group_col: str = "content_type",
) -> pd.DataFrame:
    """Compute per-column missing counts and missing rates grouped by `group_col`.
    Returns a summary DataFrame indexed by `group_col` (never emits raw rows)."""

def load_raw_dataset(
    input_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load `content_refresh_anonymized.csv` and run `validate_raw_schema`.
    Returns `(raw_df, schema_audit)`."""

def engineer_features(
    df: pd.DataFrame,
    *,
    min_impressions_90d: int = 1,
    min_content_age_days: int = 90,
) -> pd.DataFrame:
    """Apply eligibility filters, deduplicate on `content_id`, extract missingness & sentinel flags
    BEFORE imputation, impute missing numeric/categorical values, create `is_declining_label`,
    and compute Tier-1 and Tier-2 engineered columns. Returns prepared DataFrame."""

def get_feature_columns(
    tier: FeatureTier = "tier1",
    *,
    include_engineered: bool = True,
) -> tuple[list[str], list[str]]:
    """Return `(numeric_columns, categorical_columns)` strictly matching the requested tier.
    Guarantees zero Identifiers and zero Target-Derived (forbidden) columns."""

def run_data_pipeline(
    input_path: Path,
    output_path: Path | None = None,
    metadata_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute load -> audit -> engineer_features -> optional CSV/JSON export.
    Returns `(prepared_df, pipeline_metadata)`."""
```

---

### 2.2 `hitl_engine.py`
Responsible for deterministic baseline diagnostic scoring, interpretable reason codes, editorial action mapping, confidence & human-review routing, capacity-constrained queue generation, and human-reviewer feedback reconciliation.

```python
from pathlib import Path
from typing import Any
import pandas as pd

def compute_diagnostic_scores(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute normalized sub-scores (`visibility_score`, `freshness_risk_score`,
    `position_opportunity_score`, `depth_gap_score`) and `baseline_refresh_score` in [0, 1],
    handling `avg_position == 0` via `has_position_data`. Returns copy with score columns."""

def assign_reason_codes(
    df: pd.DataFrame,
    *,
    model_prob_col: str = "best_model_probability",
) -> pd.Series:
    """Generate pipe-delimited, deduplicated reason codes combining baseline diagnostic rules
    and model-risk triggers (`model_decline_risk`, `visible_model_opportunity`,
    `ctr_review_candidate`, `engagement_review_candidate`, etc.). Returns `pd.Series[str]`."""

def assign_suggested_actions(
    df: pd.DataFrame,
    *,
    reason_col: str = "final_reason_codes",
) -> pd.Series:
    """Map `reason_col` tokens to discrete editorial actions (`expand_and_refresh`,
    `refresh_and_review_ctr`, `refresh_and_review_engagement`, `refresh`, `monitor`).
    Returns `pd.Series[str]`."""

def assign_review_routing(
    df: pd.DataFrame,
    *,
    score_col: str = "final_refresh_score",
    model_prob_col: str = "best_model_probability",
    capacity_k: int = 50,
    high_quantile: float = 0.80,
    medium_quantile: float = 0.50,
) -> pd.DataFrame:
    """Assign `confidence` (`high` / `medium` / `low`), `review_tier`
    (`immediate_human_review` for top `capacity_k` eligible rows, `batch_editorial_review`,
    `automated_monitor`, `insufficient_signal`), and `abstention_reason`.
    Returns copy with routing columns."""

def build_hitl_queue(
    scored_df: pd.DataFrame,
    *,
    model_prob_col: str = "best_model_probability",
    capacity_k: int = 50,
    model_weight: float = 0.70,
    baseline_weight: float = 0.30,
    output_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run diagnostic scoring, blend `final_refresh_score` on [0, 100], assign reason codes,
    suggested actions, review routing, and `final_rank`. Optionally write ranked CSV.
    Returns `(ranked_queue_df, queue_summary)`."""

def apply_human_feedback(
    queue_df: pd.DataFrame,
    feedback_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge reviewer dispositions (`content_id`, `reviewer_decision`, `override_action`,
    `reviewer_notes_code`) onto `queue_df`, compute agreement/override metrics by action and
    confidence tier, and produce an updated queue + audit dict.
    Returns `(reconciled_queue_df, feedback_summary)`."""
```

---

### 2.3 `modeling_eval.py`
Responsible for leakage assertions, client-grouped splits (`client_holdout` and `GroupKFold`), encoding numeric + categorical matrices without cross-split leakage, training & comparing models across `tier1` vs `tier1_plus_tier2` ablation regimes, and exporting aggregate evaluation results.

```python
from pathlib import Path
from typing import Any, Literal, Sequence
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

FeatureTier = Literal["tier1", "tier1_plus_tier2"]

def assert_no_leakage(
    feature_columns: Sequence[str],
    *,
    allow_tier2: bool = False,
) -> None:
    """Verify `feature_columns` contains zero Identifiers, zero Target-Derived (forbidden)
    columns, zero excluded metadata (`provider_used`, `model_used`), and—when
    `allow_tier2=False`—zero Tier-2 90-day Diagnostic columns. Raises ValueError on violation."""

def build_feature_matrix(
    df: pd.DataFrame,
    *,
    feature_tier: FeatureTier = "tier1",
    expected_columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Select tier-appropriate numeric + categorical features, call `assert_no_leakage`,
    one-hot encode categoricals, and align to `expected_columns` when scoring test/holdout
    splits. Returns `(feature_matrix_df, feature_column_names)`."""

def make_client_holdout_split(
    df: pd.DataFrame,
    *,
    target_col: str = "is_declining_label",
    group_col: str = "client_id",
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Create a deterministic client-grouped train/test split (`client_holdout`) ensuring both
    splits contain both target classes; falls back to stratified row split only if `< 5` groups.
    Returns `(train_indices, test_indices, split_strategy)`."""

def build_candidate_models(
    *,
    random_state: int = 42,
) -> dict[str, BaseEstimator]:
    """Instantiate candidate classifiers (`logistic_regression`, `decision_tree`,
    `random_forest`, `hist_gradient_boosting`) with balanced class weights / fixed seeds.
    Returns `{model_name: estimator}`."""

def precision_at_k(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    k: int,
) -> float:
    """Compute fraction of true positives among the top-`k` items ranked descending by `scores`."""

def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.50,
    k_values: tuple[int, ...] = (20, 50, 100),
    prefix: str = "",
) -> dict[str, float]:
    """Compute classification and ranking metrics (`roc_auc`, `average_precision`, `brier_score`,
    `accuracy`, `precision`, `recall`, `f1`, and `precision_at_{k}`). Returns metric dict."""

def evaluate_group_cv(
    df: pd.DataFrame,
    *,
    feature_tier: FeatureTier = "tier1",
    n_splits: int = 5,
    target_col: str = "is_declining_label",
    group_col: str = "client_id",
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Run `GroupKFold` cross-validation across candidate models with split-isolated encoding.
    Returns `{model_name: mean_and_std_metrics}`."""

def extract_feature_importance(
    model: BaseEstimator,
    feature_columns: Sequence[str],
    *,
    limit: int = 25,
) -> list[dict[str, float | str]]:
    """Extract top-`limit` feature importances (coef magnitude for linear pipelines,
    `feature_importances_` for trees, or empty fallback). Returns sorted list of dicts."""

def run_modeling_evaluation(
    prepared_df: pd.DataFrame,
    *,
    baseline_scores: pd.Series | None = None,
    feature_tier: FeatureTier = "tier1_plus_tier2",
    random_state: int = 42,
    results_path: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute client-holdout split, GroupKFold CV, baseline comparison, best-model selection
    by `precision_at_50` (tie-broken by `average_precision`, `roc_auc`), out-of-fold / holdout
    probability scoring, and optional JSON export. Returns `(predictions_df, evaluation_report)`."""
```
