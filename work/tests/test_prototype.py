"""Unit and integration tests for the content-refresh prototype modules."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

PROTOTYPE_DIR = Path(__file__).resolve().parents[1] / "scripts" / "prototype"
if str(PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_DIR))

import data_pipeline
import hitl_engine
import modeling_eval


def _make_raw_df(n_rows: int = 60, *, seed: int = 7) -> pd.DataFrame:
    """Create a synthetic 44-column DataFrame conforming to ``work/outputs/contract.md``."""
    rng = np.random.default_rng(seed)
    n_clients = 10
    clients = [f"client_{i % n_clients:02d}" for i in range(n_rows)]
    content_ids = [f"content_{i:04d}" for i in range(n_rows)]

    # Alternate declining vs non-declining across clients so every client has both classes.
    trends = ["down" if (i % 2 == 0) else "stable" for i in range(n_rows)]
    impressions_90d = rng.integers(200, 15000, size=n_rows)
    clicks_90d = rng.integers(0, 400, size=n_rows)
    sessions_90d = rng.integers(5, 500, size=n_rows)
    pageviews_90d = sessions_90d + rng.integers(0, 100, size=n_rows)
    users_90d = np.maximum(1, sessions_90d - rng.integers(0, 5, size=n_rows))
    engaged_sessions_90d = np.minimum(sessions_90d, rng.integers(1, 200, size=n_rows))
    ai_sessions_90d = rng.integers(0, 20, size=n_rows)
    scroll_events_90d = rng.integers(0, 300, size=n_rows)

    impressions_last_30d = np.where(
        np.array(trends) == "down",
        (impressions_90d * 0.15).astype(int),
        (impressions_90d * 0.40).astype(int),
    )
    impressions_prev_30d = (impressions_90d * 0.35).astype(int)
    clicks_last_30d = (clicks_90d * 0.30).astype(int)
    clicks_prev_30d = (clicks_90d * 0.35).astype(int)
    sessions_last_30d = (sessions_90d * 0.30).astype(int)
    sessions_prev_30d = (sessions_90d * 0.35).astype(int)
    trend_pct = (
        (impressions_last_30d - impressions_prev_30d)
        / np.maximum(impressions_prev_30d, 1)
        * 100.0
    )

    avg_pos = rng.uniform(2.0, 35.0, size=n_rows).round(1)
    # Inject sentinel avg_position == 0 on deterministic rows
    avg_pos[::6] = 0.0

    word_count = rng.integers(400, 3200, size=n_rows).astype(float)
    # Inject patterned missingness on word_count
    word_count[::5] = np.nan
    char_count = word_count * 6.0

    search_volume = rng.integers(50, 5000, size=n_rows).astype(float)
    search_volume[::7] = np.nan
    competition = np.where(np.isnan(search_volume), np.nan, rng.uniform(0.05, 0.95, size=n_rows))
    cpc = np.where(np.isnan(search_volume), np.nan, rng.uniform(0.1, 8.0, size=n_rows))

    content_age_days = rng.integers(100, 700, size=n_rows)
    days_since_last_update = np.minimum(
        content_age_days,
        np.where(np.array(trends) == "down", rng.integers(180, 450, size=n_rows), rng.integers(20, 300, size=n_rows)),
    )

    ctr = np.round((clicks_90d / np.maximum(impressions_90d, 1)) * 100.0, 2)
    engagement_rate = np.round((engaged_sessions_90d / np.maximum(sessions_90d, 1)) * 100.0, 2)
    scroll_rate = np.round(rng.uniform(10.0, 95.0, size=n_rows), 2)
    ai_traffic_pct = np.round((ai_sessions_90d / np.maximum(sessions_90d, 1)) * 100.0, 2)

    df = pd.DataFrame(
        {
            "content_id": content_ids,
            "client_id": clients,
            "trend_direction": trends,
            "trend_pct": trend_pct,
            "impressions_last_30d": impressions_last_30d,
            "clicks_last_30d": clicks_last_30d,
            "sessions_last_30d": sessions_last_30d,
            "impressions_prev_30d": impressions_prev_30d,
            "clicks_prev_30d": clicks_prev_30d,
            "sessions_prev_30d": sessions_prev_30d,
            "search_volume": search_volume,
            "competition": competition,
            "cpc": cpc,
            "word_count": word_count,
            "char_count": char_count,
            "content_age_days": content_age_days,
            "age_tier_order": rng.integers(2, 6, size=n_rows),
            "days_since_last_update": days_since_last_update,
            "competition_level": [None if np.isnan(v) else "MEDIUM" for v in search_volume],
            "content_type": ["feedly article" if np.isnan(v) else "keyword article" for v in search_volume],
            "main_intent": [None if np.isnan(v) else "informational" for v in search_volume],
            "age_tier": ["181-365"] * n_rows,
            "freshness_tier": ["181+"] * n_rows,
            "word_count_tier": [None if np.isnan(v) else "1000-2000" for v in word_count],
            "char_count_tier": [None if np.isnan(v) else "8000-15000" for v in char_count],
            "provider_used": ["openai"] * n_rows,
            "model_used": ["gpt-4o"] * n_rows,
            "impressions_90d": impressions_90d,
            "clicks_90d": clicks_90d,
            "pageviews_90d": pageviews_90d,
            "sessions_90d": sessions_90d,
            "users_90d": users_90d,
            "engaged_sessions_90d": engaged_sessions_90d,
            "ai_sessions_90d": ai_sessions_90d,
            "scroll_events_90d": scroll_events_90d,
            "days_with_impressions": rng.integers(10, 90, size=n_rows),
            "days_with_sessions": rng.integers(5, 90, size=n_rows),
            "ctr": ctr,
            "avg_position": avg_pos,
            "engagement_rate": engagement_rate,
            "scroll_rate": scroll_rate,
            "ai_traffic_pct": ai_traffic_pct,
            "impression_tier": ["good"] * n_rows,
            "position_tier": ["page_1"] * n_rows,
        }
    )
    assert list(df.columns) == list(data_pipeline.ALL_RAW_CONTRACT_COLUMNS)
    return df


def test_empty_dataframe_handling(tmp_path: Path) -> None:
    empty_df = _make_raw_df(0)
    with pytest.raises(ValueError, match="empty"):
        data_pipeline.validate_raw_schema(empty_df)

    empty_csv = tmp_path / "empty.csv"
    empty_df.to_csv(empty_csv, index=False)
    with pytest.raises(ValueError, match="empty"):
        data_pipeline.load_and_validate(empty_csv)

    empty_scores = hitl_engine.score_baseline(empty_df)
    assert empty_scores.empty

    empty_queue = hitl_engine.build_hitl_queue(empty_df, model_scores=np.array([], dtype=float))
    assert empty_queue.empty
    for col in hitl_engine.CORE_QUEUE_COLUMNS:
        assert col in empty_queue.columns


def test_duplicate_content_id_rejected(tmp_path: Path) -> None:
    raw_df = _make_raw_df(12)
    raw_df.loc[1, "content_id"] = raw_df.loc[0, "content_id"]

    with pytest.raises(ValueError, match="Duplicate `content_id`"):
        data_pipeline.validate_raw_schema(raw_df)

    dup_csv = tmp_path / "dup.csv"
    raw_df.to_csv(dup_csv, index=False)
    with pytest.raises(ValueError, match="Duplicate `content_id`"):
        data_pipeline.load_and_validate(dup_csv)

    with pytest.raises(ValueError, match="duplicate 'content_id'"):
        hitl_engine.build_hitl_queue(raw_df, model_scores=np.full(len(raw_df), 0.5))


def test_avg_position_zero_converted_to_nan_and_flagged(tmp_path: Path) -> None:
    raw_df = _make_raw_df(24)
    csv_path = tmp_path / "raw.csv"
    raw_df.to_csv(csv_path, index=False)

    prepared_df, report = data_pipeline.load_and_validate(csv_path)
    assert report["anomalies"]["avg_position_zero_rows"] > 0

    zero_mask = raw_df["avg_position"] == 0
    pos_mask = raw_df["avg_position"] > 0

    assert prepared_df.loc[zero_mask, "avg_position"].isna().all()
    assert (prepared_df.loc[zero_mask, "is_unranked"] == 1).all()
    assert (prepared_df.loc[zero_mask, "has_position_data"] == 0).all()

    assert prepared_df.loc[pos_mask, "avg_position"].notna().all()
    assert (prepared_df.loc[pos_mask, "is_unranked"] == 0).all()
    assert (prepared_df.loc[pos_mask, "has_position_data"] == 1).all()

    # Word count NaNs must remain NaN before pipeline imputation.
    assert prepared_df["word_count"].isna().any()
    assert (prepared_df.loc[prepared_df["word_count"].isna(), "has_word_count"] == 0).all()

    # Baseline must not treat avg_position == 0 / NaN as rank 0 opportunity.
    components = hitl_engine._extract_ml07_components(prepared_df)
    assert (~components.loc[zero_mask, "signal_position_opportunity"]).all()


def test_zero_identifier_and_target_leakage(tmp_path: Path) -> None:
    raw_df = _make_raw_df(30)
    csv_path = tmp_path / "raw.csv"
    raw_df.to_csv(csv_path, index=False)
    prepared_df, _ = data_pipeline.load_and_validate(csv_path)

    feature_sets = data_pipeline.build_feature_sets(prepared_df)
    forbidden_all = set(
        data_pipeline.IDENTIFIER_COLUMNS
        + data_pipeline.FORBIDDEN_TARGET_DERIVED_COLUMNS
        + data_pipeline.EXCLUDED_METADATA_COLUMNS
        + (data_pipeline.TARGET_COLUMN,)
    )
    tier2_all = set(
        data_pipeline.TIER2_RAW_NUMERIC_COLUMNS
        + data_pipeline.TIER2_RAW_CATEGORICAL_COLUMNS
        + data_pipeline.TIER2_ENGINEERED_NUMERIC_COLUMNS
        + data_pipeline.TIER2_ENGINEERED_FLAG_COLUMNS
    )

    t1_cols = set(feature_sets["tier1"]["feature_columns"])
    t2_cols = set(feature_sets["tier1_plus_tier2"]["feature_columns"])

    assert not t1_cols.intersection(forbidden_all)
    assert not t2_cols.intersection(forbidden_all)
    assert not t1_cols.intersection(tier2_all)

    with pytest.raises(ValueError, match="Identifier"):
        data_pipeline.assert_no_leakage(["content_id", "search_volume"])
    with pytest.raises(ValueError, match="Target-derived"):
        data_pipeline.assert_no_leakage(["trend_pct", "search_volume"])
    with pytest.raises(ValueError, match="Excluded metadata"):
        data_pipeline.assert_no_leakage(["model_used", "search_volume"])
    with pytest.raises(ValueError, match="Tier-2"):
        data_pipeline.assert_no_leakage(["impressions_90d", "search_volume"], allow_tier2=False)


def test_single_source_of_truth_and_nan_safe_false_positives(tmp_path: Path) -> None:
    assert not hasattr(modeling_eval, "prepare_dataset")
    assert not hasattr(modeling_eval, "get_feature_columns")
    assert not hasattr(modeling_eval, "_compute_baseline_scores_for_fold")

    raw_df = _make_raw_df(20)
    # Force top-scoring false-positive row to have NaN word_count and avg_position == 0
    raw_df.loc[1, "trend_direction"] = "stable"
    raw_df.loc[1, "word_count"] = np.nan
    raw_df.loc[1, "avg_position"] = 0.0
    csv_path = tmp_path / "fp.csv"
    raw_df.to_csv(csv_path, index=False)

    prepared_df, _ = data_pipeline.load_and_validate(csv_path)
    y_true = prepared_df[data_pipeline.TARGET_COLUMN].to_numpy(dtype=int)
    oof_scores = np.full(len(prepared_df), 0.1, dtype=float)
    oof_scores[1] = 0.99

    cases = modeling_eval.extract_false_positive_cases(
        prepared_df,
        y_true,
        oof_scores,
        split_name="stratified_group_kfold",
        regime_name="tier1_leak_free",
        model_name="random_forest",
        feature_tier="tier1",
        top_n=3,
    )
    assert cases[0]["content_id"] == raw_df.loc[1, "content_id"]
    assert cases[0]["word_count"] is None
    assert cases[0]["avg_position"] is None
    assert "missing word_count" in cases[0]["why_hard"]
    # Tier-1 diagnosis must NOT reference Tier-2 columns the model never saw.
    assert "90d visibility" not in cases[0]["why_hard"]
    assert "avg_position" not in cases[0]["why_hard"]
    assert "low ctr" not in cases[0]["why_hard"]


def test_deterministic_seed_42_experiments_and_baseline_match(tmp_path: Path) -> None:
    raw_df = _make_raw_df(60)
    csv_path = tmp_path / "exp.csv"
    raw_df.to_csv(csv_path, index=False)
    prepared_df, _ = data_pipeline.load_and_validate(csv_path)
    baseline_scores = hitl_engine.score_baseline(prepared_df)

    res_a = modeling_eval.run_experiments(
        prepared_df,
        baseline_scores=baseline_scores,
        n_splits=5,
        random_state=42,
        k_values=(5, 10, 20),
        verbose=False,
    )
    res_b = modeling_eval.run_experiments(
        prepared_df,
        baseline_scores=baseline_scores,
        n_splits=5,
        random_state=42,
        k_values=(5, 10, 20),
        verbose=False,
    )

    pd.testing.assert_frame_equal(res_a["results_df"], res_b["results_df"])
    pd.testing.assert_frame_equal(res_a["oof_predictions"], res_b["oof_predictions"])

    assert res_a["split_integrity"]["stratified_group_kfold"]["client_overlap_folds"] == 0
    assert res_a["split_integrity"]["stratified_group_kfold"]["oof_exact_once"] is True

    oof_baseline = res_a["oof_predictions"]["stratified_group_kfold__baseline__baseline_rules"].to_numpy()
    np.testing.assert_allclose(oof_baseline, baseline_scores.to_numpy())


def test_required_hitl_queue_columns_and_ranking(tmp_path: Path) -> None:
    raw_df = _make_raw_df(30)
    csv_path = tmp_path / "queue.csv"
    raw_df.to_csv(csv_path, index=False)
    prepared_df, _ = data_pipeline.load_and_validate(csv_path)

    baseline_scores = hitl_engine.score_baseline(prepared_df)
    model_scores = np.linspace(0.1, 0.9, len(prepared_df))
    queue = hitl_engine.build_hitl_queue(
        prepared_df,
        model_scores=model_scores,
        baseline_scores=baseline_scores,
        model_name="tier1_leak_free/random_forest",
    )

    assert len(queue) == len(prepared_df)
    for col in hitl_engine.CORE_QUEUE_COLUMNS:
        assert col in queue.columns
    for col in hitl_engine.DIAGNOSTIC_CONTEXT_COLUMNS:
        assert col in queue.columns

    assert list(queue["priority_rank"]) == list(range(1, len(queue) + 1))
    assert queue["opportunity_score"].is_monotonic_decreasing
    assert set(queue["confidence_tier"]).issubset(set(hitl_engine.VALID_CONFIDENCE_TIERS))
    assert set(queue["suggested_action"]).issubset(set(hitl_engine.VALID_ACTIONS))
    assert (queue["human_decision"] == "PENDING").all()
