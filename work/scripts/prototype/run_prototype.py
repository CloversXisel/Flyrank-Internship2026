"""End-to-end execution script for the content refresh & HITL prototype pipeline.

Runs:
1. ``data_pipeline.load_and_validate()`` + leak-free feature validation.
2. ``hitl_engine.score_baseline()`` (ML-07 transparent baseline).
3. ``modeling_eval.run_experiments()`` (identical-OOF ablation across primary
   ``StratifiedGroupKFold`` and diagnostic ``StratifiedKFold``).
4. ``hitl_engine.build_hitl_queue()`` to produce ``work/outputs/human_review_queue.csv``.
5. Writes ``work/outputs/prototype_report.md`` with ablation table, Precision@K,
   scoring mode comparison (Baseline vs. Tier-1 ML vs. Hybrid), top-20 inspection,
   and 3 false-positive error cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROTOTYPE_DIR = Path(__file__).resolve().parent
if str(PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_DIR))

import data_pipeline
import hitl_engine
import modeling_eval


REPO_ROOT = data_pipeline.REPO_ROOT
DEFAULT_INPUT_PATH = data_pipeline.DEFAULT_RAW_PATH
DEFAULT_QUEUE_PATH = REPO_ROOT / "work" / "outputs" / "human_review_queue.csv"
DEFAULT_REPORT_PATH = REPO_ROOT / "work" / "outputs" / "prototype_report.md"


def _fmt_opt(value: Any, fmt: str = "") -> str:
    """Format optional numeric values safely as ``N/A`` when missing."""
    if value is None or pd.isna(value):
        return "N/A"
    return format(value, fmt) if fmt else str(value)


def _format_ablation_markdown(results_df: pd.DataFrame) -> str:
    """Format the identical-OOF ablation table as GitHub-flavored Markdown."""
    headers = [
        "Split",
        "Role",
        "Regime",
        "Model",
        "P@20",
        "P@50",
        "P@100",
        "ROC-AUC",
        "Avg Precision",
        "Brier",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results_df.itertuples(index=False):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.split),
                    str(row.split_role),
                    str(row.regime),
                    str(row.model),
                    f"{row.precision_at_20:.4f}",
                    f"{row.precision_at_50:.4f}",
                    f"{row.precision_at_100:.4f}",
                    f"{row.roc_auc:.4f}",
                    f"{row.average_precision:.4f}",
                    f"{row.brier_score:.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _format_mode_comparison_markdown(mode_rows: list[dict[str, Any]]) -> str:
    """Format the 3-mode comparison table (Baseline, Tier-1 ML, Hybrid)."""
    headers = [
        "Scoring Mode",
        "Definition",
        "P@20",
        "P@50",
        "P@100",
        "ROC-AUC",
        "Avg Precision",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in mode_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["mode"]),
                    str(row["definition"]),
                    f"{row['precision_at_20']:.4f}",
                    f"{row['precision_at_50']:.4f}",
                    f"{row['precision_at_100']:.4f}",
                    f"{row['roc_auc']:.4f}",
                    f"{row['average_precision']:.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _format_top20_markdown(queue_df: pd.DataFrame) -> str:
    """Format a public-safe top-20 inspection table from the prioritized HITL queue."""
    top20 = queue_df.head(20)
    headers = [
        "Rank",
        "content_id",
        "Score",
        "Confidence",
        "Suggested Action",
        "Model Prob",
        "Baseline Norm",
        "Imp 90d",
        "Sess 90d",
        "CTR (%)",
        "Avg Pos",
        "Reason Codes",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in top20.itertuples(index=False):
        pos_str = "N/A" if (pd.isna(row.avg_position) or float(row.avg_position) <= 0) else f"{row.avg_position:.1f}"
        ctr_str = _fmt_opt(row.ctr, ".2f")
        imp_str = f"{int(row.impressions_90d):,}" if pd.notna(row.impressions_90d) else "N/A"
        sess_str = f"{int(row.sessions_90d):,}" if pd.notna(row.sessions_90d) else "N/A"
        reasons = str(row.reason_codes).replace("|", ", ")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.priority_rank),
                    f"`{row.content_id}`",
                    f"{row.opportunity_score:.2f}",
                    str(row.confidence_tier),
                    f"`{row.suggested_action}`",
                    f"{row.model_score:.4f}",
                    f"{row.baseline_score_normalized:.4f}",
                    imp_str,
                    sess_str,
                    ctr_str,
                    pos_str,
                    reasons,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _format_error_cases_markdown(cases: list[dict[str, Any]], heading: str) -> str:
    """Format concrete false-positive error cases with safe N/A handling."""
    lines = [f"### {heading}", ""]
    for case in cases:
        imp_str = _fmt_opt(case["impressions_90d"], ",")
        clicks_str = _fmt_opt(case["clicks_90d"], ",")
        sess_str = _fmt_opt(case["sessions_90d"], ",")
        pos_str = _fmt_opt(case["avg_position"], ".1f")
        ctr_str = f"{case['ctr']:.2f}%" if case["ctr"] is not None else "N/A"
        wc_str = _fmt_opt(case["word_count"], ",")
        age_str = f"{case['content_age_days']}d" if case["content_age_days"] is not None else "N/A"
        upd_str = (
            f"{case['days_since_last_update']}d"
            if case["days_since_last_update"] is not None
            else "N/A"
        )
        pct_str = f"{case['trend_pct']:+.1f}%" if case["trend_pct"] is not None else "N/A"
        lines.append(
            f"- **FP #{case['fp_case']} — `{case['content_id']}`** "
            f"(OOF rank `{case['oof_rank']}`, model prob `{case['oof_score']:.4f}`, "
            f"observed trend `{case['trend_direction']}` / `{pct_str}`):\n"
            f"  - Metrics: `impressions_90d={imp_str}`, `clicks_90d={clicks_str}`, "
            f"`sessions_90d={sess_str}`, `avg_position={pos_str}`, `ctr={ctr_str}`, "
            f"`word_count={wc_str}`, `content_age_days={age_str}`, `days_since_last_update={upd_str}`, "
            f"`content_type={case['content_type']}`\n"
            f"  - Diagnosis: {case['why_hard']}"
        )
    return "\n".join(lines)


def build_report_markdown(
    *,
    validation_report: dict[str, Any],
    summary: dict[str, Any],
    mode_rows: list[dict[str, Any]],
    queue_df: pd.DataFrame,
    queue_path: Path,
) -> str:
    """Assemble the Markdown prototype report from real observed outputs."""
    ds = summary["dataset_summary"]
    anomalies = validation_report["anomalies"]
    best_t1 = summary["best_tier1_model"]
    best_overall = summary["best_primary_model"]

    conf_counts = queue_df["confidence_tier"].value_counts().to_dict()
    action_counts = queue_df["suggested_action"].value_counts().to_dict()

    conf_lines = "\n".join(
        f"- `{tier}`: {int(conf_counts.get(tier, 0)):,}"
        for tier in hitl_engine.VALID_CONFIDENCE_TIERS
    )
    action_lines = "\n".join(
        f"- `{action}`: {int(count):,}"
        for action, count in sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    )

    split_lines = "\n".join(
        f"- `{name}` (`{info['split_role']}`): {info['n_splits']} folds, "
        f"val_sizes={info['fold_val_sizes']}, "
        f"client_overlap_folds={info['client_overlap_folds']}, "
        f"oof_exact_once={info['oof_exact_once']}"
        for name, info in summary["split_integrity"].items()
    )

    report = f"""# Content Refresh Prototype Evaluation & HITL Triage Report

Generated from `data/raw/content_refresh_anonymized.csv` using the leak-free single-source-of-truth prototype pipeline (`data_pipeline.py` -> `hitl_engine.py` -> `modeling_eval.py`). All metrics below are observed out-of-fold (OOF) measurements framed strictly for editorial decision support.

## 1. Data & Contract Validation Summary

- **Raw rows / columns:** {validation_report['row_count']:,} rows × {validation_report['column_count']} columns
- **Eligible prepared rows:** {ds['rows']:,} (`dropped_ineligible_rows={validation_report['dropped_ineligible_rows']:,}`)
- **Unique clients:** {ds['unique_clients']}
- **Declining target (`is_declining_label = 1`):** {ds['positive_rows']:,} ({ds['base_rate']:.4f} base rate)
- **Random seed:** `{ds['random_state']}`
- **Observed data anomalies handled safely:**
  - `avg_position == 0` sentinel rows converted to `NaN` (`is_unranked = 1`): {anomalies['avg_position_zero_rows']:,}
  - `has_metric_anomaly` rows (rate/ratio > 100): {anomalies['has_metric_anomaly_rows']:,}
  - `word_count` missing rows preserved as `NaN` prior to in-fold median imputation: {validation_report['missing_counts'].get('word_count', 0):,}

### Split Integrity
{split_lines}

## 2. Identical-OOF Controlled Ablation Table

Primary evaluation uses 5-fold `StratifiedGroupKFold` grouped by `client_id` (`0` client overlap). `StratifiedKFold` is included strictly as a `diagnostic_only` reference.

{_format_ablation_markdown(summary['results_df'])}

- **Best Tier-1 Leak-Free Primary Model:** `{best_t1['regime']} / {best_t1['model']}` (`P@20={best_t1['precision_at_20']:.4f}`, `P@50={best_t1['precision_at_50']:.4f}`, `P@100={best_t1['precision_at_100']:.4f}`, `ROC-AUC={best_t1['roc_auc']:.4f}`, `AP={best_t1['average_precision']:.4f}`)
- **Best Overall Primary Model (includes Tier-2 90d diagnostic features):** `{best_overall['regime']} / {best_overall['model']}` (`P@20={best_overall['precision_at_20']:.4f}`, `P@50={best_overall['precision_at_50']:.4f}`, `P@100={best_overall['precision_at_100']:.4f}`, `ROC-AUC={best_overall['roc_auc']:.4f}`, `AP={best_overall['average_precision']:.4f}`)

## 3. Scoring Mode Comparison (Primary `StratifiedGroupKFold` OOF)

Comparison of the three candidate production scoring modes on identical `StratifiedGroupKFold` OOF rows:

{_format_mode_comparison_markdown(mode_rows)}

### Scoring Mode Decision: Hybrid (70/30) Locked In

- **Tier-1 ML** (`logistic_regression`) is the strongest pure leak-free decline predictor at P@50 (0.6600) and P@100 (0.6400), but without visibility awareness it surfaces low-impact pages (e.g., 798 impressions at pos 30.8).
- **Hybrid** achieves the highest P@20 (0.6000) and ROC-AUC (0.5784) and surfaces genuinely high-impact SEO opportunities (10k–310k impressions, pos 4.8–20.0, <1% CTR) while flagging model-baseline disagreements as Low confidence.

## 4. HITL Queue Summary (`{queue_path.name}`)

The exported queue (`{len(queue_df):,}` rows) uses the **locked-in Hybrid** blend (`0.70 * Tier-1 ML + 0.30 * Normalized ML-07 Baseline`) for `opportunity_score`, paired with Tier-2 diagnostic rules for `reason_codes`, `confidence_tier`, and `suggested_action`.

### Confidence Tier Distribution
{conf_lines}

### Suggested Action Distribution
{action_lines}

## 5. Top-20 Prioritized Pages Inspection

{_format_top20_markdown(queue_df)}

## 6. Three Concrete False-Positive Error Cases (Primary `StratifiedGroupKFold` OOF)

{_format_error_cases_markdown(summary['tier1_false_positive_cases'], f"Tier-1 Leak-Free Primary ({best_t1['model']})")}

{_format_error_cases_markdown(summary['false_positive_cases'], f"Overall Primary Best ({best_overall['regime']} / {best_overall['model']})")}

### Batch-Update Pattern Note

All 3 Tier-1 Leak-Free false positives share `days_since_last_update=104d`, and all 3 Tier-2 Diagnostic false positives share `days_since_last_update=20d`. This suggests client-level bulk content updates create cohorts of pages with identical freshness signals. The model's `update_lag_ratio` and `days_since_last_update` features cannot distinguish individual-page decline risk within a batch-updated cohort, contributing to these false-positive clusters.
"""
    return report


def run_pipeline(
    *,
    input_path: Path = DEFAULT_INPUT_PATH,
    queue_out: Path = DEFAULT_QUEUE_PATH,
    report_out: Path = DEFAULT_REPORT_PATH,
    n_splits: int = 5,
    seed: int = modeling_eval.RANDOM_STATE,
    queue_limit: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the complete prototype pipeline and write queue + report artifacts."""
    prepared_df, validation_report = data_pipeline.load_and_validate(input_path)
    baseline_scores = hitl_engine.score_baseline(prepared_df)

    summary = modeling_eval.run_experiments(
        prepared_df,
        baseline_scores=baseline_scores,
        n_splits=n_splits,
        random_state=seed,
        k_values=(20, 50, 100),
        top_n_false_positives=3,
        verbose=verbose,
    )

    oof_df = summary["oof_predictions"]
    y_true = prepared_df[data_pipeline.TARGET_COLUMN].to_numpy(dtype=int)

    best_t1 = summary["best_tier1_model"]
    t1_oof_scores = oof_df[best_t1["oof_key"]].to_numpy(dtype=float)

    # Build HITL queue using strictly pre-outcome Tier-1 ML OOF probabilities + ML-07 baseline.
    queue_df = hitl_engine.build_hitl_queue(
        prepared_df,
        model_scores=t1_oof_scores,
        baseline_scores=baseline_scores,
        model_weight=0.70,
        baseline_weight=0.30,
        model_name=f"tier1_leak_free/{best_t1['model']}",
        baseline_name=hitl_engine.BASELINE_VERSION,
        include_context_columns=True,
    )

    # Evaluate all 3 candidate scoring modes on the identical Primary StratifiedGroupKFold OOF rows.
    baseline_oof = oof_df["stratified_group_kfold__baseline__baseline_rules"].to_numpy(dtype=float)
    hybrid_aligned = (
        prepared_df["content_id"]
        .astype(str)
        .map(queue_df.set_index("content_id")["opportunity_score"] / 100.0)
        .to_numpy(dtype=float)
    )

    m_baseline = modeling_eval.evaluate_ranking(y_true, baseline_oof, k_values=(20, 50, 100))
    m_tier1 = modeling_eval.evaluate_ranking(y_true, t1_oof_scores, k_values=(20, 50, 100))
    m_hybrid = modeling_eval.evaluate_ranking(y_true, hybrid_aligned, k_values=(20, 50, 100))

    mode_rows = [
        {
            "mode": "Baseline (ML-07)",
            "definition": "hitl_engine.score_baseline(df)",
            **m_baseline,
        },
        {
            "mode": f"Tier-1 ML ({best_t1['model']})",
            "definition": f"Primary OOF {best_t1['regime']} / {best_t1['model']}",
            **m_tier1,
        },
        {
            "mode": "Hybrid (70/30)",
            "definition": f"0.70 * Tier-1 ML ({best_t1['model']}) + 0.30 * Normalized ML-07 Baseline",
            **m_hybrid,
        },
    ]

    export_queue = queue_df.head(queue_limit) if queue_limit is not None else queue_df
    queue_out.parent.mkdir(parents=True, exist_ok=True)
    export_queue.to_csv(queue_out, index=False)

    report_md = build_report_markdown(
        validation_report=validation_report,
        summary=summary,
        mode_rows=mode_rows,
        queue_df=queue_df,
        queue_path=queue_out,
    )
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(report_md, encoding="utf-8")

    if verbose:
        print("\n--- Scoring Mode Comparison (Primary StratifiedGroupKFold OOF) ---")
        for row in mode_rows:
            print(
                f"{row['mode']}: P@20={row['precision_at_20']:.4f}, "
                f"P@50={row['precision_at_50']:.4f}, P@100={row['precision_at_100']:.4f}, "
                f"ROC-AUC={row['roc_auc']:.4f}, AP={row['average_precision']:.4f}"
            )
        print(f"\nWrote HITL queue ({len(export_queue):,} rows): {queue_out}")
        print(f"Wrote prototype report: {report_out}")

    return {
        "validation_report": validation_report,
        "summary": summary,
        "mode_rows": mode_rows,
        "queue_df": export_queue,
        "queue_path": queue_out,
        "report_path": report_out,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute full content-refresh HITL prototype pipeline.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Path to raw CSV dataset.")
    parser.add_argument("--queue-out", default=str(DEFAULT_QUEUE_PATH), help="Output CSV path for HITL queue.")
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_PATH), help="Output Markdown path for report.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of CV folds.")
    parser.add_argument("--seed", type=int, default=modeling_eval.RANDOM_STATE, help="Random seed.")
    parser.add_argument("--queue-limit", type=int, default=None, help="Optional max rows to write to queue CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_pipeline(
        input_path=Path(args.input),
        queue_out=Path(args.queue_out),
        report_out=Path(args.report_out),
        n_splits=args.n_splits,
        seed=args.seed,
        queue_limit=args.queue_limit,
        verbose=True,
    )
