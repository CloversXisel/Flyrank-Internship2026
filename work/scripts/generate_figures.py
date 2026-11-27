"""Generate publication-ready figures in work/outputs/ (and mirror to work/figures/).

Produces:
- work/outputs/scoring_mode_comparison.png
- work/outputs/hitl_queue_mix.png
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl_"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOTYPE_DIR = REPO_ROOT / "work" / "scripts" / "prototype"
if str(PROTOTYPE_DIR) not in sys.path:
    sys.path.insert(0, str(PROTOTYPE_DIR))

import data_pipeline
import hitl_engine
import modeling_eval


ACTION_TITLE_MAP: dict[str, str] = {
    "expand_and_refresh": "Expand and Refresh",
    "refresh_and_review_engagement": "Refresh and Review Engagement",
    "refresh_and_review_ctr": "Refresh and Review CTR",
    "refresh": "Refresh",
    "monitor": "Monitor",
}


def compute_scoring_mode_metrics() -> tuple[dict[str, dict[str, float]], float]:
    """Run identical-OOF evaluation for Baseline, Tier-1 ML, and Hybrid (70/30)."""
    prepared_df, _ = data_pipeline.load_and_validate()
    baseline_scores = hitl_engine.score_baseline(prepared_df)
    summary = modeling_eval.run_experiments(
        prepared_df,
        baseline_scores=baseline_scores,
        n_splits=5,
        random_state=42,
        k_values=(20, 50, 100),
        top_n_false_positives=3,
        verbose=False,
    )

    oof_df = summary["oof_predictions"]
    y_true = prepared_df[data_pipeline.TARGET_COLUMN].to_numpy(dtype=int)
    best_t1 = summary["best_tier1_model"]

    baseline_oof = oof_df["stratified_group_kfold__baseline__baseline_rules"].to_numpy(dtype=float)
    t1_oof = oof_df[best_t1["oof_key"]].to_numpy(dtype=float)

    queue_df = hitl_engine.build_hitl_queue(
        prepared_df,
        model_scores=t1_oof,
        baseline_scores=baseline_scores,
        model_weight=0.70,
        baseline_weight=0.30,
        model_name=f"tier1_leak_free/{best_t1['model']}",
        baseline_name=hitl_engine.BASELINE_VERSION,
    )
    hybrid_aligned = (
        prepared_df["content_id"]
        .astype(str)
        .map(queue_df.set_index("content_id")["opportunity_score"] / 100.0)
        .to_numpy(dtype=float)
    )

    metrics = {
        "Baseline (ML-07)": modeling_eval.evaluate_ranking(y_true, baseline_oof, k_values=(20, 50, 100)),
        "Tier-1 ML (LogReg)": modeling_eval.evaluate_ranking(y_true, t1_oof, k_values=(20, 50, 100)),
        "Hybrid (70/30)": modeling_eval.evaluate_ranking(y_true, hybrid_aligned, k_values=(20, 50, 100)),
    }
    base_rate = float(np.mean(y_true))
    return metrics, base_rate


def plot_scoring_mode_comparison(
    metrics: dict[str, dict[str, float]],
    base_rate: float,
    out_paths: list[Path],
) -> None:
    """Plot Baseline vs. Tier-1 ML vs. Hybrid with segmented baselines and bar value labels."""
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    x = np.arange(4)
    width = 0.25
    metric_keys = ["precision_at_20", "precision_at_50", "precision_at_100", "roc_auc"]
    x_labels = ["P@20", "P@50", "P@100", "ROC-AUC"]
    colors = {
        "Baseline (ML-07)": "#718096",
        "Tier-1 ML (LogReg)": "#2b6cb0",
        "Hybrid (70/30)": "#2f855a",
    }
    offsets = {
        "Baseline (ML-07)": -width,
        "Tier-1 ML (LogReg)": 0.0,
        "Hybrid (70/30)": width,
    }

    for mode_name, offset in offsets.items():
        vals = [metrics[mode_name][k] for k in metric_keys]
        bars = ax.bar(x + offset, vals, width, label=mode_name, color=colors[mode_name], zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.010,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1a202c",
            )

    # Red dashed base-rate reference spanning only Precision@K groups (P@20 .. P@100)
    ax.plot(
        [0 - 1.65 * width, 2 + 1.65 * width],
        [base_rate, base_rate],
        linestyle="--",
        color="#c53030",
        linewidth=1.5,
        label=f"Base rate ({base_rate:.4f})",
        zorder=4,
    )

    # Separate dashed random-chance reference over ROC-AUC (0.50)
    ax.plot(
        [3 - 1.65 * width, 3 + 1.65 * width],
        [0.50, 0.50],
        linestyle="--",
        color="#6b46c1",
        linewidth=1.5,
        label="Random ROC-AUC (0.50)",
        zorder=4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10.5)
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Score", fontsize=10.5)
    ax.set_title("Primary StratifiedGroupKFold OOF Comparison: Baseline vs. Tier-1 ML vs. Hybrid", fontsize=12, pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)
    plt.tight_layout()

    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_hitl_queue_mix(queue_csv_path: Path, out_paths: list[Path]) -> None:
    """Plot Confidence Tier & Title-Case Suggested Action distributions with count + % labels."""
    queue_df = pd.read_csv(queue_csv_path, keep_default_na=False)
    total = len(queue_df)

    conf_order = ["High", "Medium", "Low"]
    conf_counts = queue_df["confidence_tier"].value_counts()
    conf_vals = [int(conf_counts.get(k, 0)) for k in conf_order]

    action_counts = queue_df["suggested_action"].value_counts().sort_values(ascending=True)
    action_labels = [ACTION_TITLE_MAP.get(a, a.replace("_", " ").title()) for a in action_counts.index]
    action_vals = [int(v) for v in action_counts.values]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Confidence Tiers
    bars_left = axes[0].bar(conf_order, conf_vals, color=["#2f855a", "#d69e2e", "#c53030"], zorder=3)
    axes[0].set_title(f"HITL Queue Confidence Tier Distribution (n={total:,})", fontsize=11.5, pad=10)
    axes[0].set_ylabel("Content Items", fontsize=10)
    axes[0].set_ylim(0, max(conf_vals) * 1.18)
    axes[0].grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    for bar, val in zip(bars_left, conf_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(conf_vals) * 0.02,
            f"{val:,}\n({val / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=9.2,
            color="#1a202c",
        )

    # Right: Suggested Actions (Title Case y-axis labels + right-hand count & %)
    bars_right = axes[1].barh(action_labels, action_vals, color="#2b6cb0", zorder=3)
    axes[1].set_title(f"HITL Queue Suggested Action Distribution (n={total:,})", fontsize=11.5, pad=10)
    axes[1].set_xlabel("Content Items", fontsize=10)
    axes[1].set_xlim(0, max(action_vals) * 1.24)
    axes[1].grid(axis="x", linestyle=":", alpha=0.45, zorder=0)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    for bar, val in zip(bars_right, action_vals):
        axes[1].text(
            val + max(action_vals) * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:,} ({val / total:.1%})",
            ha="left",
            va="center",
            fontsize=9.2,
            color="#1a202c",
        )

    plt.tight_layout()
    for path in out_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    metrics, base_rate = compute_scoring_mode_metrics()
    scoring_outs = [
        REPO_ROOT / "work" / "outputs" / "scoring_mode_comparison.png",
        REPO_ROOT / "work" / "figures" / "scoring_mode_comparison.png",
    ]
    plot_scoring_mode_comparison(metrics, base_rate, scoring_outs)

    queue_csv = REPO_ROOT / "work" / "outputs" / "human_review_queue.csv"
    queue_outs = [
        REPO_ROOT / "work" / "outputs" / "hitl_queue_mix.png",
        REPO_ROOT / "work" / "figures" / "hitl_queue_mix.png",
    ]
    plot_hitl_queue_mix(queue_csv, queue_outs)

    for p in (*scoring_outs, *queue_outs):
        print(f"Generated: {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
