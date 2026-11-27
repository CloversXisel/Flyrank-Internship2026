# Content Refresh Prototype Evaluation & HITL Triage Report

Generated from `data/raw/content_refresh_anonymized.csv` using the leak-free single-source-of-truth prototype pipeline (`data_pipeline.py` -> `hitl_engine.py` -> `modeling_eval.py`). All metrics below are observed out-of-fold (OOF) measurements framed strictly for editorial decision support.

## 1. Data & Contract Validation Summary

- **Raw rows / columns:** 30,000 rows × 44 columns
- **Eligible prepared rows:** 30,000 (`dropped_ineligible_rows=0`)
- **Unique clients:** 32
- **Declining target (`is_declining_label = 1`):** 16,262 (0.5421 base rate)
- **Random seed:** `42`
- **Observed data anomalies handled safely:**
  - `avg_position == 0` sentinel rows converted to `NaN` (`is_unranked = 1`): 1,205
  - `has_metric_anomaly` rows (rate/ratio > 100): 142
  - `word_count` missing rows preserved as `NaN` prior to in-fold median imputation: 7,699

### Split Integrity
- `stratified_group_kfold` (`primary`): 5 folds, val_sizes=[6658, 4600, 4598, 4679, 9465], client_overlap_folds=0, oof_exact_once=True
- `stratified_kfold_diagnostic_only` (`diagnostic_only`): 5 folds, val_sizes=[6000, 6000, 6000, 6000, 6000], client_overlap_folds=5, oof_exact_once=True

## 2. Identical-OOF Controlled Ablation Table

Primary evaluation uses 5-fold `StratifiedGroupKFold` grouped by `client_id` (`0` client overlap). `StratifiedKFold` is included strictly as a `diagnostic_only` reference.

| Split | Role | Regime | Model | P@20 | P@50 | P@100 | ROC-AUC | Avg Precision | Brier |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| stratified_group_kfold | primary | baseline | baseline_rules | 0.5500 | 0.4600 | 0.4400 | 0.5527 | 0.5529 | 0.4350 |
| stratified_group_kfold | primary | tier1_leak_free | logistic_regression | 0.5500 | 0.6600 | 0.6400 | 0.5648 | 0.5909 | 0.2507 |
| stratified_group_kfold | primary | tier1_leak_free | random_forest | 0.5000 | 0.5600 | 0.5700 | 0.5795 | 0.6027 | 0.2495 |
| stratified_group_kfold | primary | tier2_diagnostic | logistic_regression | 0.3500 | 0.6200 | 0.6500 | 0.6686 | 0.6679 | 0.2253 |
| stratified_group_kfold | primary | tier2_diagnostic | random_forest | 0.8000 | 0.7400 | 0.7700 | 0.6894 | 0.6825 | 0.2188 |
| stratified_kfold_diagnostic_only | diagnostic_only | baseline | baseline_rules | 0.5500 | 0.4600 | 0.4400 | 0.5527 | 0.5529 | 0.4350 |
| stratified_kfold_diagnostic_only | diagnostic_only | tier1_leak_free | logistic_regression | 0.5000 | 0.6800 | 0.7400 | 0.6403 | 0.6530 | 0.2344 |
| stratified_kfold_diagnostic_only | diagnostic_only | tier1_leak_free | random_forest | 0.8500 | 0.8600 | 0.8600 | 0.7086 | 0.7293 | 0.2166 |
| stratified_kfold_diagnostic_only | diagnostic_only | tier2_diagnostic | logistic_regression | 0.7500 | 0.8800 | 0.8800 | 0.7281 | 0.7421 | 0.2093 |
| stratified_kfold_diagnostic_only | diagnostic_only | tier2_diagnostic | random_forest | 1.0000 | 0.9600 | 0.9500 | 0.7640 | 0.7799 | 0.1980 |

- **Best Tier-1 Leak-Free Primary Model:** `tier1_leak_free / logistic_regression` (`P@20=0.5500`, `P@50=0.6600`, `P@100=0.6400`, `ROC-AUC=0.5648`, `AP=0.5909`)
- **Best Overall Primary Model (includes Tier-2 90d diagnostic features):** `tier2_diagnostic / random_forest` (`P@20=0.8000`, `P@50=0.7400`, `P@100=0.7700`, `ROC-AUC=0.6894`, `AP=0.6825`)

## 3. Scoring Mode Comparison (Primary `StratifiedGroupKFold` OOF)

Comparison of the three candidate production scoring modes on identical `StratifiedGroupKFold` OOF rows:

| Scoring Mode | Definition | P@20 | P@50 | P@100 | ROC-AUC | Avg Precision |
|---|---|---:|---:|---:|---:|---:|
| Baseline (ML-07) | hitl_engine.score_baseline(df) | 0.5500 | 0.4600 | 0.4400 | 0.5527 | 0.5529 |
| Tier-1 ML (logistic_regression) | Primary OOF tier1_leak_free / logistic_regression | 0.5500 | 0.6600 | 0.6400 | 0.5648 | 0.5909 |
| Hybrid (70/30) | 0.70 * Tier-1 ML (logistic_regression) + 0.30 * Normalized ML-07 Baseline | 0.6000 | 0.4000 | 0.4900 | 0.5784 | 0.5903 |

### Scoring Mode Decision: Hybrid (70/30) Locked In

- **Tier-1 ML** (`logistic_regression`) is the strongest pure leak-free decline predictor at P@50 (0.6600) and P@100 (0.6400), but without visibility awareness it surfaces low-impact pages (e.g., 798 impressions at pos 30.8).
- **Hybrid** achieves the highest P@20 (0.6000) and ROC-AUC (0.5784) and surfaces genuinely high-impact SEO opportunities (10k–310k impressions, pos 4.8–20.0, <1% CTR) while flagging model-baseline disagreements as Low confidence.

## 4. HITL Queue Summary (`human_review_queue.csv`)

The exported queue (`30,000` rows) uses the **locked-in Hybrid** blend (`0.70 * Tier-1 ML + 0.30 * Normalized ML-07 Baseline`) for `opportunity_score`, paired with Tier-2 diagnostic rules for `reason_codes`, `confidence_tier`, and `suggested_action`.

### Confidence Tier Distribution
- `High`: 7,067
- `Medium`: 8,809
- `Low`: 14,124

### Suggested Action Distribution
- `monitor`: 13,298
- `refresh`: 8,547
- `refresh_and_review_ctr`: 5,775
- `refresh_and_review_engagement`: 2,333
- `expand_and_refresh`: 47

## 5. Top-20 Prioritized Pages Inspection

| Rank | content_id | Score | Confidence | Suggested Action | Model Prob | Baseline Norm | Imp 90d | Sess 90d | CTR (%) | Avg Pos | Reason Codes |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `content_50426bec207f` | 75.35 | High | `refresh_and_review_engagement` | 0.7747 | 0.7038 | 114,048 | 1,172 | 0.71 | 11.5 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 2 | `content_c3412fa627ee` | 72.79 | High | `refresh_and_review_ctr` | 0.7603 | 0.6524 | 48,745 | 335 | 0.17 | 13.3 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 3 | `content_befb04655cb5` | 72.49 | High | `refresh_and_review_engagement` | 0.7812 | 0.5937 | 18,439 | 310 | 0.77 | 18.0 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 4 | `content_7ff243a69a4b` | 72.43 | High | `refresh_and_review_engagement` | 0.7743 | 0.6075 | 23,163 | 252 | 0.63 | 7.2 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 5 | `content_1b0335c808b0` | 72.24 | High | `refresh_and_review_engagement` | 0.7679 | 0.6161 | 26,710 | 400 | 0.80 | 19.8 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 6 | `content_6e9940e5601b` | 71.82 | High | `refresh_and_review_ctr` | 0.7662 | 0.6062 | 22,699 | 329 | 0.44 | 8.8 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 7 | `content_d0cadc3e2773` | 71.81 | High | `refresh_and_review_ctr` | 0.7475 | 0.6495 | 46,437 | 57 | 0.06 | 6.7 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 8 | `content_241b297066c6` | 71.50 | High | `refresh_and_review_engagement` | 0.7687 | 0.5899 | 17,319 | 139 | 0.53 | 14.9 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 9 | `content_16a0995b95e5` | 71.31 | High | `refresh_and_review_engagement` | 0.7586 | 0.6071 | 23,006 | 450 | 0.98 | 20.0 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 10 | `content_0fc75c6064b3` | 71.29 | High | `refresh_and_review_engagement` | 0.7782 | 0.5605 | 10,651 | 281 | 0.99 | 10.8 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 11 | `content_2905b598c35d` | 71.22 | High | `refresh_and_review_ctr` | 0.7435 | 0.6393 | 39,207 | 299 | 0.07 | 18.9 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 12 | `content_cb112fce36be` | 71.20 | High | `refresh_and_review_ctr` | 0.6897 | 0.7642 | 309,910 | 480 | 0.16 | 5.6 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 13 | `content_fe7dde64d54f` | 70.95 | High | `refresh_and_review_engagement` | 0.7615 | 0.5882 | 16,848 | 242 | 0.52 | 8.8 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 14 | `content_01a8f35c2d78` | 70.76 | High | `refresh_and_review_engagement` | 0.7709 | 0.5599 | 10,539 | 179 | 0.52 | 14.1 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 15 | `content_8dd41bf42e80` | 70.66 | High | `refresh_and_review_engagement` | 0.7708 | 0.5569 | 10,039 | 208 | 0.63 | 8.6 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 16 | `content_28a0250266e3` | 70.66 | High | `refresh_and_review_engagement` | 0.7647 | 0.5710 | 12,660 | 201 | 0.72 | 17.7 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 17 | `content_edded98d6193` | 70.58 | High | `refresh_and_review_ctr` | 0.7669 | 0.5634 | 11,168 | 78 | 0.21 | 4.8 | visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 18 | `content_718127883cb7` | 70.44 | High | `refresh_and_review_engagement` | 0.7555 | 0.5851 | 15,994 | 251 | 0.61 | 19.7 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 19 | `content_550e5a0dad4c` | 70.42 | High | `refresh_and_review_engagement` | 0.7566 | 0.5818 | 15,150 | 228 | 0.58 | 9.9 | visible_low_ctr, visible_position_opportunity, engagement_review_candidate, model_decline_risk, visible_model_opportunity |
| 20 | `content_cf56e2e2e282` | 70.33 | Low | `refresh_and_review_ctr` | 0.5761 | 1.0000 | 61,678 | 119 | 0.15 | 19.7 | visible_stale, visible_low_ctr, visible_position_opportunity, ctr_review_candidate, engagement_review_candidate, visible_model_opportunity, model_baseline_disagreement |

## 6. Three Concrete False-Positive Error Cases (Primary `StratifiedGroupKFold` OOF)

### Tier-1 Leak-Free Primary (logistic_regression)

- **FP #1 — `content_ef99c4abd9ab`** (OOF rank `1`, model prob `0.8520`, observed trend `stable` / `+3.6%`):
  - Metrics: `impressions_90d=3,016`, `clicks_90d=1`, `sessions_90d=11`, `avg_position=38.5`, `ctr=0.03%`, `word_count=N/A`, `content_age_days=463d`, `days_since_last_update=104d`, `content_type=keyword article`
  - Diagnosis: Signals (old content (463d); missing word_count) resembled declining items, but observed 30d trend was 'stable' (+3.6%).
- **FP #2 — `content_a1e9095da416`** (OOF rank `3`, model prob `0.8163`, observed trend `up` / `+104.4%`):
  - Metrics: `impressions_90d=79,145`, `clicks_90d=303`, `sessions_90d=529`, `avg_position=21.9`, `ctr=0.38%`, `word_count=4,492`, `content_age_days=229d`, `days_since_last_update=104d`, `content_type=keyword article`
  - Diagnosis: Signals (content_age=229d, type=keyword article) resembled declining items, but observed 30d trend was 'up' (+104.4%).
- **FP #3 — `content_50531dcfdbe5`** (OOF rank `4`, model prob `0.8105`, observed trend `up` / `+55.6%`):
  - Metrics: `impressions_90d=798`, `clicks_90d=0`, `sessions_90d=26`, `avg_position=30.8`, `ctr=0.00%`, `word_count=4,772`, `content_age_days=229d`, `days_since_last_update=104d`, `content_type=keyword article`
  - Diagnosis: Signals (content_age=229d, type=keyword article) resembled declining items, but observed 30d trend was 'up' (+55.6%).

### Overall Primary Best (tier2_diagnostic / random_forest)

- **FP #1 — `content_2dbab51b83c9`** (OOF rank `1`, model prob `0.8523`, observed trend `up` / `+24.0%`):
  - Metrics: `impressions_90d=781`, `clicks_90d=0`, `sessions_90d=3`, `avg_position=9.1`, `ctr=0.00%`, `word_count=3,957`, `content_age_days=172d`, `days_since_last_update=20d`, `content_type=comparison article`
  - Diagnosis: Signals (low ctr (0.00%)) resembled declining items, but observed 30d trend was 'up' (+24.0%).
- **FP #2 — `content_d015eb800625`** (OOF rank `2`, model prob `0.8500`, observed trend `stable` / `-0.4%`):
  - Metrics: `impressions_90d=1,064`, `clicks_90d=0`, `sessions_90d=3`, `avg_position=8.5`, `ctr=0.00%`, `word_count=4,187`, `content_age_days=172d`, `days_since_last_update=20d`, `content_type=comparison article`
  - Diagnosis: Signals (high 90d visibility (1,064 imp); low ctr (0.00%)) resembled declining items, but observed 30d trend was 'stable' (-0.4%).
- **FP #3 — `content_a53d1c4231b3`** (OOF rank `3`, model prob `0.8392`, observed trend `stable` / `-10.2%`):
  - Metrics: `impressions_90d=740`, `clicks_90d=0`, `sessions_90d=3`, `avg_position=12.4`, `ctr=0.00%`, `word_count=3,998`, `content_age_days=141d`, `days_since_last_update=20d`, `content_type=comparison article`
  - Diagnosis: Signals (off-page-1 avg_position (12.4); low ctr (0.00%)) resembled declining items, but observed 30d trend was 'stable' (-10.2%).

### Batch-Update Pattern Note

All 3 Tier-1 Leak-Free false positives share `days_since_last_update=104d`, and all 3 Tier-2 Diagnostic false positives share `days_since_last_update=20d`. This suggests client-level bulk content updates create cohorts of pages with identical freshness signals. The model's `update_lag_ratio` and `days_since_last_update` features cannot distinguish individual-page decline risk within a batch-updated cohort, contributing to these false-positive clusters.
