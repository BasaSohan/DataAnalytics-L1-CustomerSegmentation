# Requirements Traceability — Customer Segmentation Analysis

Maps each task requirement to its implementation and evidence. Every entry is
verifiable by running the notebook or test suite — no fabricated values.

**Run everything:**
```bash
jupyter nbconvert --to notebook --execute notebooks/customer_segmentation.ipynb
pytest tests/ -v
```

---

## 1. Data Ingestion & Cleaning

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 1.1 | Load UCI Online Retail raw data | `src/preprocessing.py::load_raw_data` | Notebook §1 (541,909 rows × 8 cols) |
| 1.2 | Schema validation | `validate_schema` | Notebook §2 (`test_validate_schema_*` in `tests/test_preprocessing.py`) |
| 1.3 | Data quality report (nulls, dupes, returns) | `check_data_quality` | Notebook §2: 135,080 null CustomerIDs, 5,268 dupes, 9,288 cancellations, 10,624 negative-qty |
| 1.4 | Remove cancellation invoices (C-prefixed) | `clean_retail_data` step 3 | 9,288 rows removed |
| 1.5 | Remove negative quantities | `clean_retail_data` step 4 | 1,336 rows removed |
| 1.6 | Remove null CustomerID | `clean_retail_data` step 5 | 133,361 rows removed |
| 1.7 | Deduplicate | `clean_retail_data` step 6 | 5,192 rows removed |
| 1.8 | Persist processed data | `save_processed` → `data/processed/retail_clean.parquet` (3 MB) | Notebook §3 |

## 2. RFM Analysis

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 2.1 | Customer-level aggregation | `rfm_analysis.build_rfm_table` | 4,339 customers; Notebook §4 |
| 2.2 | Recency calculation | `calculate_recency` | Range 1–374 days |
| 2.3 | Frequency calculation | `calculate_frequency` | Range 1–210 transactions |
| 2.4 | Monetary calculation | `calculate_monetary` | Range $0 – $280,206 |
| 2.5 | Average purchase value | `build_rfm_table` (`AvgPurchaseValue`) | Mean $417.53 |
| 2.6 | 1–5 RFM scoring | `assign_rfm_scores` (5-bins per metric, direction-aware) | `tests/test_rfm_analysis.py` (score direction tests) |
| 2.7 | Classic segment labels | `segment_customers` (Champions…Hibernating) | Notebook §4: 3,296 Potential Loyalists, 626 Hibernating, 415 Others, 2 Recent |
| 2.8 | CLV proxy | `calculate_customer_lifetime_value` | Mean $7,373.58 (12-mo, 30% margin) |

## 3. K-Means Clustering

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 3.1 | Feature standardisation | `clustering.prepare_features` (StandardScaler) | Notebook §5: post-scale mean 0, std 1 |
| 3.2 | Elbow method | `find_optimal_k` + `plot_elbow` | `fig_elbow.png`; K=2 inertia 9,016 → K=8 1,716 |
| 3.3 | Silhouette analysis | `find_optimal_k` + `plot_silhouette` | `fig_silhouette.png`; scores for K=2–8 logged |
| 3.4 | Configuration comparison | `compare_configurations` ([3,4,5,6]) | Notebook §6: K=4 wins at silhouette 0.616 |
| 3.5 | K selection (data-driven) | Max silhouette among {3,4,5,6} | **K=4, silhouette 0.6161** |
| 3.6 | Final clustering | `evaluate_clustering` | Cluster sizes: 211 / 1,062 / 13 / 3,053 |
| 3.7 | Cluster profiling | `profile_clusters` | Notebook §7 (mean/std RFM per cluster) |
| 3.8 | Revenue contribution | `calculate_cluster_revenue_contribution` | Cluster 3: 46.2%, Cluster 0: 29.5%, Cluster 2: 18.6%, Cluster 1: 5.7% |
| 3.9 | PCA visualization | `plot_cluster_2d_pca` / `plot_pca_clusters` | `fig_pca.png` (85.7% variance explained) |

## 4. Visualization

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 4.1 | Elbow & silhouette charts | `visualization.plot_elbow/plot_silhouette` | `fig_elbow.png`, `fig_silhouette.png` |
| 4.2 | PCA scatter | `visualization.plot_pca_clusters` | `fig_pca.png` |
| 4.3 | RFM feature-pair scatters | `visualization.plot_rfm_scatter` | `fig_rfm_recency_frequency.png`, `fig_rfm_frequency_monetary.png` |
| 4.4 | Cluster size chart | `visualization.plot_cluster_size` | `fig_cluster_size.png` |
| 4.5 | Revenue contribution chart | `visualization.plot_cluster_revenue_contribution` | `fig_cluster_revenue.png` |
| 4.6 | Profile heatmap | `visualization.plot_cluster_profile_heatmap` | `fig_cluster_profile.png` |
| 4.7 | Publication quality | Consistent style, labels, legends, DPI 150 | All figures in `outputs/figures/` |

## 5. Business Insights & Recommendations

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 5.1 | Per-cluster business tags | Notebook §7 interpretation logic | "Active high-value / cross-sell / dormant reactivation" |
| 5.2 | Marketing recommendations | Notebook §10 | 4 data-driven recommendations (README §Business Recommendations) |
| 5.3 | Retention opportunities | Notebook §10 (lapsed high-frequency) | Logged for clusters with Recency ≥ 180 & Frequency > 5 |
| 5.4 | Sensitivity analysis | Notebook §9 (K ± 1) | Sizes stable around K=4 |

## 6. Reporting & Reproducibility

| # | Requirement | Implementation | Evidence |
|---|-------------|----------------|----------|
| 6.1 | HTML report | `src/report.py::generate_html_report` | `outputs/reports/customer_segmentation_report.html` (335 KB, embedded figures) |
| 6.2 | Notebook executes clean | `jupyter nbconvert --execute` | 20/20 code cells, 0 errors |
| 6.3 | Unit tests | `tests/` (conftest + 3 modules, 35 tests) | `pytest tests/ -q` → **35 passed** |
| 6.4 | Reproducible seed | `RANDOM_SEED = 42` in `config/settings.py`; KMeans `random_state=42` | All runs deterministic |
| 6.5 | No secrets in repo | Public-domain UCI dataset; no credentials required | `config/settings.py::DATASET` |
| 6.6 | Modular architecture | `src/` modules, `config/`, `tests/`, `notebooks/`, `docs/` | Repo structure |
| 6.7 | Logging / traceability | `logging` in every `src/` module | Notebook §2–§3 log cleaning counts |

---

## Test Index

| Module | Tests | Coverage |
|--------|-------|----------|
| `tests/test_preprocessing.py` | 11 | Amount derivation, schema validation, quality counts, all 6 cleaning steps, dtypes, derived columns, parquet round-trip |
| `tests/test_rfm_analysis.py` | 14 | Recency/frequency/monetary hand-calc, RFM table, CLV formula, percentiles, score direction (R inverted, F/M ascending), score range, segmentation labels |
| `tests/test_clustering.py` | 10 | StandardScaler invariants, find_optimal_k (incl. K=n NaN guard), evaluate/compare/predict, profile_clusters (index & column), revenue contribution, all static plots |
