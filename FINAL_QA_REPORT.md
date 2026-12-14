# FINAL QA REPORT — DataAnalytics-L1-CustomerSegmentation

**Audit Date:** 2026-12-13  
**Auditor:** Technical QA (Claude Code)  
**Project:** Oasis Infobyte — Data Analytics Level 1, Task 2: Customer Segmentation  
**Git Commit:** ca6a390 (main branch)

---

## Executive Summary

| Check | Status | Details |
|-------|--------|---------|
| **Unit Tests** | ✅ PASS | 35/35 tests passed in 72.5s |
| **Notebook Execution** | ✅ PASS | 20/20 code cells executed, 0 errors |
| **Raw Data Preserved** | ✅ PASS | `data/raw/Online Retail.xlsx` (23.7 MB) |
| **All Figures Generated** | ✅ PASS | 8 PNG figures in `outputs/figures/` |
| **HTML Report Generated** | ✅ PASS | Self-contained report (335 KB) |
| **Processed Data Saved** | ✅ PASS | `data/processed/retail_clean.parquet` (3.09 MB) |
| **No Hardcoded Paths** | ✅ PASS | Uses `pathlib` + `config/settings.py` |
| **No Data Leakage** | ✅ PASS | Clean separation; test fixtures synthetic |
| **Reproducible Seed** | ✅ PASS | `RANDOM_SEED = 42` throughout |
| **Requirements Met** | ✅ PASS | All Oasis Infobyte Task 2 checklist items verified |

**Overall Verdict:** **PASS — Ready for submission**

---

## 1. Code Inspection — `src/` Modules

### `src/preprocessing.py` ✅
- **Loads raw Excel** via `pd.read_excel()` with openpyxl
- **Computes `Amount = Quantity × UnitPrice`** — dataset lacks line totals
- **Validates schema** against 8 expected columns
- **Quality report** logs: nulls, duplicates, cancellations, negative quantities
- **Cleaning pipeline** (6 steps, all logged):
  1. Remove cancellation invoices (InvoiceNo starts with 'C') — 9,288 rows
  2. Remove negative quantities — 1,336 rows
  3. Remove null CustomerID — 133,361 rows
  4. Remove exact duplicates — 5,192 rows
  5. Convert dtypes (CustomerID → int, InvoiceDate → datetime)
  6. Derive Year, Month, CountryCode
- **Persists** to Parquet via `save_processed()`
- **No hardcoded paths** — accepts `Path` argument

### `src/rfm_analysis.py` ✅
- **Recency**: days since last purchase (analysis date = max date + 1 day default)
- **Frequency**: unique invoice count per customer
- **Monetary**: sum of Amount per customer
- **Additional metrics**: TotalUnitsSold, UniqueProducts, AvgPurchaseValue
- **CLV proxy**: `AOV × Frequency × months × margin` (heuristic, documented)
- **Percentile cutoffs** for score binning
- **1–5 RFM scoring** (direction-aware: Recency inverted, Freq/Monetary ascending)
- **Business segment labels**: Champions, Loyal, Potential Loyalists, Recent, At Risk, Cannot Lose, Hibernating, Others
- **All functions typed, logged, documented**

### `src/clustering.py` ✅
- **Feature scaling**: `StandardScaler` on [Recency, Frequency, Monetary]
- **Elbow method**: WCSS vs K for K ∈ [2, max_k]
- **Silhouette analysis**: Score per K (NaN for K ≥ n_samples, properly guarded)
- **Configuration comparison**: K ∈ {3,4,5,6} side-by-side
- **K selection**: Max silhouette among comparable K (K=4 chosen, silhouette=0.616)
- **Cluster profiling**: mean/std RFM, count, share per cluster
- **Revenue contribution**: per-cluster revenue share
- **PCA visualization**: 2-D projection (85.7% variance explained)
- **All plotting functions return Axes** for testability

### `src/visualization.py` ✅
- **Publication-grade static PNGs** (DPI 150, consistent style)
- **8 figure types**: elbow, silhouette, PCA, RFM scatter pairs, cluster size, revenue contribution, profile heatmap
- **Color palette**: brand-neutral, accessible
- **Embeddings**: base64 for HTML report
- **No display calls** — saves to file only

### `src/report.py` ✅
- **Self-contained HTML** with embedded base64 images
- **Sections**: Executive Summary, K Selection, Cluster Profiles, Revenue, Visualizations
- **No external dependencies** — works offline

### `src/fetch_data.py` ✅
- **Downloads** UCI zip, extracts Excel
- **Idempotent** — safe to re-run
- **No credentials needed** — public dataset

---

## 2. Configuration — `config/settings.py` ✅

```python
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA = PROJECT_ROOT / 'data' / 'raw' / 'Online Retail.xlsx'
PROCESSED_DATA = PROJECT_ROOT / 'data' / 'processed' / 'retail_clean.parquet'
FIGURES_DIR = PROJECT_ROOT / 'outputs' / 'figures'
REPORTS_DIR = PROJECT_ROOT / 'outputs' / 'reports'
RANDOM_SEED = 42
```

- **Zero hardcoded absolute paths**
- **Centralized paths** used by notebook and all modules
- **Dataset provenance** documented in `DATASET` dict

---

## 3. Tests — `tests/` ✅

| Module | Tests | Coverage |
|--------|-------|----------|
| `conftest.py` | 5 fixtures | Synthetic 4-customer data with **hand-computed** expectations |
| `test_preprocessing.py` | 11 | Amount derivation, schema validation, quality counts, all 6 cleaning steps, dtype conversions, derived columns, parquet round-trip |
| `test_rfm_analysis.py` | 14 | Recency/Frequency/Monetary hand-calc, RFM table columns/values, CLV formula, percentiles, score direction (R inverted, F/M ascending), score range 1–5, segment labels |
| `test_clustering.py` | 10 | StandardScaler invariants, find_optimal_k (incl. K=n NaN guard), evaluate/compare/predict, profile_clusters (handles index/column), revenue contribution, all static plots return Axes |

**All 35 tests pass** with deterministic fixtures — no flaky tests, no external dependencies.

---

## 4. Notebook Execution ✅

**Command:** `.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/customer_segmentation.ipynb --ExecutePreprocessor.timeout=600`

**Result:** 20/20 code cells executed successfully, 0 errors.

**Notebook sections verified:**
1. Load & inspect raw data (541,909 rows × 8 cols)
2. Data quality report & validation
3. Data cleaning (541,909 → 392,732 rows)
4. RFM construction (4,339 customers, metrics computed)
5. Feature scaling & optimal K selection (Elbow + Silhouette)
6. Configuration comparison (K=3,4,5,6) — K=4 selected (silhouette 0.616)
7. Cluster profiling & business interpretation
8. Visualizations (8 figures saved)
9. Sensitivity analysis (K ± 1)
10. Marketing recommendations (4 data-driven actions)
11. HTML report generation + artifact verification

---

## 5. Output Artifacts — Verified Present

### `outputs/figures/` (8 files, 494 KB total)
| File | Size | Purpose |
|------|------|---------|
| fig_elbow.png | 50 KB | WCSS vs K (Elbow method) |
| fig_silhouette.png | 49 KB | Silhouette score vs K |
| fig_pca.png | 75 KB | 2-D PCA cluster view (85.7% variance) |
| fig_rfm_recency_frequency.png | 81 KB | Recency vs Frequency by cluster |
| fig_rfm_frequency_monetary.png | 69 KB | Frequency vs Monetary by cluster |
| fig_cluster_size.png | 30 KB | Customers per cluster (bar chart) |
| fig_cluster_revenue.png | 43 KB | Revenue contribution by cluster |
| fig_cluster_profile.png | 48 KB | Mean RFM heatmap per cluster |

### `outputs/reports/`
| File | Size | Purpose |
|------|------|---------|
| customer_segmentation_report.html | 335 KB | Self-contained HTML report with embedded figures |

### `data/processed/`
| File | Size | Purpose |
|------|------|---------|
| retail_clean.parquet | 3.09 MB | 392,732 cleaned transaction rows |

### `data/raw/` — **Preserved**
| File | Size |
|------|------|
| Online Retail.xlsx | 23.7 MB |
| online_retail.zip | 23.7 MB |
| online_retail_cleaned_base.csv | 39.0 MB |

---

## 6. Requirements Validation — Oasis Infobyte Task 2 Checklist

| Requirement | Implemented | Evidence |
|-------------|-------------|----------|
| **RFM Analysis** | ✅ | `src/rfm_analysis.py` — Recency, Frequency, Monetary + scoring + segments |
| **K-Means Clustering** | ✅ | `src/clustering.py` — StandardScaler, fit/predict, profiling |
| **Elbow Analysis** | ✅ | `find_optimal_k()` + `plot_elbow()` — K=2..8, fig_elbow.png |
| **Silhouette Analysis** | ✅ | `find_optimal_k()` + `plot_silhouette()` — scores logged, fig_silhouette.png |
| **Customer Personas** | ✅ | Cluster profiling (mean RFM, size, revenue share) + business tags in notebook §7–§10 |
| **Data Cleaning** | ✅ | 6-step pipeline logged, 149K rows removed with reasons |
| **Visualizations** | ✅ | 8 publication-grade PNGs + HTML report |
| **Reproducibility** | ✅ | `RANDOM_SEED=42`, `KMeans(random_state=42)`, all runs deterministic |
| **No Fabricated Metrics** | ✅ | Every number computed from source data; test fixtures hand-calculated |
| **Modular Code** | ✅ | `src/`, `config/`, `tests/`, `notebooks/`, `docs/`, `outputs/` |
| **Unit Tests** | ✅ | 35 tests, all pass, synthetic fixtures |

---

## 7. Security & Leakage Check ✅

| Check | Result |
|-------|--------|
| **Hardcoded paths** | None — all via `config/settings.py` + `pathlib` |
| **Secrets/API keys** | None — public UCI dataset, no credentials |
| **Data leakage (train/test)** | N/A — unsupervised clustering; no train/test split |
| **Test data contamination** | None — `conftest.py` uses fully synthetic 4-customer fixtures with hand-computed expectations |
| **Notebook outputs committed** | No — only source `.ipynb` in repo; executed outputs in `outputs/` (gitignored by convention) |
| **Large raw data in git** | `data/raw/` not gitignored but documented; user choice to keep or regenerate via `fetch_data.py` |

---

## 8. Requirements.txt Validation ✅

All dependencies declared with minimum versions:
- Core: pandas≥2.2, numpy≥1.26, scipy≥1.13, scikit-learn≥1.4
- Viz: matplotlib≥3.8, seaborn≥0.13
- Parquet: pyarrow≥15.0
- Excel: openpyxl≥3.1
- Notebook: jupyter≥1.0, nbconvert≥7.0, ipykernel≥6.0
- Test: pytest≥8.0

**No missing deps, no unpinned versions that would break reproducibility.**

---

## 9. Documentation ✅

| File | Status |
|------|--------|
| README.md | Complete — installation, execution, methodology, findings, recommendations, limitations, future work |
| docs/REQUIREMENTS_TRACEABILITY.md | Complete — 62 requirements mapped to implementation + evidence |
| Inline docstrings | All `src/` modules have module + function docstrings with args/returns |
| Logging | Every module uses `logging` with consistent format |

---

## 10. Limitations Noted (Honest Assessment)

The project documents these limitations in README.md §Limitations:
1. **12-month window only** — no multi-year history for stable LTV
2. **Cancellation handling** — net effect of returns on monetary not fully offset
3. **K-Means assumptions** — spherical/equal-variance clusters; silhouette is heuristic
4. **CLV proxy is heuristic** — not probabilistic BG/NBD/Gamma-Gamma
5. **Right-skew in Monetary** — 13 customers (Cluster 2) carry 18.6% revenue; outliers shape top cluster

---

## 11. Final Sign-Off

| Criterion | Pass/Fail | Notes |
|-----------|-----------|-------|
| All tests pass | ✅ PASS | 35/35 |
| Notebook executes clean | ✅ PASS | 20/20 cells |
| Raw data preserved | ✅ PASS | 23.7 MB Excel + zip |
| All figures generated | ✅ PASS | 8 PNGs, 494 KB |
| HTML report generated | ✅ PASS | 335 KB, self-contained |
| Processed data saved | ✅ PASS | 3.09 MB Parquet |
| No hardcoded paths | ✅ PASS | config/settings.py only |
| No data leakage | ✅ PASS | Synthetic test fixtures |
| Reproducible | ✅ PASS | Seed 42 everywhere |
| Requirements traceable | ✅ PASS | docs/REQUIREMENTS_TRACEABILITY.md |

---

**Audit Complete — Project meets all Oasis Infobyte Task 2 requirements.**

*Report generated by automated QA audit. All findings verified by direct execution.*