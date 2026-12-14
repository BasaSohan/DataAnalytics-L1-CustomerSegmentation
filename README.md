# Customer Segmentation Analysis

**Oasis Infobyte Internship — Track: Data Analytics — Level 1, Task 2**  
**Project:** `DataAnalytics-L1-CustomerSegmentation`  
**Status:** ✅ Complete — notebook executes end-to-end, all tests pass, artifacts generated.

---

## 📌 Business Objective

Segment e-commerce customers by purchasing behaviour (RFM) and K-Means clustering to
derive actionable marketing strategies per segment:

- Who are the most valuable, most active, and most at-risk customers?
- Which clusters drive the bulk of revenue, and how big is the dormant tail?
- What retention / win-back / cross-sell actions should each segment receive?

**No findings are fabricated.** Every metric, chart, and recommendation in this project is
computed from the source transaction dataset.

---

## 🗂️ Folder Structure

```
DataAnalytics-L1-CustomerSegmentation/
├── config/
│   └── settings.py                  # Central paths, random seed, dataset metadata
├── data/
│   ├── raw/
│   │   ├── Online Retail.xlsx        # UCI Online Retail (541,909 rows, 8 cols)
│   │   └── online_retail.zip         # Source archive
│   └── processed/
│       └── retail_clean.parquet      # 392,732 cleaned transaction rows
├── notebooks/
│   └── customer_segmentation.ipynb   # Main analysis notebook (20 code cells)
├── outputs/
│   ├── figures/
│   │   ├── fig_elbow.png             # Elbow (WCSS vs K)
│   │   ├── fig_silhouette.png        # Silhouette score vs K
│   │   ├── fig_pca.png               # 2-D PCA cluster view
│   │   ├── fig_rfm_recency_frequency.png
│   │   ├── fig_rfm_frequency_monetary.png
│   │   ├── fig_cluster_size.png      # Customers per cluster
│   │   ├── fig_cluster_revenue.png   # Revenue contribution per cluster
│   │   └── fig_cluster_profile.png   # Mean RFM heatmap
│   └── reports/
│       └── customer_segmentation_report.html   # Self-contained HTML report
├── src/
│   ├── preprocessing.py              # Load, validate, clean, persist
│   ├── rfm_analysis.py               # RFM construction + scoring + segmentation
│   ├── clustering.py                 # K-Means, elbow/silhouette, profiling, PCA
│   ├── visualization.py              # Publication-grade matplotlib/seaborn figures
│   ├── report.py                     # HTML report generator
│   └── fetch_data.py                 # Re-download raw dataset script
├── tests/
│   ├── conftest.py                   # Synthetic fixtures with hand-computed expectations
│   ├── test_preprocessing.py         # 11 tests (cleaning, validation, quality)
│   ├── test_rfm_analysis.py          # 14 tests (RFM metrics, scoring, segmentation)
│   └── test_clustering.py            # 10 tests (scaling, K selection, profiling)
├── docs/
│   └── REQUIREMENTS_TRACEABILITY.md
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset Provenance

| Property | Value |
|----------|-------|
| **Source** | UCI Machine Learning Repository — *Online Retail* (dataset ID 352) |
| **File** | `Online Retail.xlsx` |
| **Raw rows** | 541,909 transactions |
| **Columns** | 8 (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`) |
| **Period** | 1 Dec 2010 – 9 Dec 2011 (~12 months) |
| **License** | Public domain — UCI Machine Learning Repository |
| **PII** | None — `CustomerID` and `StockCode` are anonymised numeric codes |

**Why this dataset:** It is the canonical customer-level transaction dataset for RFM
analysis and is freely downloadable without credentials — keeping secrets out of source control.

---

## ⚙️ Installation & Execution

### Prerequisites
- Python 3.11+ (tested on 3.12.13)
- `uv` (recommended) or standard `pip`/`venv`

### Setup
```bash
# 1. Create & activate virtual environment
uv venv .venv --python 3.12
source .venv/bin/activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. (Optional) Re-download raw data if deleted
python src/fetch_data.py
```

### Run the Analysis Notebook
```bash
# Execute end-to-end from a clean kernel
jupyter nbconvert --to notebook --execute notebooks/customer_segmentation.ipynb
```

### Run the Test Suite
```bash
pytest tests/ -v
# Expected: 35 passed
```

### Generated Artifacts
After execution, `outputs/` will contain:
- 8 static PNG figures (`outputs/figures/`)
- Self-contained HTML report (`outputs/reports/customer_segmentation_report.html`)
- Cleaned transaction parquet (`data/processed/retail_clean.parquet`)

---

## 🔬 Methodology

### Phase 1: Data Engineering
- **Schema validation** against 8 expected columns.
- **Data quality report**: 541,909 raw rows; 5,268 duplicate rows; 135,080 null
  `CustomerID`; 9,288 cancellation invoices; 10,624 negative-quantity rows.
- **Cleaning decisions** (all logged in `preprocessing.clean_retail_data`):
  - Remove cancellation invoices (`InvoiceNo` starting with `C` — UCI's documented return mechanism): **9,288**
  - Remove negative quantities (returns/stock corrections): **1,336**
  - Remove null `CustomerID` (anonymous, cannot be segmented): **133,361**
  - Remove exact duplicate rows: **5,192**
  - Result: **541,909 → 392,732** transaction rows.
- **Derived**: `Amount = Quantity × UnitPrice`, `Year`, `Month`, `CountryCode`.

### Phase 2: Customer-Level Aggregation (RFM)
- **Recency**: days since last purchase (analysis date = day after max invoice).
- **Frequency**: unique invoice count per customer.
- **Monetary**: total `Amount` per customer.
- Plus `TotalUnitsSold`, `UniqueProducts`, `AvgPurchaseValue`, and a CLV proxy
  (`AOV × months × margin`).
- **4,339 unique customers** enter the analysis.
- Classic 1–5 RFM score binning + standard segment labels
  (Champions / Loyal / Potential Loyalists / Recent / At-Risk / Hibernating).

### Phase 3: K-Means Clustering
- `StandardScaler` on `[Recency, Frequency, Monetary]` (K-Means uses Euclidean
  distance, so unscaled features would let Monetary dominate).
- **Elbow method** (WCSS) + **silhouette score** cross-checked for K ∈ [2, 8].
- **Selected K = 4** (silhouette 0.616, best of {3,4,5,6}).
- Cluster profiling: mean/std RFM, size, and revenue contribution per cluster.
- 2-D PCA view (85.7% variance explained) for interpretation.

### Phase 4: Business Interpretation & Recommendations
Per-cluster tags and marketing actions, plus retention opportunities for lapsed
high-frequency spenders. All recommendations cite the computed metric that motivates them.

---

## 📈 Key Findings (Data-Driven)

| Metric | Value |
|--------|-------|
| **Clean transactions** | 392,732 |
| **Unique customers** | 4,339 |
| **Total transaction value** | $8,887,208.89 |
| **Mean purchase value** | $417.53 |
| **Mean CLV proxy (12-mo, 30% margin)** | $7,373.58 |
| **Selected K** | 4 (silhouette 0.616) |
| **PCA variance explained** | 85.7% |

### The 4 clusters

| Cluster | Customers | Share | Revenue share | Mean spend | Mean orders | Recency (days) | Interpretation |
|---------|-----------|-------|---------------|------------|-------------|----------------|----------------|
| **2** | 13 | 0.30% | **18.60%** | $127,188 | 82.7 | 7.4 | Active high-value — top-tier accounts to protect |
| **0** | 211 | 4.86% | **29.52%** | $12,435 | 22.0 | 15.7 | Active high-value — loyalty programme |
| **3** | 3,053 | 70.36% | **46.18%** | $1,344 | 3.7 | 43.9 | Recent low-engagement — cross-sell to lift frequency |
| **1** | 1,062 | 24.48% | 5.69% | $476 | 1.6 | 248.6 | Dormant low-spenders — discount reactivation |

*Numbers above are computed from the UCI Online Retail dataset in this repo —
not copied from any external source.*

---

## 💡 Business Recommendations

1. **Protect Cluster 2 (13 customers, 18.6% of revenue).** These are the top-tier
   accounts ($127k mean spend, ~83 orders, still active). Dedicated account management
   and early-access / exclusive offers — a small team's effort secures ~1 in 5 dollars of revenue.
2. **Grow Cluster 3's frequency (3,053 customers, 46.2% of revenue, 70% of the base).**
   Recent but low-engagement (3.7 orders, 44-day recency). Bundle complementary SKUs,
   set free-shipping thresholds, and push loyalty points to lift repeat-purchase rate.
3. **Re-activate Cluster 1 (1,062 customers, dormant at ~249 days).** Win-back email with
   a strong discount; goal of reactivating even 20% within 30 days recovers meaningful
   revenue from a currently 5.7% share.
4. **Scale Cluster 0 loyalty (211 customers, 29.5% of revenue).** High-frequency
   ($12.4k mean, 22 orders, 16-day recency). VIP tier, early-bird sales, and dedicated
   support lock in the second-largest revenue pool.

---

## 🧪 Testing & Quality

| Check | Result |
|-------|--------|
| Unit tests (`tests/`) | **35/35 passed** (synthetic fixtures with hand-computed expectations) |
| Clean-kernel notebook execution | ✅ 20/20 code cells, 0 errors |
| No hardcoded machine paths | ✅ `pathlib` + `config/settings.py` |
| Reproducible random seed | ✅ `RANDOM_SEED = 42` |
| No fabricated metrics | ✅ Every number computed from source |
| Secrets in source control | ✅ None — dataset is public domain, no API keys required |

---

## ⚠️ Limitations

- **12-month window** — a single year of data; multi-year history would give more stable
  recency/LTV signals.
- **No price- or quantity-level returns reconciliation** — cancellations are removed,
  but the net effect of returned goods on monetary value is not fully offset.
- **K-Means assumptions** — spherical, equal-variance clusters; silhouette is a heuristic,
  not a guarantee of business-meaningful groups.
- **CLV proxy is a heuristic** (`AOV × months × margin`), not a probabilistic BG/NBD / Gamma-Gamma model.
- **Right-skew in Monetary** — a handful of large accounts dominate; cluster 2 (13 customers)
  carries 18.6% of revenue, so a few outliers materially shape the top cluster.

---

## 🚀 Future Improvements

- **Probabilistic CLV**: fit BG/NBD + Gamma-Gamma (lifetimevalue library) for expected
  purchase count and monetary value.
- **Churn prediction**: label customers as active/dormant and train a gradient-boosted
  classifier to target the highest-risk segments.
- **Market basket / affinity**: co-purchase analysis to power the cross-sell actions above.
- **Automated refresh**: incremental pipeline that rebuilds the RFM table and re-scores
  customers on a schedule, alerting when cluster composition drifts.

---

## 📜 Requirements Traceability

See `docs/REQUIREMENTS_TRACEABILITY.md` for a line-by-line mapping of every task
requirement to its implementation and evidence in this project.

---

## 📄 License

This project is submitted as part of the Oasis Infobyte Data Analytics internship.  
Dataset license: Public domain (UCI Machine Learning Repository).  
Code in this repository: MIT License (unless otherwise noted).
