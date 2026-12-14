"""
Unit tests for the RFM analysis module.

Hand-calculated expectations for the 4-customer fixture (analysis date 2010-12-16):

  CustomerID | Recency | Frequency | Monetary
  13047      |   1     |     3     |   62.68
  17850      |   6     |     2     |   35.64
  16856      |  45     |     1     |   20.00
  12583      |  76     |     1     |   15.30

RFM scoring (5 equal-width bins, ascending bins):
  Recency   bins [0,16,31,46,61,77]    labels [5,4,3,2,1]  (low days = high score)
  Frequency bins [0,1.4,1.8,2.2,2.6,4] labels [1,2,3,4,5]
  Monetary  bins [14.3,23.78,33.25,42.73,52.20,63.68]      labels [1,2,3,4,5]

  R_score: 13047=5, 17850=5, 16856=3, 12583=1
  F_score: 13047=5, 17850=3, 12583=1, 16856=1
  M_score: 13047=5, 17850=3, 12583=1, 16856=1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from rfm_analysis import (
    calculate_recency, calculate_frequency, calculate_monetary,
    build_rfm_table, calculate_customer_lifetime_value, get_rfm_percentiles,
    assign_rfm_scores, segment_customers
)

ANALYSIS_DATE = pd.Timestamp('2010-12-16')


def test_calculate_recency_hand_calculated(clean_retail_df):
    """Recency = ANALYSIS_DATE - last purchase per customer."""
    recency = calculate_recency(clean_retail_df, ANALYSIS_DATE)
    assert recency.loc[13047] == 1   # last purchase 2010-12-15
    assert recency.loc[17850] == 6   # last purchase 2010-12-10
    assert recency.loc[16856] == 45  # last purchase 2010-11-01
    assert recency.loc[12583] == 76  # last purchase 2010-10-01
    assert len(recency) == 4


def test_calculate_recency_default_analysis_date(clean_retail_df):
    """Default analysis date = day after max InvoiceDate -> all recencies >= 0."""
    recency = calculate_recency(clean_retail_df)
    # max date 2010-12-15 + 1 day = 2010-12-16 -> 13047 (last 2010-12-15) = 1 day
    assert recency.loc[13047] == 1
    assert (recency >= 0).all()


def test_calculate_frequency_hand_calculated(clean_retail_df):
    """Frequency = unique invoice count per customer."""
    freq = calculate_frequency(clean_retail_df)
    assert freq.loc[13047] == 3
    assert freq.loc[17850] == 2
    assert freq.loc[12583] == 1
    assert freq.loc[16856] == 1


def test_calculate_monetary_hand_calculated(clean_retail_df):
    """Monetary = sum of Amount per customer."""
    mon = calculate_monetary(clean_retail_df)
    assert mon.loc[17850] == pytest.approx(35.64)
    assert mon.loc[13047] == pytest.approx(62.68)
    assert mon.loc[16856] == pytest.approx(20.00)
    assert mon.loc[12583] == pytest.approx(15.30)


def test_build_rfm_table_columns_and_index(clean_retail_df):
    """RFM table: CustomerID index, expected 6 columns, one row per customer."""
    rfm = build_rfm_table(clean_retail_df, analysis_date=ANALYSIS_DATE)
    assert rfm.index.name == 'CustomerID'
    assert len(rfm) == 4
    assert list(rfm.columns) == [
        'Recency', 'Frequency', 'Monetary', 'TotalUnitsSold', 'UniqueProducts', 'AvgPurchaseValue'
    ]


def test_build_rfm_table_values(clean_retail_df):
    """RFM values match hand calculations."""
    rfm = build_rfm_table(clean_retail_df, analysis_date=ANALYSIS_DATE)
    assert rfm.loc[17850, 'TotalUnitsSold'] == 12       # 6 + 6
    assert rfm.loc[13047, 'TotalUnitsSold'] == 20        # 8 + 6 + 6
    assert rfm.loc[17850, 'UniqueProducts'] == 2
    assert rfm.loc[13047, 'UniqueProducts'] == 3
    assert rfm.loc[17850, 'AvgPurchaseValue'] == pytest.approx(17.82)  # 35.64 / 2
    assert rfm.loc[13047, 'AvgPurchaseValue'] == pytest.approx(20.893333)


def test_calculate_customer_lifetime_value_formula(clean_retail_df, rfm_table):
    """LTV proxy = AOV * Frequency * months * margin = Monetary * months * margin."""
    ltv = calculate_customer_lifetime_value(clean_retail_df, rfm_table, avg_margin=0.3, months_to_lifetime=12)
    # 17850: 35.64 * 12 * 0.3 = 128.304
    assert ltv.loc[17850] == pytest.approx(128.30, abs=0.01)
    # 13047: 62.68 * 12 * 0.3 = 225.648
    assert ltv.loc[13047] == pytest.approx(225.65, abs=0.01)


def test_get_rfm_percentiles_shape(rfm_table):
    """Percentile cutoff table has (n_percentiles, 3) shape."""
    cuts = get_rfm_percentiles(rfm_table, percentiles=[20, 40, 60, 80])
    assert cuts.shape == (4, 3)
    assert list(cuts.index) == ['20th', '40th', '60th', '80th']
    assert list(cuts.columns) == ['Recency', 'Frequency', 'Monetary']
    # Cutoffs must be non-decreasing across percentiles (use is_monotonic_increasing for pandas 3.x compat)
    assert cuts['Recency'].is_monotonic_increasing


def test_assign_rfm_scores_recency_direction(clean_retail_df):
    """Recency: lowest days get score 5, highest days get score 1."""
    rfm = build_rfm_table(clean_retail_df, analysis_date=ANALYSIS_DATE)
    scored = assign_rfm_scores(rfm)
    assert scored.loc[13047, 'R_score'] == 5   # 1 day  (in first bin)
    assert scored.loc[17850, 'R_score'] == 5   # 6 days (in first bin)
    assert scored.loc[16856, 'R_score'] == 3   # 45 days
    assert scored.loc[12583, 'R_score'] == 1   # 76 days


def test_assign_rfm_scores_frequency_direction(rfm_table):
    """Frequency: most orders get score 5, fewest get score 1."""
    scored = assign_rfm_scores(rfm_table)
    assert scored.loc[13047, 'F_score'] == 5   # 3 orders
    assert scored.loc[17850, 'F_score'] == 3   # 2 orders
    assert scored.loc[12583, 'F_score'] == 1   # 1 order
    assert scored.loc[16856, 'F_score'] == 1   # 1 order


def test_assign_rfm_scores_monetary_direction(rfm_table):
    """Monetary: highest spend gets score 5, lowest gets score 1."""
    scored = assign_rfm_scores(rfm_table)
    assert scored.loc[13047, 'M_score'] == 5   # 62.68
    assert scored.loc[17850, 'M_score'] == 3   # 35.64
    assert scored.loc[16856, 'M_score'] == 1   # 20.00
    assert scored.loc[12583, 'M_score'] == 1   # 15.30


def test_assign_rfm_scores_all_in_1_to_5(rfm_table):
    """All score columns contain only integers 1-5."""
    scored = assign_rfm_scores(rfm_table)
    for col in ['R_score', 'F_score', 'M_score']:
        assert scored[col].between(1, 5).all(), f'{col} out of range'


def test_segment_customers_champions(clean_retail_df):
    """Customer with R=F=M scores of 5 lands in Champions."""
    rfm = build_rfm_table(clean_retail_df, analysis_date=ANALYSIS_DATE)
    segmented = segment_customers(assign_rfm_scores(rfm))
    assert segmented.loc[13047, 'Segment'] == 'Champions'


def test_segment_customers_creates_segment_column(rfm_table):
    """Segment column exists, no NaN, labels from known vocabulary."""
    segmented = segment_customers(assign_rfm_scores(rfm_table))
    assert 'Segment' in segmented.columns
    assert segmented['Segment'].notna().all()
    assert set(segmented['Segment'].unique()).issubset({
        'Champions', 'Loyal Customers', 'Potential Loyalists', 'Recent Customers',
        'At Risk', 'Cannot Lose Them', 'Hibernating', 'Others'
    })
