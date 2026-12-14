"""
Shared fixtures for the Customer Segmentation test suite.

Fixtures build small synthetic DataFrames with hand-computable values so
every assertion is a real, verifiable expectation — never a fabricated number.

Date convention: all InvoiceDate values in this suite are midnight (date-only),
so recency = ANALYSIS_DATE - last_purchase yields whole days with no sub-day
rounding surprises.

Reference analysis date for recency in this suite: 2010-12-16.

4-customer RFM (hand-computed from clean_retail_df):

  CustomerID | Recency | Frequency | Monetary
  13047      |    1    |     3     |   62.68
  17850      |    6    |     2     |   35.64
  16856      |   45    |     1     |   20.00
  12583      |   76    |     1     |   15.30

RFM score bins (ascending pd.cut, step = (max-min)/5):
  Recency   bins [0, 15, 30, 45, 60, 77]   labels [5,4,3,2,1]  (low = high score)
  Frequency bins [0, 1.4, 1.8, 2.2, 2.6, 4] labels [1,2,3,4,5]
  Monetary  bins [14.3, 24.776, 34.252, 43.728, 53.204, 63.68] labels [1,2,3,4,5]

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

ANALYSIS_DATE = pd.Timestamp('2010-12-16')


@pytest.fixture
def raw_retail_df() -> pd.DataFrame:
    """
    Raw-style DataFrame mimicking UCI Online Retail structure.
    10 rows: 7 valid, 1 cancellation, 1 negative qty, 1 null CustomerID.
    Row indices (0-based):
      0-5: valid transactions
      6:   536373 (4th customer, valid)
      7:   C536370 (cancellation - C-prefixed)
      8:   536371 (negative quantity)
      9:   536372 (null CustomerID)
    """
    rows = [
        dict(InvoiceNo='536365', StockCode='85123A', Description='WHITE HANGING HEART',
             Quantity=6, InvoiceDate='2010-12-01', UnitPrice=2.55, CustomerID=17850, Country='United Kingdom'),
        dict(InvoiceNo='536366', StockCode='71053', Description='WHITE METAL LANTERN',
             Quantity=6, InvoiceDate='2010-12-10', UnitPrice=3.39, CustomerID=17850, Country='United Kingdom'),
        dict(InvoiceNo='536367', StockCode='84406B', Description='CREAM CUPID HEARTS',
             Quantity=8, InvoiceDate='2010-12-05', UnitPrice=2.75, CustomerID=13047, Country='United Kingdom'),
        dict(InvoiceNo='536368', StockCode='84029G', Description='KNITTED UNION FLAG',
             Quantity=6, InvoiceDate='2010-12-15', UnitPrice=3.39, CustomerID=13047, Country='United Kingdom'),
        dict(InvoiceNo='536369', StockCode='84029E', Description='RED WOOLLY HOTTIE',
             Quantity=6, InvoiceDate='2010-12-15', UnitPrice=3.39, CustomerID=13047, Country='United Kingdom'),
        dict(InvoiceNo='536370', StockCode='22752', Description='SET 7 BABUSHKA NESTING BOXES',
             Quantity=2, InvoiceDate='2010-10-01', UnitPrice=7.65, CustomerID=12583, Country='United Kingdom'),
        dict(InvoiceNo='536373', StockCode='23174', Description='PACK OF 20 BROWN PAPER BAGS',
             Quantity=4, InvoiceDate='2010-11-01', UnitPrice=5.00, CustomerID=16856, Country='United Kingdom'),
        # Row 7: Cancellation invoice (C-prefixed) - removed by clean_retail_data
        dict(InvoiceNo='C536370', StockCode='22752', Description='SET 7 BABUSHKA NESTING BOXES',
             Quantity=2, InvoiceDate='2010-10-01', UnitPrice=7.65, CustomerID=12583, Country='United Kingdom'),
        # Row 8: Negative quantity - removed by clean_retail_data
        dict(InvoiceNo='536371', StockCode='22753', Description='GLASS STAR FROSTED',
             Quantity=-2, InvoiceDate='2010-12-01', UnitPrice=4.25, CustomerID=12583, Country='United Kingdom'),
        # Row 9: Null CustomerID - removed by clean_retail_data
        dict(InvoiceNo='536372', StockCode='22754', Description='PACK OF 72 RETROSPOT CAKE CASES',
             Quantity=6, InvoiceDate='2010-12-01', UnitPrice=3.50, CustomerID=np.nan, Country='United Kingdom'),
    ]
    df = pd.DataFrame(rows)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df


@pytest.fixture
def clean_retail_df() -> pd.DataFrame:
    """
    Cleaned transaction DataFrame: 7 valid rows, 4 customers, date-only timestamps.

    Customer 17850: 2 invoices (536365, 536366), last 2010-12-10, Amount = 15.30+20.34 = 35.64
    Customer 13047: 3 invoices (536367, 536368, 536369), last 2010-12-15, Amount = 22.00+20.34+20.34 = 62.68
    Customer 12583: 1 invoice  (536370),             last 2010-10-01, Amount = 15.30
    Customer 16856: 1 invoice  (536373),             last 2010-11-01, Amount = 20.00

    Recency vs ANALYSIS_DATE 2010-12-16:
        17850 → 6 days,  13047 → 1 day,  16856 → 45 days,  12583 → 76 days
    """
    rows = [
        dict(InvoiceNo='536365', StockCode='85123A', Description='WHITE HANGING HEART',
             Quantity=6, InvoiceDate='2010-12-01', UnitPrice=2.55, CustomerID=17850,
             Country='United Kingdom', Amount=15.30),
        dict(InvoiceNo='536366', StockCode='71053', Description='WHITE METAL LANTERN',
             Quantity=6, InvoiceDate='2010-12-10', UnitPrice=3.39, CustomerID=17850,
             Country='United Kingdom', Amount=20.34),
        dict(InvoiceNo='536367', StockCode='84406B', Description='CREAM CUPID HEARTS',
             Quantity=8, InvoiceDate='2010-12-05', UnitPrice=2.75, CustomerID=13047,
             Country='United Kingdom', Amount=22.00),
        dict(InvoiceNo='536368', StockCode='84029G', Description='KNITTED UNION FLAG',
             Quantity=6, InvoiceDate='2010-12-15', UnitPrice=3.39, CustomerID=13047,
             Country='United Kingdom', Amount=20.34),
        dict(InvoiceNo='536369', StockCode='84029E', Description='RED WOOLLY HOTTIE',
             Quantity=6, InvoiceDate='2010-12-15', UnitPrice=3.39, CustomerID=13047,
             Country='United Kingdom', Amount=20.34),
        dict(InvoiceNo='536370', StockCode='22752', Description='SET 7 BABUSHKA NESTING BOXES',
             Quantity=2, InvoiceDate='2010-10-01', UnitPrice=7.65, CustomerID=12583,
             Country='United Kingdom', Amount=15.30),
        dict(InvoiceNo='536373', StockCode='23174', Description='PACK OF 20 BROWN PAPER BAGS',
             Quantity=4, InvoiceDate='2010-11-01', UnitPrice=5.00, CustomerID=16856,
             Country='United Kingdom', Amount=20.00),
    ]
    df = pd.DataFrame(rows)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['CustomerID'] = df['CustomerID'].astype(int)
    df['InvoiceNo'] = df['InvoiceNo'].astype(str)
    df['StockCode'] = df['StockCode'].astype(str)
    df['Description'] = df['Description'].str.upper()
    df['Country'] = df['Country'].str.upper()
    return df


@pytest.fixture
def rfm_table(clean_retail_df) -> pd.DataFrame:
    """RFM table built with the suite reference analysis date."""
    from rfm_analysis import build_rfm_table
    return build_rfm_table(clean_retail_df, analysis_date=ANALYSIS_DATE)


@pytest.fixture
def scored_rfm(rfm_table) -> pd.DataFrame:
    """RFM table with 1-5 scores assigned."""
    from rfm_analysis import assign_rfm_scores
    return assign_rfm_scores(rfm_table)


@pytest.fixture
def scaled_features(rfm_table) -> tuple:
    """Scaled feature matrix and fitted StandardScaler (4 × 3)."""
    from clustering import prepare_features
    return prepare_features(rfm_table)
