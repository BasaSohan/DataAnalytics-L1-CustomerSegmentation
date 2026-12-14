"""
RFM (Recency, Frequency, Monetary) analysis module.

Calculates customer-level RFM scores and related metrics for segmentation:
- Recency: days since last purchase relative to analysis date
- Frequency: count of transactions (orders)
- Monetary: total spending

Also provides:
- Average Purchase Value (APV) per customer
- Lifetime Value (LTV) proxies using frequency-based modelling
- Customer-level aggregation
"""
from datetime import datetime
from typing import Optional, Tuple
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def calculate_recency(df: pd.DataFrame, analysis_date: Optional[datetime] = None) -> pd.Series:
    """
    Calculate days since last purchase for each customer.

    Args:
        df: Transaction-level DataFrame with InvoiceDate and CustomerID
        analysis_date: Reference date (defaults to max date + 1 day)

    Returns:
        Series of recency in days, index = CustomerID
    """
    if analysis_date is None:
        analysis_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

    last_purchase = df.groupby('CustomerID')['InvoiceDate'].max()
    recency = (analysis_date - last_purchase).dt.days
    logger.info(f"Recency range: {recency.min()}-{recency.max()} days")
    return recency


def calculate_frequency(df: pd.DataFrame) -> pd.Series:
    """
    Calculate number of transactions (orders) per customer.

    Returns:
        Series of frequency counts, index = CustomerID
    """
    frequency = df.groupby('CustomerID')['InvoiceNo'].nunique()
    logger.info(f"Frequency range: {frequency.min()}-{frequency.max()} transactions")
    return frequency


def calculate_monetary(df: pd.DataFrame) -> pd.Series:
    """
    Calculate total spending (Amount sum) per customer.

    Returns:
        Series of monetary value, index = CustomerID
    """
    monetary = df.groupby('CustomerID')['Amount'].sum()
    logger.info(f"Monetary range: ${monetary.min():,.2f}-${monetary.max():,.2f}")
    return monetary


def build_rfm_table(df: pd.DataFrame, analysis_date: Optional[datetime] = None) -> pd.DataFrame:
    """
    Build customer-level RFM table.

    Args:
        df: Transaction DataFrame with CustomerID, InvoiceDate, InvoiceNo, Amount
        analysis_date: Reference date for Recency (default: day after last invoice)

    Returns:
        DataFrame indexed by CustomerID with columns: Recency, Frequency, Monetary,
        AvgPurchaseValue, TotalUnitsSold, UniqueProducts
    """
    logger.info("Building RFM table...")

    recency = calculate_recency(df, analysis_date)
    frequency = calculate_frequency(df)
    monetary = calculate_monetary(df)

    # Additional metrics
    total_units = df.groupby('CustomerID')['Quantity'].sum()
    total_value = df.groupby('CustomerID')['Amount'].sum()
    unique_products = df.groupby('CustomerID')['StockCode'].nunique()
    num_orders = df.groupby('CustomerID')['InvoiceNo'].nunique()

    rfm = pd.DataFrame({
        'CustomerID': recency.index,
        'Recency': recency.values,
        'Frequency': frequency.values,
        'Monetary': monetary.values,
        'TotalUnitsSold': total_units.values,
        'UniqueProducts': unique_products.values,
    })
    rfm = rfm.set_index('CustomerID')

    # Average Purchase Value
    rfm['AvgPurchaseValue'] = rfm['Monetary'] / rfm['Frequency']

    logger.info(f"RFM table built: {len(rfm):,} customers")
    return rfm


def calculate_customer_lifetime_value(
    df: pd.DataFrame,
    rfm: pd.DataFrame,
    avg_margin: float = 0.3,
    months_to_lifetime: int = 12
) -> pd.Series:
    """
    Estimate Customer Lifetime Value using the RFM metrics.

    A simple heuristic: LTV = AOV × Frequency × months_to_lifetime × margin

    More sophisticated models exist, but this captures the key drivers:
    - Higher frequency = more future orders
    - Higher monetary = higher spend per order
    """
    aov = rfm['Monetary'] / rfm['Frequency']  # avg order value per customer
    ltv = aov * rfm['Frequency'] * months_to_lifetime * avg_margin
    return ltv.round(2)


def get_rfm_percentiles(rfm: pd.DataFrame, percentiles: list = None) -> pd.DataFrame:
    """
    Calculate percentiles for RFM columns for scoring.

    Args:
        rfm: RFM table
        percentiles: List of percentiles (default: 20, 40, 60, 80)

    Returns:
        DataFrame with percentile cutoffs per column
    """
    if percentiles is None:
        percentiles = [20, 40, 60, 80]
    cols = ['Recency', 'Frequency', 'Monetary']
    cuts = {}
    for col in cols:
        cuts[col] = np.percentile(rfm[col], percentiles)
    return pd.DataFrame(cuts, index=[f'{p}th' for p in percentiles])


def assign_rfm_scores(
    rfm: pd.DataFrame,
    method: str = 'percentile',
    descending_recency: bool = True
) -> pd.DataFrame:
    """
    Assign RFM scores (1-5) using percentile-based binning.

    Higher Recency score = more recent (lower days = better)
    Higher Frequency score = more orders
    Higher Monetary score = higher spend

    Args:
        rfm: RFM table
        method: 'percentile' (default) or 'quantile'
        descending_recency: If True, lower Recency days get higher score

    Returns:
        DataFrame with added R_Recency, F_Frequency, M_Monetary score columns
    """
    df = rfm.copy()

    # Scoring direction: Recency is "lower days is better" so the lowest bin
    # gets the top score (5). Frequency and Monetary are "higher is better" so
    # the highest bin gets the top score (5). pd.cut bins are always ascending,
    # so the label vector encodes which end of the range maps to the best score.
    recency_inverted = descending_recency  # default True -> low recency => high score
    label_map = {
        'Recency': [5, 4, 3, 2, 1] if recency_inverted else [1, 2, 3, 4, 5],
        'Frequency': [1, 2, 3, 4, 5],
        'Monetary': [1, 2, 3, 4, 5],
    }
    for col in ['Recency', 'Frequency', 'Monetary']:
        lower = df[col].min()
        upper = df[col].max()
        step = (upper - lower) / 5
        df[f'{col[0]}_score'] = pd.cut(
            df[col],
            bins=[lower - 1, lower + step, lower + 2*step, lower + 3*step, lower + 4*step, upper + 1],
            labels=label_map[col],
            include_lowest=True
        ).astype('int8')  # cast away the ordered-categorical so numeric comparisons work
    return df


def segment_customers(
    rfm: pd.DataFrame,
    score_threshold: int = 4
) -> pd.DataFrame:
    """
    Create business-meaningful segment labels based on RFM scores.

    Segments identified using standard RFM terminology:
    - Champions: High monetary, high frequency, low recency
    - Loyal Customers: High frequency, high monetary
    - Potential Loyalists: Low recency, medium frequency
    - Recent Customers: Low recency, low frequency
    - At Risk: High frequency, high monetary, but higher recency
    - Cannot Lose Them: Very high monetary, high frequency
    - Hibernating: Low frequency, low monetary, high recency
    """
    df = rfm.copy()

    conditions = [
        (df['M_score'] >= score_threshold) & (df['F_score'] >= score_threshold) & (df['R_score'] >= score_threshold),
        (df['F_score'] >= score_threshold) & (df['M_score'] >= score_threshold),
        (df['R_score'] >= score_threshold) & (df['F_score'] < score_threshold),
        (df['R_score'] >= score_threshold) & (df['F_score'] >= score_threshold - 1),
        (df['R_score'] < score_threshold) & (df['M_score'] >= score_threshold),
        (df['M_score'] >= score_threshold + 1) & (df['F_score'] >= score_threshold),
        ((df['M_score'] < score_threshold - 1) | (df['F_score'] < score_threshold - 1)) & (df['R_score'] < score_threshold - 1),
    ]
    labels = [
        'Champions',
        'Loyal Customers',
        'Potential Loyalists',
        'Recent Customers',
        'At Risk',
        'Cannot Lose Them',
        'Hibernating'
    ]
    df['Segment'] = np.select(conditions, labels, default='Others')

    # Log segment sizes
    segment_counts = df['Segment'].value_counts()
    logger.info(f"Segment sizes:\\n{segment_counts.to_string()}")
    return df


if __name__ == '__main__':
    from pathlib import Path
    from preprocessing import clean_retail_data, load_raw_data

    RAW = Path('data/raw/Online Retail.xlsx')
    df = compute_amount(load_raw_data(RAW))
    df_clean = clean_retail_data(df)
    save_processed(df_clean, Path('data/processed/retail_clean.parquet'))

    rfm = build_rfm_table(df_clean)
    rfm_scores = assign_rfm_scores(rfm)
    rfm_segmented = segment_customers(rfm_scores)
    print(rfm_segmented.groupby('Segment').agg({'Recency':'mean', 'Frequency':'mean', 'Monetary':'mean'}))