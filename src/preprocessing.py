"""
Data loading, validation, and preprocessing for customer segmentation analysis.

Implements all data cleaning rules from the UCI Online Retail dataset specification:
- Load Excel file
- Compute missing 'Amount' column (Q * UnitPrice)
- Remove cancellation invoices (InvoiceNo starting with 'C')
- Remove negative quantities (returns, stock corrections)
- Remove rows with missing CustomerID
- Deduplicate
- Parse dates correctly (UK DD/MM/YYYY format handled by openpyxl)
"""
from pathlib import Path
from typing import Tuple
import logging
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EXPECTED_COLUMNS = ['InvoiceNo', 'StockCode', 'Description', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID', 'Country']


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """
    Load the UCI Online Retail Excel file.

    The file uses UK date format - openpyxl parses this automatically.
    """
    logger.info(f"Loading raw data from {filepath}")
    df = pd.read_excel(filepath)
    logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    return df


def compute_amount(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute transaction amount as Quantity × UnitPrice.

    The UCI dataset does not provide an Amount column.
    """
    df = df.copy()
    df['Amount'] = df['Quantity'] * df['UnitPrice']
    return df


def validate_schema(df: pd.DataFrame) -> Tuple[bool, list]:
    """Check that all expected columns exist."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    issues = []
    if 'Amount' not in df.columns:
        issues.append("Missing derived column 'Amount'")
    if missing:
        issues.append(f"Missing columns: {missing}")
    valid = len(issues) == 0
    if valid:
        logger.info("Schema validation passed")
    else:
        logger.warning(f"Schema issues: {issues}")
    return valid, issues


def check_data_quality(df: pd.DataFrame) -> dict:
    """Generate a data quality report."""
    report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'null_counts': df.isnull().sum().to_dict(),
        'duplicate_rows': int(df.duplicated().sum()),
        'negative_quantity': int((df['Quantity'] < 0).sum()),
        'cancellation_invoices': int(df['InvoiceNo'].astype(str).str.startswith('C').sum()),
        'memory_mb': round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }
    logger.info(f"Quality check: {report['total_rows']:,} rows, "
                f"{report['duplicate_rows']} duplicates, "
                f"{report['null_counts'].get('CustomerID', 0):,} null CustomerIDs, "
                f"{report['cancellation_invoices']:,} cancellation invoices, "
                f"{report['negative_quantity']:,} negative-quantity rows")
    return report


def clean_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply production-grade cleaning:

    1. Add Amount = Quantity × UnitPrice
    2. Convert CustomerID to integer (after dropping nulls)
    3. Remove cancellation invoices (InvoiceNo starts with 'C')
    4. Remove negative quantities (these are returns/cancellations)
    5. Remove rows with null CustomerID (anonymous customers can't be segmented)
    6. Drop duplicates
    7. Standardise Description capitalization
    8. Parse InvoiceDate to datetime (already parsed by openpyxl)
    """
    cleaned = df.copy()
    logger.info("Starting data cleaning...")

    # Step 1: Add Amount
    cleaned['Amount'] = cleaned['Quantity'] * cleaned['UnitPrice']

    # Step 2: Convert CustomerID to proper int (drop nulls first)
    initial_rows = len(cleaned)

    # Step 3: Remove cancellation invoices (C-prefixed InvoiceNo is a return)
    cancelled = cleaned['InvoiceNo'].astype(str).str.startswith('C').sum()
    logger.info(f"Removing {cancelled:,} cancellation invoices")
    cleaned = cleaned[~cleaned['InvoiceNo'].astype(str).str.startswith('C')]

    # Step 4: Remove negative quantities (returns/corrections)
    neg_qty = (cleaned['Quantity'] < 0).sum()
    logger.info(f"Removing {neg_qty:,} negative quantity rows")
    cleaned = cleaned[cleaned['Quantity'] > 0]

    # Step 5: Remove missing CustomerID
    null_cust = cleaned['CustomerID'].isna().sum()
    logger.info(f"Removing {null_cust:,} rows with null CustomerID")
    cleaned = cleaned.dropna(subset=['CustomerID'])

    # Step 6: Deduplicate
    dupes = cleaned.duplicated().sum()
    if dupes:
        logger.info(f"Removing {dupes:,} duplicate rows")
        cleaned = cleaned.drop_duplicates()

    # Step 7: Ensure correct dtypes
    cleaned['CustomerID'] = cleaned['CustomerID'].astype(int)
    cleaned['InvoiceNo'] = cleaned['InvoiceNo'].astype(str)
    cleaned['StockCode'] = cleaned['StockCode'].astype(str)
    cleaned['InvoiceDate'] = pd.to_datetime(cleaned['InvoiceDate'])
    cleaned['Description'] = cleaned['Description'].fillna('UNKNOWN').str.upper()
    cleaned['Country'] = cleaned['Country'].str.upper()

    # Derived columns
    cleaned['Year'] = cleaned['InvoiceDate'].dt.year
    cleaned['Month'] = cleaned['InvoiceDate'].dt.month
    cleaned['CountryCode'] = cleaned['Country'].str[:2]  # First 2 chars for region

    final_rows = len(cleaned)
    logger.info(f"Cleaning complete: {initial_rows:,} -> {final_rows:,} rows ({initial_rows-final_rows:,} removed)")
    return cleaned


def save_processed(df: pd.DataFrame, filepath: Path) -> None:
    """Save cleaned DataFrame to parquet."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(filepath, index=False)
    logger.info(f"Saved {len(df):,} rows to {filepath}")


def load_processed(filepath: Path) -> pd.DataFrame:
    """Load processed parquet."""
    logger.info(f"Loading {filepath}")
    return pd.read_parquet(filepath)