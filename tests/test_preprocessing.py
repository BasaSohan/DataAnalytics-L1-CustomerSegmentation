"""Unit tests for preprocessing module."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from preprocessing import (
    load_raw_data, compute_amount, validate_schema, check_data_quality,
    clean_retail_data, save_processed, load_processed
)


def test_compute_amount_creates_amount_column(raw_retail_df):
    """Amount = Quantity * UnitPrice for each row."""
    df = compute_amount(raw_retail_df)
    assert 'Amount' in df.columns
    # Row 0: 6 * 2.55 = 15.30
    assert df.loc[0, 'Amount'] == pytest.approx(15.30)
    # Row 1: 6 * 3.39 = 20.34
    assert df.loc[1, 'Amount'] == pytest.approx(20.34)
    # Row 8: negative qty -2 * 4.25 = -8.50
    assert df.loc[8, 'Amount'] == pytest.approx(-8.50)


def test_validate_schema_passes_on_expected_columns(raw_retail_df):
    """Schema valid when all expected columns present."""
    df = compute_amount(raw_retail_df)
    valid, issues = validate_schema(df)
    assert valid is True
    assert issues == []


def test_validate_schema_fails_on_missing_amount(raw_retail_df):
    """Missing derived Amount column is detected."""
    valid, issues = validate_schema(raw_retail_df)  # no compute_amount called
    assert valid is False
    assert any('Amount' in i for i in issues)


def test_check_data_quality_counts(raw_retail_df):
    """Quality report contains expected keys and counts."""
    df = compute_amount(raw_retail_df)
    q = check_data_quality(df)
    assert q['total_rows'] == 10
    assert q['cancellation_invoices'] == 1  # C536370
    assert q['negative_quantity'] == 1      # row 8 (536371)
    assert q['null_counts']['CustomerID'] == 1  # row 9 (536372)
    assert q['duplicate_rows'] == 0


def test_clean_retail_data_removes_cancellation_invoices(raw_retail_df):
    """InvoiceNo starting with 'C' are removed."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert not cleaned['InvoiceNo'].astype(str).str.startswith('C').any()
    assert len(cleaned) == 7  # 9 raw - 1 cancellation - 1 negative qty - 1 null CustomerID


def test_clean_retail_data_removes_negative_quantities(raw_retail_df):
    """Quantity < 0 rows are removed."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert (cleaned['Quantity'] > 0).all()


def test_clean_retail_data_removes_null_customerid(raw_retail_df):
    """Rows with null CustomerID are removed."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert cleaned['CustomerID'].notna().all()


def test_clean_retail_data_dtype_conversions(raw_retail_df):
    """Key columns converted to expected dtypes."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert pd.api.types.is_integer_dtype(cleaned['CustomerID'])
    assert pd.api.types.is_string_dtype(cleaned['InvoiceNo'])  # string (new 'str' dtype or object)
    assert pd.api.types.is_datetime64_any_dtype(cleaned['InvoiceDate'])


def test_clean_retail_data_derived_columns(raw_retail_df):
    """Year, Month, CountryCode derived columns exist."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert 'Year' in cleaned.columns
    assert 'Month' in cleaned.columns
    assert 'CountryCode' in cleaned.columns
    assert cleaned['Year'].iloc[0] == 2010
    assert cleaned['Month'].iloc[0] == 12
    assert cleaned['CountryCode'].iloc[0] == 'UN'  # 'UNITED KINGDOM' -> 'UN'


def test_save_and_load_processed(tmp_path, clean_retail_df):
    """Round-trip through parquet preserves data."""
    fpath = tmp_path / 'test.parquet'
    save_processed(clean_retail_df, fpath)
    loaded = load_processed(fpath)
    assert len(loaded) == len(clean_retail_df)
    assert list(loaded.columns) == list(clean_retail_df.columns)
    pd.testing.assert_frame_equal(loaded.reset_index(drop=True), clean_retail_df.reset_index(drop=True))


def test_clean_retail_data_standardises_strings(raw_retail_df):
    """Description and Country uppercased."""
    df = compute_amount(raw_retail_df)
    cleaned = clean_retail_data(df)
    assert cleaned['Description'].str.isupper().all()
    assert cleaned['Country'].str.isupper().all()

