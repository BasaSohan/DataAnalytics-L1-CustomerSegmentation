"""
Central configuration for customer segmentation project.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
RAW_DATA = PROJECT_ROOT / 'data' / 'raw' / 'Online Retail.xlsx'
PROCESSED_DATA = PROJECT_ROOT / 'data' / 'processed' / 'retail_clean.parquet'
FIGURES_DIR = PROJECT_ROOT / 'outputs' / 'figures'
REPORTS_DIR = PROJECT_ROOT / 'outputs' / 'reports'

# Reproducibility
RANDOM_SEED = 42

# Dataset provenance
DATASET = {
    'name': 'UCI Online Retail',
    'source': 'archive.ics.uci.edu',
    'dataset_id': 352,
    'rows': 541909,  # raw rows
    'columns': 8,
    'license': 'Public domain (UCI ML Repository)',
    'notes': 'Transaction-level e-commerce data from a UK online retail from 2010. '
             'Cancellation invoices (C-prefixed InvoiceNo) represent returns. '
             'Negative quantities and null CustomerIDs are removed for segmentation.',
}