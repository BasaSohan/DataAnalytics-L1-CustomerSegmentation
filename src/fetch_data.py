#!/usr/bin/env python3
"""
Download the UCI Online Retail dataset.

Usage:
    python src/fetch_data.py
"""
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / 'data' / 'raw'

def fetch() -> Path:
    url = 'https://archive.ics.uci.edu/static/public/352/online+retail.zip'
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_file = DATA_DIR / 'online_retail.zip'
    print(f'Downloading from {url} ...')
    urllib.request.urlretrieve(url, out_file)
    print(f'Saved {out_file.stat().st_size / 1e6:.1f} MB')

    # Extract
    import zipfile
    with zipfile.ZipFile(out_file) as z:
        z.extractall(DATA_DIR)
    print('Extracted')

    excel_file = DATA_DIR / 'Online Retail.xlsx'
    print(f'Ready: {excel_file}')
    return excel_file

if __name__ == '__main__':
    fetch()