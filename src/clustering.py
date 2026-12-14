"""
K-Means clustering for customer segmentation.

Implements:
- StandardScaler preprocessing
- Elbow method for optimal K selection (inertia)
- Silhouette score for cluster quality evaluation
- Comparison of multiple K configurations
- Cluster profiling by mean RFM
- PCA-based 2-D visualization
"""
import logging
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 100
sns.set_theme(style="whitegrid", palette="muted")


def prepare_features(rfm: pd.DataFrame, columns: list = None) -> Tuple[np.ndarray, "StandardScaler"]:
    """
    Standardise RFM features for clustering.

    Args:
        rfm: DataFrame with RFM columns
        columns: Columns to use (default: Recency, Frequency, Monetary)

    Returns:
        Tuple of (scaled_features_array, fitted_scaler)
    """
    if columns is None:
        columns = ['Recency', 'Frequency', 'Monetary']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[columns])
    logger.info(f"Features scaled: mean≈0, std≈1")
    return X_scaled, scaler


def find_optimal_k(X: np.ndarray, max_k: int = 10) -> Tuple[list, list]:
    """
    Apply Elbow Method and Silhouette analysis to find optimal K.

    Silhouette is only defined for K in [2, n_samples - 1]; K values beyond
    that are recorded as NaN so the caller can still plot/inspect the range.

    Returns:
        Tuple of (k_range, inertias, silhouettes)
    """
    n_samples = X.shape[0]
    inertias = []
    silhouettes = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
        labels = kmeans.fit_predict(X)
        inertias.append(kmeans.inertia_)
        if 2 <= k < n_samples:
            silhouettes.append(silhouette_score(X, labels))
        else:
            silhouettes.append(float('nan'))

    logger.info(f"Silhouette scores: {dict(zip(k_range, [round(s,3) if not np.isnan(s) else float('nan') for s in silhouettes]))}")
    return list(k_range), inertias, silhouettes


def evaluate_clustering(X: np.ndarray, k: int) -> dict:
    """
    Train K-Means with given K and return evaluation metrics.

    Returns dict with: inertia, silhouette, labels, cluster_centers
    """
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(X)

    return {
        'k': k,
        'inertia': kmeans.inertia_,
        'silhouette': silhouette_score(X, labels),
        'labels': labels,
        'cluster_centers': kmeans.cluster_centers_,
        'model': kmeans,
    }


def compare_configurations(X: np.ndarray, ks: list = None) -> pd.DataFrame:
    """
    Compare multiple K configurations side by side.

    Returns DataFrame with metrics for each K.
    """
    if ks is None:
        ks = [3, 4, 5]

    results = []
    for k in ks:
        r = evaluate_clustering(X, k)
        r['silhouette_per_cluster'] = silhouette_samples(X, r['labels']).tolist()
        results.append(r)

    df = pd.DataFrame([{k: r[k] for k in ['k', 'inertia', 'silhouette']} for r in results])
    logger.info(f"Comparison:\\n{df.to_string(index=False)}")
    return df, results


def predict_clusters(X: np.ndarray, k: int, scaler: StandardScaler = None) -> np.ndarray:
    """
    Fit K-Means and return cluster labels.

    If scaler provided, X should already be scaled.
    """
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(X)
    return labels, kmeans


def profile_clusters(rfm: pd.DataFrame, labels: np.ndarray, label_col: str = 'Cluster') -> pd.DataFrame:
    """
    Generate cluster profile table with mean RFM per cluster.

    Works whether CustomerID is an index column or a regular column.
    Returns DataFrame with mean/std Recency, Frequency, Monetary per cluster,
    plus count and share.
    """
    df = rfm.copy()
    df[label_col] = labels

    if 'CustomerID' not in df.columns:
        df = df.reset_index()
        if 'CustomerID' not in df.columns:
            df['CustomerID'] = range(len(df))

    profile = df.groupby(label_col).agg({
        'Recency': ['mean', 'std'],
        'Frequency': ['mean', 'std'],
        'Monetary': ['mean', 'std'],
        'CustomerID': 'count'
    })

    profile.columns = ['_'.join(c) for c in profile.columns]
    profile = profile.reset_index()
    profile['Share'] = profile['CustomerID_count'] / len(df) * 100
    profile = profile.sort_values('Monetary_mean', ascending=False)
    return profile


def plot_elbow(k_range: list, inertias: list, ax=None) -> plt.Axes:
    """Plot inertia (Within-Cluster Sum of Squares) vs K."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_range, inertias, 'bo-')
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Inertia (WCSS)')
    ax.set_title('Elbow Method for Optimal K')
    ax.grid(True, alpha=0.3)
    return ax


def plot_silhouette(k_range: list, silhouettes: list, ax=None) -> plt.Axes:
    """Plot silhouette score vs K."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_range, silhouettes, 'go-')
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Silhouette Score')
    ax.set_title('Silhouette Score for Cluster Quality')
    ax.grid(True, alpha=0.3)
    return ax


def plot_cluster_2d_pca(
    X: np.ndarray,
    labels: np.ndarray,
    title: str = 'Customer Segments (PCA)',
    ax=None
) -> plt.Axes:
    """
    Visualise clusters in 2-D PCA space.

    Returns the matplotlib axes object.
    """
    pca = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X)

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10', alpha=0.6, s=30)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    ax.set_title(title)
    plt.colorbar(scatter, label='Cluster')
    return ax


def plot_rfm_scatter(rfm: pd.DataFrame, labels: np.ndarray, col_x: str = 'Recency', col_y: str = 'Monetary') -> plt.Axes:
    """
    Scatter plot of two RFM variables coloured by cluster.
    """
    df = rfm.copy()
    df['Cluster'] = labels

    fig, ax = plt.subplots(figsize=(8, 6))
    for clust in sorted(df['Cluster'].unique()):
        c = df[df['Cluster'] == clust]
        ax.scatter(c[col_x], c[col_y], label=f'Cluster {clust} (n={len(c)})', alpha=0.6, s=40)

    ax.set_xlabel(f'{col_x}')
    ax.set_ylabel(f'{col_y}')
    ax.set_title(f'{col_y} vs {col_x} by Cluster')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    return ax


def plot_cluster_size(profile: pd.DataFrame, ax=None) -> plt.Axes:
    """Bar chart of number of customers per cluster."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))

    orders = profile.sort_values('Cluster')
    ax.bar(orders['Cluster'].astype(str), orders['CustomerID_count'], color='steelblue')
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Number of Customers')
    ax.set_title('Customers per Cluster')
    for i, (c, n) in enumerate(zip(orders['Cluster'], orders['CustomerID_count'])):
        ax.annotate(str(n), (i, n), ha='center', va='bottom')
    return ax


def calculate_cluster_revenue_contribution(
    rfm: pd.DataFrame,
    labels: np.ndarray
) -> pd.DataFrame:
    """
    Calculate revenue share percentage per cluster.

    Returns DataFrame with Cluster, TotalRevenue, RevenueShare, MeanRevenue.
    """
    df = rfm.copy()
    df['Cluster'] = labels
    contrib = df.groupby('Cluster')['Monetary'].agg(['sum', 'mean', 'count']).reset_index()
    contrib.columns = ['Cluster', 'TotalRevenue', 'MeanRevenue', 'CustomerCount']
    contrib['RevenueShare'] = contrib['TotalRevenue'] / contrib['TotalRevenue'].sum() * 100
    contrib = contrib.sort_values('RevenueShare', ascending=False)
    return contrib


if __name__ == '__main__':
    from pathlib import Path
    from preprocessing import clean_retail_data, load_raw_data, compute_amount

    RAW = Path('data/raw/Online Retail.xlsx')
    df = compute_amount(load_raw_data(RAW))
    df_clean = clean_retail_data(df)
    save_processed(df_clean, Path('data/processed/retail_clean.parquet'))

    from rfm_analysis import build_rfm_table, assign_rfm_scores

    rfm = build_rfm_table(df_clean)
    rfm_scored = assign_rfm_scores(rfm)

    X, scaler = prepare_features(rfm_scored)

    # Elbow analysis
    k_vals, inertias, sils = find_optimal_k(X, max_k=8)

    # Compare K=3,4,5
    comparison, results = compare_configurations(X, [3, 4, 5])

    # Select K=4 as reasonable (example)
    best_K = 4
    labels, model = predict_clusters(X, best_K)
    rfm_scored['Cluster'] = labels

    profile = profile_clusters(rfm_scored[['Recency', 'Frequency', 'Monetary', 'CustomerID']], labels)
    print(profile)