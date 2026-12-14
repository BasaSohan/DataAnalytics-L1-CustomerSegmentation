"""
Publication-grade visualizations for customer segmentation EDA.

All functions produce static PNG figures with:
- Clear titles, axis labels, legends
- Consistent brand-neutral palette
- Data-driven annotations
- No pure black text (accessible contrast)
"""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Consistent style
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['figure.dpi'] = 150
sns.set_theme(style="whitegrid", palette="muted")

COLORS = {
    'primary': '#2b5c8f', 'secondary': '#d95f02', 'tertiary': '#7570b3',
    'success': '#1b9e77', 'warning': '#d97706', 'danger': '#dc2626',
    'neutral': '#666666', 'bar_colors': ['#2b5c8f', '#417bb8', '#5b98db', '#7db5e8', '#a3d0f5']
}


def save_fig(fig, filepath: Path, close: bool = True):
    """Save figure with tight bounding box."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filepath, bbox_inches='tight', dpi=150)
    if close:
        plt.close(fig)


def plot_elbow(k_range, inertias, output_path: Path):
    """Elbow plot for K selection."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_range, inertias, 'bo-', linewidth=2, markersize=6)
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Inertia (WCSS)')
    ax.set_title('Elbow Method: Optimal K Selection', fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)
    save_fig(fig, output_path)


def plot_silhouette(k_range, silhouettes, output_path: Path):
    """Silhouette score curve for cluster quality."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_range, silhouettes, 'go-', linewidth=2, markersize=6)
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Silhouette Score')
    ax.set_title('Silhouette Score: Cluster Quality', fontweight='bold', pad=15)
    ax.grid(True, alpha=0.3)
    max_idx = np.argmax(silhouettes)
    ax.axvline(k_range[max_idx], color='red', linestyle='--', alpha=0.7, label=f'Best K={k_range[max_idx]}')
    ax.legend()
    save_fig(fig, output_path)


def plot_pca_clusters(pca_points, labels, explained_var, output_path: Path):
    """2-D PCA scatter coloured by cluster."""
    fig, ax = plt.subplots(figsize=(10, 6))
    scatter = ax.scatter(pca_points[:, 0], pca_points[:, 1], c=labels, cmap='tab10', alpha=0.6, s=30)
    ax.set_xlabel(f'PC1 ({explained_var[0]*100:.1f}% variance)')
    ax.set_ylabel(f'PC2 ({explained_var[1]*100:.1f}% variance)')
    ax.set_title('Customer Segments in PCA Space', fontweight='bold', pad=15)
    plt.colorbar(scatter, label='Cluster')
    save_fig(fig, output_path)


def plot_rfm_scatter(rfm, labels, col_x, col_y, output_path: Path):
    """Scatter plot of two RFM variables by cluster."""
    df = rfm.copy()
    df['Cluster'] = labels

    fig, ax = plt.subplots(figsize=(9, 6))
    for clust in sorted(df['Cluster'].unique()):
        c = df[df['Cluster'] == clust]
        ax.scatter(c[col_x], c[col_y], label=f'Cluster {clust} (n={len(c)})', alpha=0.6, s=40)

    ax.set_xlabel(f'{col_x}')
    ax.set_ylabel(f'{col_y}')
    ax.set_title(f'{col_y} vs {col_x} by Customer Segment', fontweight='bold', pad=15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    save_fig(fig, output_path)


def plot_cluster_size(profile, output_path: Path):
    """Bar chart of customers per cluster."""
    fig, ax = plt.subplots(figsize=(8, 5))
    orders = profile.sort_values('Cluster')
    colors = COLORS['bar_colors'][:len(orders)]
    bars = ax.bar(orders['Cluster'].astype(str), orders['CustomerID_count'], color=colors, width=0.6)
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Number of Customers')
    ax.set_title('Customers per Cluster', fontweight='bold', pad=15)

    for bar, n in zip(bars, orders['CustomerID_count']):
        ax.annotate(f'{n:,}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=9)
    save_fig(fig, output_path)


def plot_cluster_revenue_contribution(contrib, output_path: Path):
    """Stacked bar of revenue share per cluster."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = COLORS['bar_colors'][:len(contrib)]
    ax.bar(contrib['Cluster'].astype(str), contrib['TotalRevenue'], color=colors, width=0.6)
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Total Revenue ($)')
    ax.yaxis.set_major_formatter('${x:,.0f}')
    ax.set_title('Revenue Contribution by Cluster', fontweight='bold', pad=15)

    for i, (c, rev) in enumerate(zip(contrib['Cluster'], contrib['TotalRevenue'])):
        ax.annotate(f'${rev:,.0f}', xy=(i, rev), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=8)
    save_fig(fig, output_path)


def plot_cluster_profile_heatmap(profile, output_path: Path):
    """Heatmap of mean RFM values per cluster."""
    pivot = profile.set_index('Cluster')[['Recency_mean', 'Frequency_mean', 'Monetary_mean']]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(pivot.T, annot=True, fmt='.1f', cmap='RdYlGn_r', ax=ax,
                yticklabels=['Recency (days)', 'Frequency (orders)', 'Monetary ($)'])
    ax.set_title('Cluster Profiles: Mean RFM Values', fontweight='bold', pad=15)
    save_fig(fig, output_path)


def plot_comparison_two_features(
    rfm: pd.DataFrame,
    labels: np.ndarray,
    feature_x: str = 'Recency',
    feature_y: str = 'Monetary',
    output_path: Path = None
):
    """Generate a 2-feature scatter coloured by cluster."""
    return plot_rfm_scatter(rfm, labels, feature_x, feature_y, output_path)