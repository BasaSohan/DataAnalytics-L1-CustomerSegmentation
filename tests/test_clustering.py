"""
Unit tests for the clustering module.

Fixtures provide 4 customers (3 varied RFM features + 1), so K up to 4 is
always valid for silhouette evaluation and StandardScaler yields unit variance.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from clustering import (
    prepare_features, find_optimal_k, evaluate_clustering,
    compare_configurations, predict_clusters, profile_clusters,
    plot_elbow, plot_silhouette, plot_cluster_2d_pca,
    plot_rfm_scatter, plot_cluster_size,
    calculate_cluster_revenue_contribution
)


@pytest.fixture(autouse=True)
def _agg_backend():
    """Force matplotlib to a non-interactive backend for all tests in this module."""
    import matplotlib
    matplotlib.use('Agg')


def test_prepare_features_returns_scaled_array_and_scaler(rfm_table):
    """prepare_features returns (X_scaled, scaler); scaled matrix has mean 0, std 1."""
    X, scaler = prepare_features(rfm_table)
    assert X.shape == (4, 3)  # 4 customers, 3 features
    assert np.allclose(X.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(X.std(axis=0), 1.0, atol=1e-10)
    assert hasattr(scaler, 'mean_') and hasattr(scaler, 'scale_')


def test_prepare_features_custom_columns(rfm_table):
    """Selecting a subset of columns changes the number of feature columns."""
    X, _ = prepare_features(rfm_table, columns=['Recency', 'Monetary'])
    assert X.shape == (4, 2)


def test_find_optimal_k_returns_lists(scaled_features):
    """find_optimal_k returns k_range, inertias, silhouettes of matching length."""
    X, _ = scaled_features
    k_vals, inertias, silhouettes = find_optimal_k(X, max_k=4)
    assert k_vals == [2, 3, 4]
    assert len(inertias) == 3
    assert len(silhouettes) == 3
    # Inertia decreases as K grows
    assert inertias[0] > inertias[1] > inertias[2]
    # K=2 and K=3 are valid; K=4 equals n_samples=4 so silhouette is NaN
    assert all(-1 <= s <= 1 for s in silhouettes[:2])
    assert np.isnan(silhouettes[2])


def test_evaluate_clustering_returns_dict(scaled_features):
    """evaluate_clustering returns the documented dict keys."""
    X, _ = scaled_features
    result = evaluate_clustering(X, k=2)
    assert set(result.keys()) == {'k', 'inertia', 'silhouette', 'labels', 'cluster_centers', 'model'}
    assert result['k'] == 2
    assert len(result['labels']) == 4
    assert result['cluster_centers'].shape == (2, 3)
    assert -1 <= result['silhouette'] <= 1


def test_compare_configurations_returns_df_and_results(scaled_features):
    """compare_configurations returns a metrics DataFrame plus raw results list."""
    X, _ = scaled_features
    df, results = compare_configurations(X, [2, 3])
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ['k', 'inertia', 'silhouette']
    assert len(df) == 2
    assert len(results) == 2
    assert 'silhouette_per_cluster' in results[0]


def test_predict_clusters_returns_labels_and_model(scaled_features):
    """predict_clusters returns a labels array and a fitted KMeans model."""
    X, _ = scaled_features
    labels, model = predict_clusters(X, k=2)
    assert isinstance(labels, np.ndarray)
    assert len(labels) == 4
    assert set(labels).issubset({0, 1})
    assert model.cluster_centers_.shape == (2, 3)


def test_profile_clusters_returns_dataframe_with_expected_columns(rfm_table, scaled_features):
    """profile_clusters produces mean/std RFM plus count and share per cluster."""
    X, _ = scaled_features
    labels, _ = predict_clusters(X, k=2)
    profile = profile_clusters(rfm_table, labels)
    expected_cols = {
        'Cluster', 'Recency_mean', 'Recency_std', 'Frequency_mean', 'Frequency_std',
        'Monetary_mean', 'Monetary_std', 'CustomerID_count', 'Share'
    }
    assert set(profile.columns) == expected_cols
    assert len(profile) == 2
    assert profile['CustomerID_count'].sum() == 4
    assert np.isclose(profile['Share'].sum(), 100.0)
    # Profile sorted by Monetary_mean descending
    assert profile['Monetary_mean'].is_monotonic_decreasing


def test_profile_clusters_handles_customerid_as_index(rfm_table, scaled_features):
    """profile_clusters works even when CustomerID is the DataFrame index."""
    X, _ = scaled_features
    labels, _ = predict_clusters(X, k=2)
    profile = profile_clusters(rfm_table, labels)  # rfm_table already indexed
    assert 'CustomerID_count' in profile.columns
    assert profile['CustomerID_count'].sum() == 4


def test_calculate_cluster_revenue_contribution_columns(rfm_table, scaled_features):
    """Revenue contribution table has expected columns, shares sum to 100, sorted desc."""
    X, _ = scaled_features
    labels, _ = predict_clusters(X, k=2)
    contrib = calculate_cluster_revenue_contribution(rfm_table, labels)
    expected_cols = {'Cluster', 'TotalRevenue', 'MeanRevenue', 'CustomerCount', 'RevenueShare'}
    assert set(contrib.columns) == expected_cols
    assert np.isclose(contrib['RevenueShare'].sum(), 100.0)
    assert contrib['RevenueShare'].is_monotonic_decreasing
    assert contrib['CustomerCount'].sum() == 4
    # TotalRevenue across clusters equals overall Monetary total
    assert contrib['TotalRevenue'].sum() == pytest.approx(rfm_table['Monetary'].sum())


def test_plot_functions_return_axes(rfm_table, scaled_features):
    """All static-plot functions return a matplotlib Axes without error."""
    import matplotlib.pyplot as plt

    X, _ = scaled_features
    labels, _ = predict_clusters(X, k=2)

    ax = plot_elbow([2, 3], [100.0, 50.0])
    plt.close(ax.figure)

    ax = plot_silhouette([2, 3], [0.5, 0.6])
    plt.close(ax.figure)

    ax = plot_cluster_2d_pca(X, labels)
    plt.close(ax.figure)

    ax = plot_rfm_scatter(rfm_table, labels)
    plt.close(ax.figure)

    profile = profile_clusters(rfm_table, labels)
    ax = plot_cluster_size(profile)
    plt.close(ax.figure)
