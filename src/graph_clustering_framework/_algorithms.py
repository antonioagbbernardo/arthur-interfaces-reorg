"""Optimized implementations of the main graph construction algorithms."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors, kneighbors_graph, radius_neighbors_graph

from ._sparse import metric_name, mst_adjacency, neighbor_count, samples


def knn(X, *, k: int, metric: str = "euclidean") -> csr_matrix:
    X = samples(X)
    k = neighbor_count(k, X.shape[0])
    metric = metric_name(metric)
    directed = kneighbors_graph(X, k, mode="distance", metric=metric, include_self=False)
    return directed.maximum(directed.T).tocsr()


def mknn(
    X, *, k: int, metric: str = "euclidean", ensure_connected: bool = True
) -> csr_matrix:
    X = samples(X)
    k = neighbor_count(k, X.shape[0])
    metric = metric_name(metric)
    directed = kneighbors_graph(X, k, mode="distance", metric=metric, include_self=False)
    graph = directed.minimum(directed.T).tocsr()
    if ensure_connected and connected_components(graph, directed=False, return_labels=False) > 1:
        graph = graph.maximum(mst_adjacency(X, metric)).tocsr()
    return graph


def mst(X, *, metric: str = "euclidean") -> csr_matrix:
    return mst_adjacency(X, metric)


def epsilon(X, *, epsilon: float, metric: str = "euclidean") -> csr_matrix:
    X = samples(X)
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")
    metric = metric_name(metric)
    directed = radius_neighbors_graph(
        X, epsilon, mode="distance", metric=metric, include_self=False
    )
    return directed.maximum(directed.T).tocsr()


def cknn(
    X, *, delta: float, k: int, metric: str = "euclidean", ensure_connected: bool = True
) -> csr_matrix:
    X = samples(X)
    k = neighbor_count(k, X.shape[0])
    metric = metric_name(metric)
    if delta <= 0:
        raise ValueError("delta must be greater than zero.")

    distance = pairwise_distances(X, metric=metric)
    # Index zero is each sample itself, so k selects the k-th non-self distance.
    local_scale = np.partition(distance, kth=k, axis=1)[:, k]
    threshold = (delta**2) * np.outer(local_scale, local_scale)
    adjacency = np.square(distance) < threshold
    np.fill_diagonal(adjacency, False)
    graph = csr_matrix(adjacency, dtype=float)
    if ensure_connected:
        graph = graph.maximum(mst_adjacency(X, metric)).tocsr()
    return graph


def b_matching(X, *, k: int, b: int, metric: str = "euclidean") -> csr_matrix:
    """Approximate b-matching using the b closest candidates from each k-NN list."""
    X = samples(X)
    k = neighbor_count(k, X.shape[0])
    b = neighbor_count(b, X.shape[0], "b")
    metric = metric_name(metric)
    if b > k:
        raise ValueError("b must be less than or equal to k.")

    model = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    nearest = model.kneighbors(X, return_distance=False)[:, 1 : b + 1]
    rows = np.repeat(np.arange(X.shape[0]), b)
    directed = csr_matrix(
        (np.ones(rows.size), (rows, nearest.ravel())), shape=(X.shape[0], X.shape[0])
    )
    return directed.maximum(directed.T).tocsr()


BUILDERS = {
    "b_matching": (b_matching, "binary"),
    "cknn": (cknn, "distance"),
    "epsilon": (epsilon, "distance"),
    "knn": (knn, "distance"),
    "mknn": (mknn, "distance"),
    "mst": (mst, "distance"),
}
