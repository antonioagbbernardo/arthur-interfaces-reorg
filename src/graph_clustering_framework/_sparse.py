"""Sparse-matrix helpers used by the public graph builders."""

from __future__ import annotations

from typing import Any

import numpy as np
from igraph import Graph
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import pairwise_distances
from sklearn.utils.validation import check_array


SUPPORTED_METRICS = {"cosine", "euclidean"}


def samples(X: Any) -> np.ndarray:
    return check_array(X, ensure_2d=True, dtype=float, ensure_min_samples=2)


def metric_name(metric: str) -> str:
    if metric not in SUPPORTED_METRICS:
        choices = ", ".join(sorted(SUPPORTED_METRICS))
        raise ValueError(f"Unsupported metric {metric!r}. Choose one of: {choices}.")
    return metric


def neighbor_count(k: int, n_samples: int, name: str = "k") -> int:
    if not isinstance(k, (int, np.integer)) or isinstance(k, bool):
        raise TypeError(f"{name} must be an integer.")
    if not 1 <= int(k) < n_samples:
        raise ValueError(f"{name} must satisfy 1 <= {name} < n_samples ({n_samples}).")
    return int(k)


def distances(X: Any, metric: str) -> np.ndarray:
    return pairwise_distances(samples(X), metric=metric_name(metric))


def mst_adjacency(X: Any, metric: str = "euclidean") -> csr_matrix:
    directed = minimum_spanning_tree(distances(X, metric)).tocsr()
    return directed.maximum(directed.T).tocsr()


def to_igraph(adjacency: Any) -> Graph:
    """Convert a symmetric sparse matrix to igraph in O(V + E) memory."""
    matrix = csr_matrix(adjacency, dtype=float)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix.")
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    upper = triu(matrix.maximum(matrix.T), k=1, format="coo")
    edges = list(zip(upper.row.tolist(), upper.col.tolist()))
    graph = Graph(n=matrix.shape[0], edges=edges, directed=False)
    graph.es["weight"] = upper.data.astype(float).tolist()
    return graph


def from_igraph(graph: Graph) -> csr_matrix:
    edges = graph.get_edgelist()
    if not edges:
        return csr_matrix((graph.vcount(), graph.vcount()), dtype=float)
    weights = graph.es["weight"] if "weight" in graph.es.attributes() else [1.0] * len(edges)
    row = [u for u, v in edges] + [v for u, v in edges]
    col = [v for u, v in edges] + [u for u, v in edges]
    data = list(weights) + list(weights)
    return csr_matrix((data, (row, col)), shape=(graph.vcount(), graph.vcount()))
