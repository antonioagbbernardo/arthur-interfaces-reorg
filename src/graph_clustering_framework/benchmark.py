"""Reproducible benchmark helpers for graph construction methods."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Mapping

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.utils.validation import check_consistent_length

from .api import GraphBuilder, GraphResult


def fastgreedy_labels(result: GraphResult) -> np.ndarray:
    """Detect communities, converting distance weights to similarities first."""
    graph = result.graph
    if graph.ecount() == 0:
        return np.arange(graph.vcount(), dtype=int)

    weights = np.asarray(graph.es["weight"], dtype=float)
    if result.weight_kind == "distance":
        weights = 1.0 / (1.0 + weights)
    clustering = graph.community_fastgreedy(weights=weights.tolist()).as_clustering()
    return np.asarray(clustering.membership, dtype=int)


def _configured_builder(label: str, config: Any) -> GraphBuilder:
    if isinstance(config, GraphBuilder):
        return config
    if not isinstance(config, Mapping):
        raise TypeError(f"Configuration for {label!r} must be a GraphBuilder or mapping.")
    parameters = dict(config)
    method = parameters.pop("method", label)
    return GraphBuilder(method, **parameters)


def benchmark_graphs(X, methods: Mapping[str, Any], y=None) -> list[dict[str, Any]]:
    """Build and cluster every configured graph using the same evaluation pipeline."""
    if not methods:
        raise ValueError("methods must contain at least one configuration.")
    if y is not None:
        check_consistent_length(X, y)

    records: list[dict[str, Any]] = []
    for label, config in methods.items():
        builder = _configured_builder(label, config)
        result = builder.build(X)
        started = perf_counter()
        labels = fastgreedy_labels(result)
        clustering_seconds = perf_counter() - started
        record: dict[str, Any] = {
            "label": label,
            "method": result.method,
            "parameters": dict(result.parameters),
            "vertices": result.graph.vcount(),
            "edges": result.graph.ecount(),
            "components": len(result.graph.connected_components()),
            "communities": int(np.unique(labels).size),
            "build_seconds": result.elapsed_seconds,
            "clustering_seconds": clustering_seconds,
            "labels": labels,
        }
        if y is not None:
            record["nmi"] = normalized_mutual_info_score(y, labels)
            record["ari"] = adjusted_rand_score(y, labels)
        records.append(record)
    return records
