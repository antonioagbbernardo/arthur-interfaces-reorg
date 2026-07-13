import numpy as np
import pytest
from sklearn.datasets import make_blobs

from graph_clustering_framework import (
    GraphBuilder,
    available_methods,
    benchmark_graphs,
    build_graph,
)


@pytest.fixture
def blobs():
    return make_blobs(n_samples=60, centers=3, n_features=4, random_state=7)


@pytest.mark.parametrize(
    ("method", "parameters"),
    [
        ("knn", {"k": 5}),
        ("mknn", {"k": 5}),
        ("mst", {}),
        ("epsilon", {"epsilon": 3.0}),
        ("cknn", {"delta": 1.0, "k": 5}),
        ("b_matching", {"k": 5, "b": 3}),
    ],
)
def test_every_registered_method_has_the_same_contract(blobs, method, parameters):
    X, _ = blobs
    result = build_graph(X, method, **parameters)
    assert result.method == method
    assert result.graph.vcount() == X.shape[0]
    assert result.adjacency.shape == (X.shape[0], X.shape[0])
    assert (result.adjacency != result.adjacency.T).nnz == 0
    assert result.graph.ecount() == result.adjacency.nnz // 2


def test_mst_has_n_minus_one_edges_and_honors_metric(blobs):
    X, _ = blobs
    euclidean = build_graph(X, "mst", metric="euclidean")
    cosine = build_graph(X, "mst", metric="cosine")
    assert euclidean.graph.ecount() == X.shape[0] - 1
    assert cosine.graph.ecount() == X.shape[0] - 1
    assert not np.allclose(euclidean.adjacency.toarray(), cosine.adjacency.toarray())


def test_invalid_neighbor_count_is_reported(blobs):
    X, _ = blobs
    with pytest.raises(ValueError, match="n_samples"):
        build_graph(X, "knn", k=X.shape[0])


def test_benchmark_has_comparable_metrics(blobs):
    X, y = blobs
    methods = {
        "KNN": GraphBuilder("knn", k=5),
        "MST": {"method": "mst", "metric": "euclidean"},
    }
    records = benchmark_graphs(X, methods, y=y)
    assert [record["label"] for record in records] == ["KNN", "MST"]
    assert all(0.0 <= record["nmi"] <= 1.0 for record in records)
    assert all(-1.0 <= record["ari"] <= 1.0 for record in records)


def test_method_registry_is_discoverable():
    assert available_methods() == (
        "b_matching",
        "cknn",
        "epsilon",
        "knn",
        "mknn",
        "mst",
    )
