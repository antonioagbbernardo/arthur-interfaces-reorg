"""Small benchmark executable after `pip install -e .`."""

from pprint import pprint

from sklearn.datasets import make_blobs

from graph_clustering_framework import GraphBuilder, benchmark_graphs


def main() -> None:
    X, y = make_blobs(
        n_samples=300,
        n_features=3,
        centers=5,
        cluster_std=1.1,
        random_state=33,
    )
    methods = {
        "KNN": GraphBuilder("knn", k=10, metric="euclidean"),
        "Mutual KNN": GraphBuilder("mknn", k=10, metric="euclidean"),
        "MST": GraphBuilder("mst", metric="euclidean"),
        "C-KNN": GraphBuilder("cknn", delta=1.0, k=10),
    }
    for record in benchmark_graphs(X, methods, y=y):
        pprint({key: value for key, value in record.items() if key != "labels"})


if __name__ == "__main__":
    main()
