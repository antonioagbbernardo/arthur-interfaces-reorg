"""Graph Clustering Framework public interface."""

from .api import GraphBuilder, GraphResult, available_methods, build_graph
from .benchmark import benchmark_graphs, fastgreedy_labels

__all__ = [
    "GraphBuilder",
    "GraphResult",
    "available_methods",
    "benchmark_graphs",
    "build_graph",
    "fastgreedy_labels",
]

__version__ = "0.2.0"
