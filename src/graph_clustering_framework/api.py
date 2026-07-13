"""Stable, uniform public API for graph construction methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import Any, Mapping

from igraph import Graph
from scipy.sparse import csr_matrix

from ._algorithms import BUILDERS
from ._sparse import to_igraph


def _method_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class GraphResult:
    """Normalized output shared by every graph construction method."""

    method: str
    graph: Graph
    adjacency: csr_matrix
    parameters: Mapping[str, Any]
    weight_kind: str
    elapsed_seconds: float


@dataclass(frozen=True, init=False)
class GraphBuilder:
    """Reusable method configuration for fair experiments."""

    method: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __init__(self, method: str, **parameters: Any) -> None:
        object.__setattr__(self, "method", _method_name(method))
        object.__setattr__(self, "parameters", MappingProxyType(dict(parameters)))

    def build(self, X) -> GraphResult:
        return build_graph(X, self.method, **self.parameters)


def available_methods() -> tuple[str, ...]:
    return tuple(sorted(BUILDERS))


def build_graph(X, method: str, **parameters: Any) -> GraphResult:
    """Build a graph through a method-independent interface."""
    normalized = _method_name(method)
    try:
        builder, weight_kind = BUILDERS[normalized]
    except KeyError as error:
        choices = ", ".join(available_methods())
        raise ValueError(f"Unknown method {method!r}. Available methods: {choices}.") from error

    started = perf_counter()
    adjacency = csr_matrix(builder(X, **parameters))
    graph = to_igraph(adjacency)
    elapsed = perf_counter() - started
    return GraphResult(
        method=normalized,
        graph=graph,
        adjacency=adjacency,
        parameters=MappingProxyType(dict(parameters)),
        weight_kind=weight_kind,
        elapsed_seconds=elapsed,
    )
