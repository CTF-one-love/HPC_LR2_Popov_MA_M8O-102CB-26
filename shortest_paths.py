"""Synchronous Bellman–Ford shared by serial and MPI implementations."""

from array import array
from dataclasses import dataclass, field
from itertools import accumulate
from time import perf_counter
from typing import Callable

from graph import Graph, INF, triples


@dataclass(slots=True)
class Result:
    """Solver output and local phase timings in seconds."""

    distances: array
    negative_cycle: bool
    iterations: int
    phases: dict[str, float] = field(default_factory=dict)


PHASES = ("distribution", "relaxation", "communication", "convergence", "cycle_detection")


def split_layout(n: int, p: int) -> tuple[list[int], list[int]]:
    """Return balanced counts and offsets for n items."""
    if n < 0 or p < 1:
        raise ValueError("Invalid layout")
    q, r = divmod(n, p)
    counts = [q + int(i < r) for i in range(p)]
    return counts, [0, *accumulate(counts[:-1])]


def initial_distances(n: int, source: int) -> array:
    """Initialize the source to zero and other vertices to INF."""
    d = array("q", [INF]) * n
    d[source] = 0
    return d


def relax(edges: array, distances: array) -> array:
    """Compute one synchronous relaxation from an immutable old vector."""
    updated = array("q", distances)
    for u, v, weight in triples(edges):
        du = distances[u]
        if du != INF:
            candidate = du + weight
            if candidate < updated[v]:
                updated[v] = candidate
    return updated


def can_relax(edges: array, distances: array) -> bool:
    """Detect any remaining improvement from a reachable vertex."""
    return any(distances[u] != INF and distances[u] + w < distances[v]
               for u, v, w in triples(edges))


def bellman_ford(graph: Graph, clock: Callable[[], float] = perf_counter) -> Result:
    """Solve SSSP with a validated graph; use at most n-1 passes."""
    phases = dict.fromkeys(PHASES, 0.0)
    distances = initial_distances(graph.n, graph.source)
    iterations = 0
    for _ in range(graph.n - 1):
        start = clock()
        updated = relax(graph.edges, distances)
        phases["relaxation"] += clock() - start
        start = clock()
        iterations += 1
        unchanged = updated == distances
        distances = updated
        phases["convergence"] += clock() - start
        if unchanged:
            break
    start = clock()
    negative = can_relax(graph.edges, distances)
    phases["cycle_detection"] = clock() - start
    return Result(distances, negative, iterations, phases)
