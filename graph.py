"""Directed weighted graphs stored as contiguous signed 64-bit triples."""

from array import array
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from random import Random
import struct
import sys
from collections.abc import Iterator

INF = (1 << 62) - 1


@dataclass(slots=True)
class Graph:
    """Graph with flat edge buffer: u, v, weight, ... ."""

    n: int
    edges: array
    source: int = 0
    potentials: list[int] | None = None

    @property
    def m(self) -> int:
        return len(self.edges) // 3

    def validate(self) -> None:
        """Check indexing and a sufficient bound against int64 overflow."""
        if self.n < 1 or not 0 <= self.source < self.n:
            raise ValueError("Invalid vertex count or source")
        if self.edges.typecode != "q" or self.edges.itemsize != 8:
            raise ValueError("Edges must be signed 64-bit array('q')")
        if len(self.edges) % 3 or len(self.edges) > 2**31 - 1:
            raise ValueError("Invalid edge buffer length for MPI_Scatterv")
        bound = 0
        for u, v, w in triples(self.edges):
            if not (0 <= u < self.n and 0 <= v < self.n):
                raise ValueError("Vertex out of range")
            bound = max(bound, abs(w))
        if self.n * bound >= INF:
            raise ValueError("Weights exceed safe int64 distance bound")

    def digest(self) -> str:
        """Fingerprint input (canonical little endian)."""
        data = array("q", self.edges)
        if sys.byteorder != "little":
            data.byteswap()
        return sha256(struct.pack("<qq", self.n, self.source) + data.tobytes()).hexdigest()


def triples(edges: array) -> Iterator[tuple[int, int, int]]:
    """Iterate over flat edge records without copying."""
    it = iter(edges)
    return zip(it, it, it, strict=True)


def from_edges(n: int, edges: list[tuple[int, int, int]], source: int = 0) -> Graph:
    """Build and validate a graph from explicit edges."""
    graph = Graph(n, array("q", (x for edge in edges for x in edge)), source)
    graph.validate()
    return graph


def example(kind: str = "demo") -> Graph:
    """Return small graphs with known answers."""
    if kind == "demo":
        return from_edges(5, [(0, 1, 4), (0, 2, 5), (1, 2, -2),
                              (1, 3, 6), (2, 3, 3), (2, 4, 7), (3, 4, 2)])
    if kind == "negative-cycle":
        return from_edges(4, [(0, 1, 2), (1, 2, 1), (2, 3, -4), (3, 1, 1)])
    if kind == "unreachable-cycle":
        return from_edges(5, [(0, 1, 2), (2, 3, -4), (3, 2, 1)])
    raise ValueError(f"Unknown example: {kind}")


def generate(n: int, m: int, seed: int = 42, kind: str = "random") -> Graph:
    """Generate a reachable graph with negative edges but no negative cycles.

    Include a directed chain, then unique additional arcs. Random graphs use
    all ordered pairs; banded graphs use forward jumps of at most five.
    Edge weights use positive base costs plus vertex potential differences.
    """
    if n < 1 or m < n - 1 or 3 * m > 2**31 - 1:
        raise ValueError("Require n >= 1, m >= n-1 and MPI-safe edge count")
    rng = Random(seed)
    chain = [(u, u + 1) for u in range(n - 1)]
    if kind == "chain":
        if m != n - 1:
            raise ValueError("Chain requires m = n-1")
        pairs = chain
    elif kind == "banded":
        extra = [(u, v) for u in range(n) for v in range(u + 2, min(n, u + 6))]
        if m - len(chain) > len(extra):
            raise ValueError("Too many edges for banded graph")
        pairs = chain + rng.sample(extra, m - len(chain))
    elif kind == "random":
        capacity = n * (n - 1)
        if m > capacity:
            raise ValueError("Too many edges for a simple directed graph")
        chosen = set(chain)
        # Sample additional arcs without duplicates or self-loops.
        if m > capacity // 2:
            remaining = [(u, v) for u in range(n) for v in range(n)
                         if u != v and (u, v) not in chosen]
            chosen.update(rng.sample(remaining, m - len(chosen)))
        else:
            while len(chosen) < m:
                u = rng.randrange(n)
                v = rng.randrange(n - 1)
                v += v >= u
                chosen.add((u, v))
        pairs = sorted(chosen)
    else:
        raise ValueError(f"Unknown graph kind: {kind}")
    rng.shuffle(pairs)
    h = [rng.randint(-100, 100) for _ in range(n)]
    edges = array("q")
    for u, v in pairs:
        edges.extend((u, v, rng.randint(1, 20) + h[v] - h[u]))
    graph = Graph(n, edges, potentials=h)
    graph.validate()
    return graph


def reference_distances(graph: Graph) -> tuple[array, bool]:
    """Independent oracle: Dijkstra on positive reduced costs, or NetworkX.

    This is only used outside timed solver execution.
    """
    h = graph.potentials
    if h is None:
        import networkx as nx
        g = nx.MultiDiGraph()
        g.add_nodes_from(range(graph.n))
        g.add_weighted_edges_from(triples(graph.edges))
        try:
            d = nx.single_source_bellman_ford_path_length(g, graph.source)
        except nx.NetworkXUnbounded:
            return array("q"), True
        return array("q", (d.get(v, INF) for v in range(graph.n))), False
    adj = [[] for _ in range(graph.n)]
    for u, v, w in triples(graph.edges):
        cost = w - h[v] + h[u]
        if cost <= 0:
            raise ValueError("Invalid reduced cost")
        adj[u].append((v, cost))
    d = [INF] * graph.n
    d[graph.source] = 0
    queue = [(0, graph.source)]
    while queue:
        du, u = heappop(queue)
        if du != d[u]:
            continue
        for v, cost in adj[u]:
            candidate = du + cost
            if candidate < d[v]:
                d[v] = candidate
                heappush(queue, (candidate, v))
    return array("q", (INF if x == INF else x + h[v] - h[graph.source]
                       for v, x in enumerate(d))), False
