"""Distributed-edge Bellman–Ford using typed MPI buffers."""

from array import array

from mpi4py import MPI

from graph import Graph
from shortest_paths import (
    PHASES, Result, can_relax, initial_distances, relax, split_layout,
)


def parallel_bellman_ford(graph: Graph | None, comm: MPI.Comm) -> Result:
    """Distribute edges from rank zero, replicate distances on every rank.

    Root must supply a validated graph. All ranks return identical distances
    and cycle flags, but phase timings are local to each rank.
    """
    rank, p = comm.Get_rank(), comm.Get_size()
    phases = dict.fromkeys(PHASES, 0.0)
    start = MPI.Wtime()
    meta = array("q", [graph.n, graph.m, graph.source] if rank == 0 else [0, 0, 0])
    datatype = MPI.INT64_T
    comm.Bcast([meta, datatype], root=0)
    n, m, source = meta
    counts, offsets = split_layout(m, p)
    local_edges = array("q", [0]) * (3 * counts[rank])
    sendbuf = ([graph.edges, [3 * c for c in counts],
                [3 * d for d in offsets], datatype] if rank == 0 else None)
    comm.Scatterv(sendbuf, [local_edges, datatype], root=0)
    phases["distribution"] = MPI.Wtime() - start
    distances = initial_distances(n, source)
    next_distances = array("q", [0]) * n
    iterations = 0
    for _ in range(n - 1):
        start = MPI.Wtime()
        local_distances = relax(local_edges, distances)
        phases["relaxation"] += MPI.Wtime() - start
        start = MPI.Wtime()
        comm.Allreduce([local_distances, datatype], [next_distances, datatype], op=MPI.MIN)
        phases["communication"] += MPI.Wtime() - start
        start = MPI.Wtime()
        iterations += 1
        unchanged = next_distances == distances
        distances, next_distances = next_distances, distances
        phases["convergence"] += MPI.Wtime() - start
        if unchanged:
            break
    start = MPI.Wtime()
    local_negative = can_relax(local_edges, distances)
    # A scalar reduction; included in cycle detection, not vector exchange time.
    negative = comm.allreduce(local_negative, op=MPI.LOR)
    phases["cycle_detection"] = MPI.Wtime() - start
    return Result(distances, bool(negative), iterations, phases)
