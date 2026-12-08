"""CLI for single-configuration serial and MPI experiments."""

import argparse
import json
from time import perf_counter

from graph import INF, example, generate, reference_distances, triples
from shortest_paths import PHASES, bellman_ford


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serial", "mpi"))
    parser.add_argument("--graph", choices=("random", "banded", "chain", "demo",
                                           "negative-cycle", "unreachable-cycle"), default="random")
    parser.add_argument("--vertices", type=int, default=1000)
    parser.add_argument("--edges", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--show", action="store_true", help="Print result vector (small graphs)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    return args


def main() -> None:
    args = arguments()
    mpi = args.mode == "mpi"
    if mpi:
        from mpi4py import MPI
        from mpi_solver import parallel_bellman_ford
        comm = MPI.COMM_WORLD
        rank, p = comm.Get_rank(), comm.Get_size()
        clock = MPI.Wtime
    else:
        rank, p, clock = 0, 1, perf_counter
    graph = None
    if rank == 0:
        graph = (example(args.graph) if args.graph in ("demo", "negative-cycle", "unreachable-cycle")
                 else generate(args.vertices, args.edges, args.seed, args.graph))
        expected, expected_cycle = reference_distances(graph)
        digest = graph.digest()
        negative_edges = sum(w < 0 for _, _, w in triples(graph.edges))
    for repeat in range(1, args.repeats + 1):
        if mpi:
            comm.Barrier()
        start = clock()
        result = parallel_bellman_ford(graph, comm) if mpi else bellman_ford(graph, clock)
        elapsed = clock() - start
        timing = {"rank": rank, "time_s": elapsed, **result.phases}
        if mpi:
            # Select stages of ONE slowest rank, not unrelated phase maxima.
            times = comm.gather(timing, root=0)
            if rank == 0:
                timing = max(times, key=lambda x: x["time_s"])
            # Check all ranks agree with root, outside the measured interval.
            state = (result.distances, result.negative_cycle, result.iterations)
            root_state = comm.bcast(state if rank == 0 else None, root=0)
            agrees = comm.allreduce(state == root_state, op=MPI.LAND)
        else:
            agrees = True
        if rank == 0:
            ok = (agrees and result.negative_cycle == expected_cycle
                  and (expected_cycle or result.distances == expected))
            row = {"mode": args.mode, "graph": args.graph, "n": graph.n, "m": graph.m,
                   "p": p, "seed": args.seed, "digest": digest, "repeat": repeat,
                   "negative_edges": negative_edges,
                   "iterations": result.iterations, "negative_cycle": int(result.negative_cycle),
                   "ok": int(ok), "critical_rank": timing["rank"], "time_s": timing["time_s"],
                   **{f"{phase}_s": timing[phase] for phase in PHASES}}
            row["other_s"] = max(0.0, row["time_s"] - sum(timing[phase] for phase in PHASES))
            print(json.dumps(row), flush=True)
            if args.show:
                if result.negative_cycle:
                    print("Reachable negative cycle: finite shortest distances not reported.")
                else:
                    print("Distances:", ["INF" if d == INF else d for d in result.distances])
            if not ok:
                raise RuntimeError("Result failed independent validation")


if __name__ == "__main__":
    main()
