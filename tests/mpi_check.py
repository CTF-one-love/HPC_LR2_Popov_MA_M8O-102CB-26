"""Real MPI integration tests; run with mpiexec -n P python -m mpi4py -m tests.mpi_check."""

from mpi4py import MPI

from graph import example, from_edges, generate, reference_distances
from mpi_solver import parallel_bellman_ford
from shortest_paths import bellman_ford


def main() -> None:
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    cases = ([example(), example("negative-cycle"), example("unreachable-cycle"),
              from_edges(1, []), from_edges(1, [(0, 0, -1)]), from_edges(5, []),
              from_edges(3, [(2, 1, -5)], 2), from_edges(3, [(0, 1, 8), (0, 1, -3)]),
              generate(25, 103), generate(20, 19, kind="chain"),
              generate(20, 60, kind="banded"),
              generate(100, 2000, seed=123),
              generate(250, 249, kind="chain"),
              generate(8, 56, seed=2026)] if rank == 0 else None)
    count = comm.bcast(len(cases) if rank == 0 else None, root=0)
    for i in range(count):
        graph = cases[i] if rank == 0 else None
        result = parallel_bellman_ford(graph, comm)
        if rank == 0:
            expected = bellman_ford(graph)
            oracle, negative = reference_distances(graph)
            assert expected.negative_cycle == negative
            assert negative or expected.distances == oracle
        expected = comm.bcast(expected if rank == 0 else None, root=0)
        ok = (result.distances == expected.distances and result.iterations == expected.iterations
              and result.negative_cycle == expected.negative_cycle)
        if not comm.allreduce(ok, op=MPI.LAND):
            raise AssertionError(f"MPI case {i} failed")
    if rank == 0:
        print(f"PASS: {count} cases, p={comm.Get_size()}")


if __name__ == "__main__":
    main()
