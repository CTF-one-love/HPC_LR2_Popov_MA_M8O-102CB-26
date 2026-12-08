"""Deterministic and randomized correctness tests."""

from array import array
import unittest

from graph import INF, example, from_edges, generate, reference_distances, triples
from shortest_paths import bellman_ford, can_relax, initial_distances, relax, split_layout


class BellmanFordTests(unittest.TestCase):
    def test_demo(self):
        r = bellman_ford(example())
        self.assertEqual(list(r.distances), [0, 4, 2, 5, 7])
        self.assertEqual(r.iterations, 4)
        self.assertFalse(r.negative_cycle)

    def test_single_vertex(self):
        r = bellman_ford(from_edges(1, []))
        self.assertEqual(list(r.distances), [0])
        self.assertEqual(r.iterations, 0)
        self.assertFalse(r.negative_cycle)

    def test_empty_edges(self):
        self.assertEqual(list(bellman_ford(from_edges(4, [])).distances), [0, INF, INF, INF])

    def test_negative_self_loop(self):
        self.assertTrue(bellman_ford(from_edges(1, [(0, 0, -1)])).negative_cycle)

    def test_reachable_cycle(self):
        self.assertTrue(bellman_ford(example("negative-cycle")).negative_cycle)

    def test_unreachable_cycle(self):
        r = bellman_ford(example("unreachable-cycle"))
        self.assertFalse(r.negative_cycle)
        self.assertEqual(list(r.distances), [0, 2, INF, INF, INF])

    def test_parallel_edges(self):
        r = bellman_ford(from_edges(3, [(0, 1, 8), (0, 1, -3), (1, 2, 2)]))
        self.assertEqual(list(r.distances), [0, -3, -1])

    def test_nonzero_source(self):
        r = bellman_ford(from_edges(3, [(2, 1, -5)], 2))
        self.assertEqual(list(r.distances), [INF, -5, 0])

    def test_synchronous(self):
        g = from_edges(3, [(0, 1, 1), (1, 2, 1)])
        self.assertEqual(list(relax(g.edges, initial_distances(3, 0))), [0, 1, INF])
        self.assertEqual(bellman_ford(g).iterations, 2)

    def test_overflow(self):
        with self.assertRaises(ValueError):
            from_edges(3, [(0, 1, INF)])

    def test_invalid_vertex(self):
        with self.assertRaises(ValueError):
            from_edges(3, [(0, 3, 1)])

    def test_split(self):
        for m in range(25):
            for p in range(1, 10):
                c, d = split_layout(m, p)
                self.assertEqual(sum(c), m)
                self.assertLessEqual(max(c) - min(c), 1)
                self.assertEqual(d, [sum(c[:i]) for i in range(p)])

    def test_generated_reference(self):
        for seed in range(10):
            for kind, m in [("random", 80), ("banded", 60), ("chain", 19)]:
                g = generate(20, m, seed, kind)
                self.assertEqual(g.digest(), generate(20, m, seed, kind).digest())
                self.assertEqual(len(set((u, v) for u, v, w in triples(g.edges))), m)
                r = bellman_ford(g)
                self.assertEqual((r.distances, r.negative_cycle), reference_distances(g))
                self.assertFalse(r.negative_cycle)

    def test_dense_graph(self):
        g = generate(8, 56, 1)
        self.assertEqual(g.m, 56)
        self.assertEqual(bellman_ford(g).distances, reference_distances(g)[0])

    def test_distributed_min_model(self):
        # Mathematical model of Scatterv + Allreduce; NOT a real MPI run.
        for g in [example(), example("negative-cycle"), example("unreachable-cycle"),
                  from_edges(1, []), from_edges(1, [(0, 0, -1)]), generate(15, 50)]:
            expected = bellman_ford(g)
            for p in range(1, 12):
                counts, offsets = split_layout(g.m, p)
                blocks = [g.edges[3*d:3*(d+c)] for c, d in zip(counts, offsets)]
                dist = initial_distances(g.n, g.source)
                k = 0
                for _ in range(g.n - 1):
                    candidates = [relax(block, dist) for block in blocks]
                    updated = array("q", map(min, zip(*candidates)))
                    k += 1
                    if updated == dist:
                        break
                    dist = updated
                self.assertEqual(dist, expected.distances)
                self.assertEqual(k, expected.iterations)
                self.assertEqual(any(can_relax(b, dist) for b in blocks), expected.negative_cycle)


if __name__ == "__main__":
    unittest.main()
