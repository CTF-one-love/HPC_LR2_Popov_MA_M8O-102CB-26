"""Check experiment grids, reproducibility and summary metrics."""

import statistics
import unittest

from benchmark import STAGES, cases, suite_processes, summarize
from graph import generate, reference_distances, triples
from shortest_paths import bellman_ford


class BenchmarkTests(unittest.TestCase):
    def test_base_grid_unchanged(self):
        self.assertEqual(len(cases("all")), 10)
        self.assertEqual(len(cases("all", True)), 8)

    def test_extended_grid(self):
        configs = cases("extended")
        self.assertEqual(len(configs), 14)
        self.assertEqual(sum(1 + len(suite_processes(s, "extended", None))
                             for s, _, _, _ in configs) * 10, 780)
        for suite, _, n, m in configs:
            if suite == "scale":
                self.assertEqual(m, 20 * n)
            elif suite == "chain":
                self.assertEqual(m, n - 1)

    def test_process_override(self):
        self.assertEqual(suite_processes("strong", "extended", [3, 3, 2]), [1, 2, 3])

    def test_chain_iteration_count(self):
        for n in (10, 25, 100, 250):
            with self.subTest(n=n):
                g = generate(n, n - 1, kind="chain")
                result = bellman_ford(g)
                self.assertEqual(result.iterations, n - 1)
                self.assertEqual(result.distances, reference_distances(g)[0])
                self.assertFalse(result.negative_cycle)

    def test_potential_graph_multiple_seeds(self):
        for seed in (42, 123, 2026):
            g = generate(100, 2000, seed)
            self.assertEqual(g.digest(), generate(100, 2000, seed).digest())
            self.assertTrue(any(w < 0 for _, _, w in triples(g.edges)))
            self.assertEqual(bellman_ford(g).distances, reference_distances(g)[0])

    @staticmethod
    def samples():
        rows = []
        for mode, p, times in (("serial", 1, [9., 10., 11.]),
                               ("mpi", 1, [11., 12., 13.]),
                               ("mpi", 4, [2., 3., 4.])):
            for i, elapsed in enumerate(times, 1):
                row = dict(suite="scale", graph="random", n=100, m=2000,
                           mode=mode, p=p, ok=1, time_s=elapsed, repeat=i,
                           seed=42, digest="test", iterations=4, negative_edges=100)
                row.update(dict.fromkeys(STAGES, 0.0))
                row["relaxation_s"] = elapsed
                rows.append(row)
        return rows

    def test_summary_metrics(self):
        row = summarize(self.samples())[-1]
        self.assertEqual(row["median_s"], 3.)
        self.assertAlmostEqual(row["speedup"], 10 / 3)
        self.assertEqual(row["mpi_speedup"], 4.)
        self.assertEqual(row["mpi_efficiency_pct"], 100.)
        self.assertEqual(row["std_s"], statistics.stdev([2., 3., 4.]))
        self.assertAlmostEqual(row["cv_pct"], 100 / 3)
        self.assertEqual(row["mean_out_degree"], 20.)
        self.assertEqual(row["negative_edges"], 100)
        self.assertAlmostEqual(sum(row[k.replace("_s", "_pct")] for k in STAGES), 100.)

    def test_reject_mixed_seeds(self):
        rows = self.samples()
        rows[-1]["seed"] = 123
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_single_sample_has_no_variance(self):
        row = summarize([self.samples()[0]])[0]
        self.assertEqual(row["cv_pct"], "")
        self.assertEqual(row["std_s"], "")


if __name__ == "__main__":
    unittest.main()
