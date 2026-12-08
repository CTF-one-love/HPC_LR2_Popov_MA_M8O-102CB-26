"""Run reproducible suites and export raw and summary CSV files."""

import argparse
import csv
import json
from pathlib import Path
import platform
import os
import statistics
import subprocess
import sys

from shortest_paths import PHASES

ROOT = Path(__file__).resolve().parent
STAGES = [f"{name}_s" for name in PHASES] + ["other_s"]
BASE_SUITES = ("strong", "density", "iterations")
EXTENDED_SUITES = ("strong", "scale", "chain")


def suite_processes(suite: str, selection: str, processes: list[int] | None) -> list[int]:
    """Use a per-suite process grid unless the user explicitly overrides it."""
    if processes is not None:
        return sorted(set([1, *processes]))
    if selection in ("extended", "scale", "chain"):
        return [1, 2, 3, 4, 8, 12, 16, 24] if suite == "strong" else [1, 2, 4, 8]
    return [1, 2, 3, 4]



def cases(suite: str, quick: bool = False) -> list[tuple[str, str, int, int]]:
    """Return suite, graph kind, n and m for each case."""
    groups = {
        "strong": [("random", 1000, 10000), ("random", 5000, 100000)],
        "density": [("random", 1000, m) for m in (4000, 10000, 50000, 100000, 500000)],
        "iterations": [("random", 500, 2000), ("banded", 500, 2000),
                       ("chain", 500, 499)],
    }
    if quick:
        groups = {"strong": [("random", 100, 1000), ("random", 200, 4000)],
                  "density": [("random", 100, m) for m in (400, 1000, 3000)],
                  "iterations": [("random", 100, 400), ("banded", 100, 400),
                                 ("chain", 100, 99)]}
    sizes = (20, 50, 100) if quick else (100, 500, 1000, 2500, 5000, 10000, 25000)
    groups["scale"] = [("random", n, n * (4 if quick else 20)) for n in sizes]
    chain_sizes = (10, 25, 50) if quick else (100, 250, 500, 1000, 2000)
    groups["chain"] = [("chain", n, n - 1) for n in chain_sizes]
    selected = BASE_SUITES if suite == "all" else EXTENDED_SUITES if suite == "extended" else (suite,)
    return [(s, kind, n, m) for s in selected for kind, n, m in groups[s]]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write UTF-8 CSV with a stable header."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate medians and both speedup baselines from verified samples."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("suite", "graph", "n", "m", "mode", "p"))
        groups.setdefault(key, []).append(row)
    med = {key: statistics.median(float(x["time_s"]) for x in group)
           for key, group in groups.items()}
    output = []
    for key, group in groups.items():
        suite, kind, n, m, mode, p = key
        baseline = med[(*key[:4], "serial", 1)]
        mpi_base = med.get((*key[:4], "mpi", 1))
        if any(int(r["ok"]) != 1 for r in group):
            raise ValueError("Invalid benchmark sample")
        if len({r["digest"] for r in group}) != 1 or len({r["iterations"] for r in group}) != 1:
            raise ValueError("Non-reproducible graph or iteration count")
        t = med[key]
        if t <= 0:
            raise ValueError("Nonpositive timer duration")
        speed = baseline / t
        times = [float(r["time_s"]) for r in group]
        mean = statistics.mean(times)
        deviation = statistics.stdev(times) if len(times) > 1 else None
        if len({r.get("seed") for r in group}) != 1:
            raise ValueError("Do not pool different graph seeds")
        # Shares from each run's critical rank; phase shares are averaged
        # over repeats for a decomposition that sums to 100%.
        shares = {name.replace("_s", "_pct"): statistics.mean(
            100 * float(r[name]) / float(r["time_s"]) for r in group) for name in STAGES}
        output.append(dict(suite=suite, graph=kind, n=n, m=m, mode=mode, p=p,
                           repeats=len(group), iterations=group[0]["iterations"],
                           median_s=t, min_s=min(times), max_s=max(times),
                           mean_s=mean, std_s=deviation if deviation is not None else "",
                           cv_pct=100 * deviation / mean if deviation is not None else "",
                           seed=group[0].get("seed", ""), digest=group[0]["digest"],
                           density=m / (n * (n - 1)) if n > 1 else 0.0,
                           mean_out_degree=m / n,
                           negative_edges=group[0].get("negative_edges", ""),
                           speedup=speed, efficiency_pct=100 * speed / p,
                           mpi_speedup=mpi_base / t if mode == "mpi" and mpi_base else "",
                           mpi_efficiency_pct=100 * mpi_base / (t * p) if mode == "mpi" and mpi_base else "",
                           cost=p*t, overhead=p*t-baseline,
                           iteration_s=(statistics.median(sum(float(r[f"{phase}_s"]) for phase in
                              ("relaxation", "communication", "convergence")) for r in group)
                              / int(group[0]["iterations"]) if int(group[0]["iterations"]) else 0),
                           edges_per_s=int(group[0]["iterations"]) * m / t, **shares))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "extended", "strong", "density", "iterations", "scale", "chain"), default="strong")
    parser.add_argument("--processes", nargs="+", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--launcher", nargs="+", default=["mpiexec"])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results in output folder")
    parser.add_argument("--quick", action="store_true", help="Smaller smoke benchmark")
    parser.add_argument("--serial-only", action="store_true", help="Control run without MPI")
    args = parser.parse_args()
    extended = args.suite in ("extended", "scale", "chain")
    if args.repeats is None:
        args.repeats = 10 if extended else 5
    if (args.processes is not None and min(args.processes) < 1) or args.repeats < 1:
        parser.error("Processes and repeats must be positive")
    if args.output is None:
        args.output = Path("results/extended" if extended else "results")
    args.output.mkdir(parents=True, exist_ok=True)
    targets = [args.output / name for name in ("raw.csv", "summary.csv", "environment.json")]
    if any(path.exists() for path in targets) and not args.overwrite:
        parser.error("Output already contains results. Choose a new --output (or explicit --overwrite).")
    configs = cases(args.suite, args.quick)
    process_grid = {s: [] if args.serial_only else suite_processes(s, args.suite, args.processes)
                    for s, _, _, _ in configs}
    planned = args.repeats * sum(1 + len(process_grid[s]) for s, _, _, _ in configs)
    metadata = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                    logical_cpus=os.cpu_count(), suite=args.suite, quick=args.quick,
                    cases=configs, processes=sorted({p for values in process_grid.values() for p in values}),
                    processes_by_suite=process_grid, planned_measurements=planned,
                    repeats=args.repeats, seed=args.seed, launcher=args.launcher,
                    serial_only=args.serial_only)
    if not args.serial_only:
        from mpi4py import MPI
        metadata["mpi_library"] = MPI.Get_library_version().strip()
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    # Remove stale CSVs only after explicit overwrite and successful setup.
    if args.overwrite:
        for path in targets[:2]:
            path.unlink(missing_ok=True)
    print(f"Planned: {planned} measurements; output: {args.output}", flush=True)
    rows = []
    for suite, kind, n, m in configs:
        for mode, p in [("serial", 1)] + [("mpi", p) for p in process_grid[suite]]:
            print(f"{suite}: {kind}, n={n}, m={m}, {mode}, p={p}", flush=True)
            command = [sys.executable, str(ROOT / "main.py"), mode, "--graph", kind,
                       "--vertices", str(n), "--edges", str(m), "--seed", str(args.seed),
                       "--repeats", str(args.repeats)]
            if mode == "mpi":
                command = [*args.launcher, "-n", str(p), sys.executable, "-m", "mpi4py", *command[1:]]
            completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            if completed.returncode:
                raise RuntimeError(f"Command failed: {command}\n{completed.stdout}\n{completed.stderr}")
            parsed = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
            if (len(parsed) != args.repeats or
                {r["repeat"] for r in parsed} != set(range(1, args.repeats + 1)) or
                not all(r["ok"] and r["p"] == p and r["mode"] == mode
                        and r["n"] == n and r["m"] == m and r["graph"] == kind
                        and r["seed"] == args.seed for r in parsed)):
                raise RuntimeError(f"Invalid output: {completed.stdout}\n{completed.stderr}")
            rows.extend({"suite": suite, **row} for row in parsed)
        group = [r for r in rows if (r["suite"], r["graph"], r["n"], r["m"]) == (suite, kind, n, m)]
        if len({(r["digest"], r["iterations"], r["negative_cycle"], r["negative_edges"]) for r in group}) != 1:
            raise RuntimeError("Serial/MPI graph or iteration mismatch")
        if any(r["negative_cycle"] for r in group):
            raise RuntimeError("Unexpected negative cycle in generated graph")
        if kind == "chain" and any(r["iterations"] != n - 1 for r in group):
            raise RuntimeError("Chain iteration count must equal n-1")
        # Persist only complete cases, so an interrupted run remains inspectable.
        write_csv(args.output / "raw.csv", rows)
        write_csv(args.output / "summary.csv", summarize(rows))
    print(f"Done: {len(rows)} actual measurements.")


if __name__ == "__main__":
    main()
