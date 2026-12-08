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
    return [(s, kind, n, m) for s, configs in groups.items() if suite in ("all", s)
            for kind, n, m in configs]


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write UTF-8 CSV with a stable header."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
        # Shares from each run's critical rank; phase shares are averaged
        # over repeats for a decomposition that sums to 100%.
        shares = {name.replace("_s", "_pct"): statistics.mean(
            100 * float(r[name]) / float(r["time_s"]) for r in group) for name in STAGES}
        output.append(dict(suite=suite, graph=kind, n=n, m=m, mode=mode, p=p,
                           repeats=len(group), iterations=group[0]["iterations"],
                           median_s=t, min_s=min(times), max_s=max(times),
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
    parser.add_argument("--suite", choices=("all", "strong", "density", "iterations"), default="strong")
    parser.add_argument("--processes", nargs="+", type=int, default=[1, 2, 3, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--launcher", nargs="+", default=["mpiexec"])
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Smaller smoke benchmark")
    parser.add_argument("--serial-only", action="store_true", help="Control run without MPI")
    args = parser.parse_args()
    if min(args.processes) < 1 or args.repeats < 1:
        parser.error("Processes and repeats must be positive")
    processes = sorted(set([1, *args.processes]))
    args.output.mkdir(parents=True, exist_ok=True)
    configs = cases(args.suite, args.quick)
    metadata = dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                    logical_cpus=os.cpu_count(), suite=args.suite, quick=args.quick,
                    cases=configs, processes=[] if args.serial_only else processes,
                    repeats=args.repeats, seed=args.seed, launcher=args.launcher,
                    serial_only=args.serial_only)
    if not args.serial_only:
        from mpi4py import MPI
        metadata["mpi_library"] = MPI.Get_library_version().strip()
    (args.output / "environment.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = []
    for suite, kind, n, m in configs:
        for mode, p in [("serial", 1)] + ([] if args.serial_only else [("mpi", p) for p in processes]):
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
            if len(parsed) != args.repeats or not all(r["ok"] and r["p"] == p for r in parsed):
                raise RuntimeError(f"Invalid output: {completed.stdout}\n{completed.stderr}")
            rows.extend({"suite": suite, **row} for row in parsed)
        group = [r for r in rows if (r["suite"], r["graph"], r["n"], r["m"]) == (suite, kind, n, m)]
        if len({(r["digest"], r["iterations"], r["negative_cycle"]) for r in group}) != 1:
            raise RuntimeError("Serial/MPI graph or iteration mismatch")
        # Persist only complete cases, so an interrupted run remains inspectable.
        write_csv(args.output / "raw.csv", rows)
        write_csv(args.output / "summary.csv", summarize(rows))
    print(f"Done: {len(rows)} actual measurements.")


if __name__ == "__main__":
    main()
