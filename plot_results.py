"""Create publication-ready PNG and SVG charts from verified benchmark CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter


MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<")


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for k, v in row.items():
            if k not in ("suite", "graph", "mode", "digest") and v != "":
                row[k] = float(v)
    return rows


def fmt(value: float) -> str:
    return f"{value:.3g}"


def annotate(ax, x, y, labels, index=0, extrema="max"):
    if labels == "none":
        return
    best = (min if extrema == "min" else max)(range(len(y)), key=y.__getitem__)
    ids = range(len(y)) if labels == "all" else sorted({0, len(y)-1, best})
    for i in ids:
        ax.annotate(fmt(y[i]), (x[i], y[i]), xytext=(3, 7 + 7*(index % 2)),
                    textcoords="offset points", fontsize=8,
                    ha="left" if i < len(y)-1 else "right")


def save(fig, ax, output, name, xlabel, ylabel, title):
    ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
    ax.grid(True, alpha=.25)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=9, loc="best")
    ax.margins(x=.08, y=.15)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def grouped(rows, fields):
    groups = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        groups.setdefault(key, []).append(row)
    return groups


def line_chart(rows, output, labels, name, metric, ylabel, title, *,
               ideal=None, errors=False, extrema="max"):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ticks = sorted({int(r["p"]) for r in rows})
    for i, ((kind, n, m), group) in enumerate(grouped(rows, ("graph", "n", "m")).items()):
        group.sort(key=lambda r: r["p"])
        x = [r["p"] for r in group]
        y = [r[metric] for r in group]
        label = f"{kind}: n={int(n):,}, m={int(m):,}"
        if errors:
            yerr = [[v-r["min_s"] for v,r in zip(y,group)],
                    [r["max_s"]-v for v,r in zip(y,group)]]
            ax.errorbar(x, y, yerr=yerr, marker=MARKERS[i % len(MARKERS)],
                        capsize=3, label=label)
        else:
            ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], label=label)
        annotate(ax, x, y, labels, i, extrema)
    if ideal == "speed":
        ax.plot(ticks, ticks, "--", label="Идеальное S = p")
    elif ideal == "efficiency":
        ax.axhline(100, linestyle="--", label="Идеальная E = 100%")
    elif ideal == "zero":
        ax.axhline(0, linestyle="--", label="Нулевая разность")
    ax.set_xticks(ticks)
    save(fig, ax, output, name, "Количество MPI-процессов, p", ylabel, title)


def density_chart(rows, output, labels):
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, ((mode, p), group) in enumerate(grouped(rows, ("mode", "p")).items()):
        group.sort(key=lambda r: r["m"])
        x, y = [r["m"] for r in group], [r["median_s"] for r in group]
        label = "Последовательный" if mode == "serial" else f"MPI, p={int(p)}"
        ax.errorbar(x, y, yerr=[[v-r["min_s"] for v,r in zip(y,group)],
                              [r["max_s"]-v for v,r in zip(y,group)]],
                    marker=MARKERS[i % len(MARKERS)], capsize=3, label=label)
        annotate(ax, x, y, labels, i)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(ScalarFormatter())
    save(fig, ax, output, "06_density", "Число рёбер, m (лог. шкала)",
         "Время T, с (лог. шкала)", "Влияние плотности графа при фиксированном n")


def stages_chart(rows, output, labels):
    if not rows:
        return
    # One fixed input; average per-run shares of the critical rank.
    case = max(rows, key=lambda r: (r["n"], r["m"]))
    group = sorted([r for r in rows if (r["n"], r["m"], r["graph"]) ==
                    (case["n"], case["m"], case["graph"])], key=lambda r:r["p"])
    x = [int(r["p"]) for r in group]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bottom = [0.] * len(x)
    for name, title in [("distribution_pct", "Распределение"), ("relaxation_pct", "Релаксация"),
                        ("communication_pct", "Allreduce (включая ожидание)"),
                        ("convergence_pct", "Сходимость"), ("cycle_detection_pct", "Проверка цикла"),
                        ("other_pct", "Прочее")]:
        y = [r[name] for r in group]
        ax.bar(x, y, bottom=bottom, label=title, width=.6)
        if labels != "none" and name in ("communication_pct", "relaxation_pct"):
            for i, (p, v) in enumerate(zip(x,y)):
                if v >= 4:
                    ax.text(p, bottom[i]+v/2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
        bottom = [a+b for a,b in zip(bottom,y)]
    ax.set_xticks(x)
    ax.set_ylim(0, 110)
    save(fig, ax, output, "07_stages", "Количество MPI-процессов, p", "Доля времени, %",
         f"Структура времени: n={int(case['n']):,}, m={int(case['m']):,}")


def iteration_chart(rows, output, labels):
    group = [r for r in rows if r["mode"] == "serial"]
    if not group:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    names = [f"{r['graph']}\nn={int(r['n'])}, m={int(r['m'])}" for r in group]
    y = [r["iterations"] for r in group]
    bars = ax.bar(names, y)
    if labels != "none":
        ax.bar_label(bars, fmt="%.0f", padding=4)
    save(fig, ax, output, "09_iterations", "Топология графа", "Число проходов, K",
         "Количество итераций синхронной релаксации")


def size_chart(rows, output, labels, name, xfield, metric, ylabel, title,
               *, processes=None, ideal=None, errors=False, log_y=False):
    """Plot varying graph size for fixed process counts."""
    rows = [r for r in rows if r.get(metric, "") != "" and
            (processes is None or (r["mode"], int(r["p"])) in processes)]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for i, ((mode, p), group) in enumerate(grouped(rows, ("mode", "p")).items()):
        group.sort(key=lambda r: r[xfield])
        x = [r[xfield] for r in group]
        y = [r[metric] for r in group]
        label = "Последовательный" if mode == "serial" else f"MPI, p={int(p)}"
        if errors:
            yerr = [[v-r["min_s"] for v,r in zip(y,group)],
                    [r["max_s"]-v for v,r in zip(y,group)]]
            ax.errorbar(x, y, yerr=yerr, marker=MARKERS[i % len(MARKERS)],
                        capsize=3, label=label)
        else:
            ax.plot(x, y, marker=MARKERS[i % len(MARKERS)], label=label)
        annotate(ax, x, y, labels, i, "min" if errors else "max")
        if ideal == "speed" and mode == "mpi":
            ax.axhline(p, linestyle="--", label=f"Идеальное S={int(p)}")
    if ideal == "efficiency":
        ax.axhline(100, linestyle="--", label="Идеальная E=100%")
    ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_xticks(sorted({r[xfield] for r in rows}))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(axis="x", labelrotation=25)
    save(fig, ax, output, name,
         "Число вершин, n (лог. шкала)" if xfield == "n" else "Число рёбер, m (лог. шкала)",
         ylabel, title)


def load_suites(paths):
    """Later inputs replace whole suites; never pool repetitions implicitly."""
    selected = {}
    for path in paths:
        for (suite,), rows in grouped(load(path), ("suite",)).items():
            if suite in selected:
                print(f"Suite {suite}: using {path} instead of previous input")
            selected[suite] = rows
    return [row for rows in selected.values() for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", default=[Path("results/summary.csv")])
    parser.add_argument("--output", type=Path, default=Path("results/plots"))
    parser.add_argument("--labels", choices=("key", "all", "none"), default="key")
    args = parser.parse_args()
    rows = load_suites(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    strong = [r for r in rows if r["suite"] == "strong" and r["mode"] == "mpi"]
    topology = [r for r in rows if r["suite"] == "iterations"]
    for name, metric, ylabel, title, options in [
        ("01_time", "median_s", "Время Tₚ, с", "Сильное масштабирование (min–max)", dict(errors=True, extrema="min")),
        ("02_speedup", "speedup", "Ускорение Sₚ", "Ускорение относительно последовательной версии", dict(ideal="speed")),
        ("03_efficiency", "efficiency_pct", "Эффективность Eₚ, %", "Эффективность параллельного алгоритма", dict(ideal="efficiency")),
        ("04_cost", "cost", "Стоимость Cₚ, процессо-с", "Стоимость параллельных вычислений", {}),
        ("05_overhead", "overhead", "Разность Oₚ, процессо-с", "Расчётные накладные расходы", dict(ideal="zero")),
        ("10_mpi_speedup", "mpi_speedup", "Ускорение Sₚᴹᴾᴵ", "Ускорение относительно MPI на одном процессе", dict(ideal="speed")),
    ]:
        line_chart(strong, args.output, args.labels, name, metric, ylabel, title, **options)
    density_chart([r for r in rows if r["suite"] == "density"], args.output, args.labels)
    stages_chart(strong, args.output, args.labels)
    line_chart([r for r in topology if r["mode"] == "mpi"], args.output, args.labels,
               "08_iteration_time", "iteration_s", "Время итерации, с", "Влияние топологии на время итерации", extrema="min")
    iteration_chart(topology, args.output, args.labels)
    density = [r for r in rows if r["suite"] == "density"]
    scale = [r for r in rows if r["suite"] == "scale"]
    chain = [r for r in rows if r["suite"] == "chain"]
    size_chart(density, args.output, args.labels, "11_serial_vs_mpi1", "m", "median_s",
               "Время T, с (лог. шкала)", "Последовательный алгоритм и MPI на одном процессе",
               processes={("serial", 1), ("mpi", 1)}, errors=True, log_y=True)
    size_chart(density, args.output, args.labels, "12_speedup_by_edges", "m", "mpi_speedup",
               "Ускорение относительно MPI p=1", "Влияние числа рёбер при p=4",
               processes={("mpi", 4)}, ideal="speed")
    size_chart(scale, args.output, args.labels, "13_time_by_vertices", "n", "median_s",
               "Время T, с (лог. шкала)", "Размер графа при постоянном m/n",
               errors=True, log_y=True)
    size_chart(scale, args.output, args.labels, "14_speedup_by_vertices", "n", "mpi_speedup",
               "Ускорение относительно MPI p=1", "Ускорение при увеличении графа",
               processes={("mpi", 4), ("mpi", 8)}, ideal="speed")
    size_chart(scale, args.output, args.labels, "15_efficiency_by_vertices", "n", "mpi_efficiency_pct",
               "Эффективность E, %", "Эффективность при увеличении графа",
               processes={("mpi", 4), ("mpi", 8)}, ideal="efficiency")
    size_chart(chain, args.output, args.labels, "16_chain_scaling", "n", "median_s",
               "Время T, с (лог. шкала)", "Масштабирование цепочки: K=n−1",
               errors=True, log_y=True)
    line_chart([r for r in strong if r.get("cv_pct", "") != ""], args.output, args.labels,
               "17_variability", "cv_pct", "Коэффициент вариации CV, %",
               "Разброс повторных измерений (выборочное стандартное отклонение)", extrema="max")
    print(f"Charts: {args.output}")


if __name__ == "__main__":
    main()
