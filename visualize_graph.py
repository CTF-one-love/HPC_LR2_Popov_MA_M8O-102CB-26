"""Draw a demonstration graph with weights and computed distances."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

from graph import INF, example, triples
from shortest_paths import bellman_ford


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=("demo", "negative-cycle", "unreachable-cycle"), default="demo")
    parser.add_argument("--output", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    g = example(args.graph)
    result = bellman_ford(g)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(g.n))
    graph.add_weighted_edges_from(triples(g.edges))
    pos = ({0:(0,0), 1:(1,1), 2:(1,-1), 3:(2,0), 4:(3,0)} if args.graph == "demo"
           else nx.spring_layout(graph, seed=42))
    labels = {v: (f"{v}\nd={'∞' if result.distances[v] == INF else result.distances[v]}"
                  if not result.negative_cycle else str(v)) for v in graph.nodes}
    fig, ax = plt.subplots(figsize=(9,5))
    nx.draw_networkx(graph, pos, labels=labels, node_size=1400, font_size=11,
                     arrows=True, arrowsize=20, ax=ax)
    nx.draw_networkx_edge_labels(graph, pos, edge_labels=nx.get_edge_attributes(graph,"weight"), ax=ax)
    ax.set_title("Достижимый отрицательный цикл" if result.negative_cycle else "Кратчайшие расстояния от вершины 0")
    ax.set_axis_off()
    args.output.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(args.output / f"graph_{args.graph}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
