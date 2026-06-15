from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import yaml

from src.network.node import StockPoint


@dataclass
class BuiltNetwork:
    """Container returned by the network builder."""

    graph: nx.DiGraph
    stock_points: dict[int, StockPoint]
    location_lead_time_matrix: list[list[int]]

def _require_keys(data: dict[str, Any], keys: list[str], context: str) -> None:
    """Raise a helpful error if required keys are missing."""
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError(f"Missing required key(s) in {context}: {missing}")

def _parse_yaml(config_path: str | Path) -> dict[str, Any]:
    """Read and parse a YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"YAML config file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("YAML root must be a mapping/object.")
    return config


def _build_location_lead_time_matrix(
    num_locations: int,
    links: list[dict[str, Any]],
) -> list[list[int]]:
    """Build a sparse location->location lead-time matrix from YAML links."""
    matrix: list[list[int | None]] = [
        [None for _ in range(num_locations)] for _ in range(num_locations)
    ]

    for link in links:
        _require_keys(
            link,
            ["from_id", "to_id", "lead_time"],
            context="links.location_to_location[]",
        )
        source_id = int(link["from_id"])
        target_id = int(link["to_id"])
        lead_time = int(link["lead_time"])

        if not (0 <= source_id < num_locations):
            raise ValueError(f"Invalid from_id in link: {source_id}")
        if not (0 <= target_id < num_locations):
            raise ValueError(f"Invalid to_id in link: {target_id}")
        if lead_time < 0:
            raise ValueError("Link lead_time must be >= 0.")
        if matrix[source_id][target_id] is not None:
            raise ValueError(
                f"Duplicate link found for location {source_id} -> {target_id}."
            )
        matrix[source_id][target_id] = lead_time

    return [
        [int(value) if value is not None else 0 for value in row]
        for row in matrix
    ]


def build_network_from_dict(config: dict[str, Any]) -> BuiltNetwork:
    """Build a multi-echelon inventory network from a parsed YAML dict."""

    _require_keys(config, ["stock_points", "links"], context="root")

    stock_points_raw = config["stock_points"]
    links_raw = config["links"]

    if not isinstance(stock_points_raw, list):
        raise ValueError("'stock_points' must be a list.")
    if not isinstance(links_raw, dict):
        raise ValueError("'links' must be a mapping/object.")

    _require_keys(links_raw, ["location_to_location"], context="links")
    location_links = links_raw["location_to_location"]
    if not isinstance(location_links, list):
        raise ValueError("links.location_to_location must be a list.")

    stock_points_sorted = sorted(stock_points_raw, key=lambda item: int(item["id"]))
    stock_point_ids = [int(item["id"]) for item in stock_points_sorted]

    if len(set(stock_point_ids)) != len(stock_point_ids):
        raise ValueError("Stock point IDs must be unique.")

    expected_location_ids = list(range(len(stock_point_ids)))
    if stock_point_ids != expected_location_ids:
        raise ValueError(
            "Location IDs must be contiguous and start at 0. "
            f"Expected {expected_location_ids}, got {stock_point_ids}."
        )


    location_lead_time_matrix = _build_location_lead_time_matrix(
        num_locations=len(stock_point_ids),
        links=location_links,
    )


    graph = nx.DiGraph(name=config.get("name", "multi_echelon_inventory_network"))

    stock_points: dict[int, StockPoint] = {}

    for stock_cfg in stock_points_sorted:
        _require_keys(
            stock_cfg,
            ["id", "name", "h"],
            context="stock_points[]",
        )

        stock_id = int(stock_cfg["id"])

        if not any(k in stock_cfg for k in ("b", "b_external", "b_internal")):
            raise ValueError(
                f"Stock point {stock_id} must specify 'b' (or 'b_external'/'b_internal')."
            )
        b_default = float(stock_cfg.get("b", 0.0))
        b_ext = float(stock_cfg.get("b_external", b_default))
        b_int = float(stock_cfg.get("b_internal", b_default))

        stockpoint = StockPoint(
            node_id=stock_id,
            name=str(stock_cfg["name"]),
            holding_cost=float(stock_cfg["h"]),
            backorder_cost_external=b_ext,
            backorder_cost_internal=b_int,
            capacity=float(stock_cfg.get("capacity", 0.0)),
            initial_inventory=float(stock_cfg.get("initial_inventory", 0.0)),
            external_demand=bool(stock_cfg.get("external_demand", False)),
            external_value=float(stock_cfg.get("external_value", 0.0)),
            external_low=int(stock_cfg.get("external_low", 0)),
            external_high=int(stock_cfg.get("external_high", 0)),
            poisson_demand=bool(stock_cfg.get("poisson_demand", False)),
            demand_data=bool(stock_cfg.get("demand_data", False)),
            demand_data_path=str(stock_cfg.get("demand_data_path", None)),
            MOQ=int(stock_cfg.get("MOQ", 0)),
            rounding_value=int(stock_cfg.get("rounding_value", 1)),
            base_forecast=int(stock_cfg.get("base_forecast",0)),
            max_order_quantity=float(stock_cfg.get("max_order_quantity", 0.0)),
            inventory_cap=float(stock_cfg.get("inventory_cap", 0.0)),
            in_transit_cap=float(stock_cfg.get("in_transit_cap", 0.0)),
            demand_cap=float(stock_cfg.get("demand_cap", 0.0)),
            zinb=dict(stock_cfg.get("zinb", {}) or {}),
            zinb_path=str(stock_cfg.get("zinb_path", "") or ""),
            zinb_key=str(stock_cfg.get("zinb_key", "") or ""),
        )
        stock_points[stock_id] = stockpoint

        graph.add_node(
            stock_id,
            node_id=stock_id,
            label=stockpoint.name,
            data=stockpoint,
        )

    for link in location_links:

        _require_keys(
            link,
            ["from_id", "to_id", "lead_time"],
            context="links.location_to_location[]",
        )
        
        source_id = int(link["from_id"])
        target_id = int(link["to_id"])
        lead_time = int(link["lead_time"])

        if source_id not in graph:
            raise ValueError(f"Unknown from_id in link: {source_id}")
        if target_id not in graph:
            raise ValueError(f"Unknown to_id in link: {target_id}")
        if lead_time < 0:
            raise ValueError("Link lead_time must be >= 0.")
        
        graph.add_edge(
            source_id,
            target_id,
            lead_time=lead_time,
        )
        
        stock_points[target_id].upstream_lead_times[source_id] = lead_time
        stock_points[source_id].downstream_lead_times[target_id] = lead_time

    return BuiltNetwork(
        graph=graph,
        stock_points=stock_points,
        location_lead_time_matrix=location_lead_time_matrix,
    )


def build_network_from_yaml(config_path: str | Path) -> BuiltNetwork:
    """Load YAML config and build the multi-echelon inventory network."""
    config = _parse_yaml(config_path)
    return build_network_from_dict(config)


def plot_network_graph(
    built_network: BuiltNetwork,
    *,
    figsize: tuple[float, float] = (11, 7),
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot the directed graph with parent nodes at the top and node config annotations."""
    graph = built_network.graph

    layer_map: dict[Any, int] = {node: 0 for node in graph.nodes()}
    try:
        for node in nx.topological_sort(graph):
            preds = list(graph.predecessors(node))
            if preds:
                layer_map[node] = max(layer_map[p] for p in preds) + 1
    except nx.NetworkXUnfeasible:
        pass

    from collections import defaultdict
    layer_nodes: dict[int, list[Any]] = defaultdict(list)
    for node, layer in layer_map.items():
        layer_nodes[layer].append(node)

    max_layer_width = max(len(v) for v in layer_nodes.values())
    x_spacing = max(2.0, max_layer_width * 1.5)
    y_spacing = 2.5

    pos: dict[Any, tuple[float, float]] = {}
    for layer, nodes in layer_nodes.items():
        nodes_sorted = sorted(nodes)
        n = len(nodes_sorted)
        for i, node in enumerate(nodes_sorted):
            x = (i - (n - 1) / 2.0) * x_spacing
            y = -float(layer) * y_spacing
            pos[node] = (x, y)

    plt.figure(figsize=figsize)
    ax = plt.gca()

    node_colors = []
    labels: dict[Any, str] = {}
    for node_key, data in graph.nodes(data=True):
        labels[node_key] = str(data.get("label", node_key))
        node_data = data.get("data")
        if node_data is not None and getattr(node_data, "external_demand", False):
            node_colors.append("tab:green")
        else:
            node_colors.append("tab:blue")

    nx.draw_networkx_nodes(
        graph,
        pos,
        node_color=node_colors,
        node_size=2000,
        alpha=0.9,
        ax=ax,
    )

    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=20,
        width=1.5,
        edge_color="black",
        connectionstyle="arc3,rad=0.05",
        ax=ax,
    )

    nx.draw_networkx_labels(graph, pos, labels=labels, font_size=10, font_weight="bold", font_color="white", ax=ax)

    edge_labels = {
        (u, v): f"LT={d.get('lead_time', '?')}"
        for u, v, d in graph.edges(data=True)
        if "lead_time" in d
    }
    nx.draw_networkx_edge_labels(
        graph,
        pos,
        edge_labels=edge_labels,
        font_size=9,
        label_pos=0.5,
        ax=ax,
    )

    for node_key, data in graph.nodes(data=True):
        sp: StockPoint | None = data.get("data")
        if sp is None:
            continue

        lines = [
            f"h={sp.holding_cost}",
            f"b_ext={sp.backorder_cost_external}",
            f"b_int={sp.backorder_cost_internal}",
        ]
        if sp.capacity < float("inf"):
            lines.append(f"cap={sp.capacity}")
        if sp.initial_inventory != 0.0:
            lines.append(f"inv0={sp.initial_inventory}")

        annotation = "\n".join(lines)
        x, y = pos[node_key]
        ax.annotate(
            annotation,
            xy=(x, y),
            xycoords="data",
            xytext=(40, -10),
            textcoords="offset points",
            fontsize=8,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", edgecolor="gray", alpha=0.85),
        )

    plt.title(str(graph.graph.get("name", "multi_echelon_inventory_network")))
    ax.margins(0.3)
    plt.axis("off")
    plt.tight_layout()

    if save_path is not None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    default_path = Path(__file__).resolve().parent.parent / "configs" / "example_network.yaml"
    built = build_network_from_yaml(default_path)

    print(f"Graph: {built.graph.graph.get('name', '<unnamed>')}")
    print(f"Nodes: {built.graph.number_of_nodes()}")
    print(f"Edges: {built.graph.number_of_edges()}")
    print("Stock points:", [sp.name for sp in built.stock_points.values()])

    plot_network_graph(
        built,
        save_path=Path(__file__).resolve().parent.parent / "network_plot.png",
        show=True,
    )
