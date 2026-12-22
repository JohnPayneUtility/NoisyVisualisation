"""
Node styling functions for the visualization module.

This module contains functions for assigning sizes and colors to nodes
in the graph. Functions modify node attributes in place.
"""

from typing import Dict, Optional, Tuple
import networkx as nx
import numpy as np
import plotly.express as px
import plotly.colors as pc

from .config import PlotConfig
from ..common import sol_tuple_ints, lookup_map


# ---- Continuous feasibility colouring (shared by nodes, edges, colourbars and surfaces) ----

def feas_colour_bounds(values, scale: str = 'normalised') -> Tuple[float, float]:
    """(vmin, vmax) for continuous feasibility colouring.

    'fixed' -> (0, 1). 'normalised' -> the min/max of the values present (None ignored), or (0, 1) when none are.
    """
    present = [float(v) for v in values if v is not None]
    if scale == 'fixed' or not present:
        return 0.0, 1.0
    return min(present), max(present)


def scaled_colour(value: float, vmin: float, vmax: float, colorscale: str) -> str:
    """Sample `colorscale` at `value` within [vmin, vmax]; equal bounds give the midpoint (no division by zero)."""
    norm = (float(value) - vmin) / (vmax - vmin) if vmax > vmin else 0.5
    return px.colors.sample_colorscale(colorscale, float(np.clip(norm, 0.0, 0.9999)))[0]


def continuous_feas_map(config: PlotConfig, opt_feas_map: Optional[Dict], neigh_feas_map: Optional[Dict]):
    """The map that LON node colouring reads continuously, or None for fitness/binary/basic colouring.

    'neigh' -> neighbourhood feasibility (true or noisy, whichever was selected); 'feasible' with the noisy
    feasibility source -> noisy node feasibility proportions (never thresholded).
    """
    mode = config.lon.node_colour_mode
    if mode == 'neigh':
        return neigh_feas_map or {}
    if mode == 'feasible' and config.lon.feas_source == 'noisy':
        return opt_feas_map or {}
    return None


def apply_generation_coloring(G: nx.MultiDiGraph, colorscale: str = "Viridis") -> None:
    """
    Apply generation-based coloring to nodes in the graph.

    Colors nodes based on their generation index, using a continuous colorscale.
    Nodes without a gen_idx attribute are not modified.

    Args:
        G: NetworkX MultiDiGraph to modify
        colorscale: Name of the Plotly colorscale to use
    """
    # Collect all gen_idx to find maximum
    gens = [
        int(d.get("gen_idx"))
        for _, d in G.nodes(data=True)
        if d.get("gen_idx") is not None
    ]
    if not gens:
        return  # no-op if missing

    gmax = max(gens)
    span = max(gmax, 1)  # avoid divide-by-zero if only one generation

    scale = pc.get_colorscale(colorscale)

    def interp_color(t):
        return pc.sample_colorscale(scale, t)[0]

    for n, d in G.nodes(data=True):
        gen = d.get("gen_idx")
        if gen is None:
            continue

        t = gen / span  # Normalize generation into 0..1
        d["color_val"] = t
        d["color"] = interp_color(t)


def apply_node_sizes(
    G: nx.MultiDiGraph,
    config: PlotConfig,
    optimum: Optional[float] = None,
    visit_prop_map: Optional[Dict] = None,
) -> None:
    """
    Calculate and assign sizes to all nodes in the graph.

    Node sizes are determined based on node type:
    - LON nodes: sized by visit proportion (if config.lon.visit_proportion_size) or sum of incoming edge weights
    - STN_MO nodes: sized by front size: all its solutions counted with repeats (n_observations) when
      config.mo_node_size is 'all', its unique solutions (front_size) when 'unique'
    - STN nodes: sized by iteration count
    - Other nodes: default size of 1

    Args:
        G: NetworkX MultiDiGraph to modify
        config: PlotConfig object with size settings
        optimum: Optional optimum fitness value for highlighting
        visit_prop_map: String-keyed map of solution -> visit proportion (0..1)
    """
    STN_node_min = config.node_size.stn_min
    STN_node_max = config.node_size.stn_max
    LON_node_min = config.node_size.lon_min
    LON_node_max = config.node_size.lon_max

    # Normalize solution iterations for STN nodes
    stn_iterations = [
        G.nodes[node].get('iterations', 1)
        for node in G.nodes()
        if "STN" in node and "MO" not in node
    ]
    if stn_iterations:
        min_STN_iter = min(stn_iterations)
        max_STN_iter = max(stn_iterations)
    else:
        min_STN_iter = max_STN_iter = 1

    # Determine front sizes for multiobjective, by the selected count: every node the STN_MO branch below sizes
    # (STN_MO and STN_MO_Noise) shares one range, so no node falls outside [stn_min, stn_max]
    def mo_front_size(d):
        if config.mo_node_size == 'all' and d.get("n_observations") is not None:
            return d["n_observations"]
        return d.get("front_size", 1)

    front_sizes = [mo_front_size(d) for _, d in G.nodes(data=True) if "STN_MO" in d.get("type", "")]
    if front_sizes:
        min_front_size, max_front_size = min(front_sizes), max(front_sizes)
    else:
        min_front_size = max_front_size = 1

    # Assign node sizes
    for node, data in G.nodes(data=True):
        if "Local Optimum" in node:
            if config.lon.visit_proportion_size and visit_prop_map:
                solution = G.nodes[node].get('solution')
                vp = lookup_map(visit_prop_map, solution) if solution is not None else 0.0
                node_size = LON_node_min + float(vp) * (LON_node_max - LON_node_min)
            else:
                # Default: weight is the sum of incoming edge weights
                incoming_edges = G.in_edges(node, data=True)
                node_weight = sum(edge_data.get('weight', 0) for _, _, edge_data in incoming_edges)
                node_size = LON_node_min + node_weight * (LON_node_max - LON_node_min)
                G.nodes[node]['weight'] = node_weight

        elif "STN_MO" in data.get("type", ""):
            # Multiobjective STN nodes: use front size to scale node size
            front_size = mo_front_size(data)
            # Normalise within observed range across all STN_MO nodes
            node_size = STN_node_min + (
                (front_size - min_front_size) / (max_front_size - min_front_size)
                if max_front_size > min_front_size else 0.5
            ) * (STN_node_max - STN_node_min)
            G.nodes[node]["size"] = node_size
            continue  # skip remaining checks, already set size

        elif data.get('type') == 'STN_ALT':
            node_size = STN_node_min

        elif "STN" in node:
            # For STN/SO nodes: weight comes from the 'iterations' attribute
            iter_val = G.nodes[node].get('iterations', 1)
            # Normalize to the 0-1 range
            norm_iter = (iter_val - min_STN_iter) / (max_STN_iter - min_STN_iter) if max_STN_iter > min_STN_iter else 0.5
            node_size = STN_node_min + norm_iter * (STN_node_max - STN_node_min)
            if optimum is not None and data.get('fitness') == optimum and "Noisy" not in node:
                node_size = STN_node_max

        else:
            # For any other node, assign a default size of 1
            node_size = 1

        # Set the computed size as a node property
        G.nodes[node]['size'] = node_size


def apply_node_colors(
    G: nx.MultiDiGraph,
    config: PlotConfig,
    opt_feas_map: Optional[Dict] = None,
    neigh_feas_map: Optional[Dict] = None,
    optimum: Optional[float] = None
) -> None:
    """
    Apply colors to nodes based on their type and configuration settings.

    STN nodes are colored based on their role (start/end) or default color.
    LON nodes are colored based on the selected mode (fitness, feasibility, neighbor).

    Args:
        G: NetworkX MultiDiGraph to modify
        config: PlotConfig object with color settings
        opt_feas_map: Optional mapping of solutions to feasibility values
        neigh_feas_map: Optional mapping of solutions to neighbor feasibility proportions
        optimum: Optional optimum fitness value for highlighting
    """
    node_colour_mode = config.lon.node_colour_mode
    opt_feas_map = opt_feas_map or {}
    neigh_feas_map = neigh_feas_map or {}

    # Compute fitness range among LON nodes for 'fitness' mode colouring
    local_optimum_nodes = [node for node in G.nodes() if "Local Optimum" in node]
    if local_optimum_nodes:
        all_fitness = [G.nodes[node]['fitness'] for node in local_optimum_nodes]
        min_fit = min(all_fitness)
        max_fit = max(all_fitness)
    else:
        min_fit = max_fit = 0.0

    # Continuous feasibility colouring ('neigh', or 'feasible' with the noisy source): one map, one set of bounds
    cont_map = continuous_feas_map(config, opt_feas_map, neigh_feas_map)
    if cont_map is not None:
        cont_vals = [lookup_map(cont_map, sol_tuple_ints(G.nodes[node].get('solution', [])))
                     for node in local_optimum_nodes]
        min_feas, max_feas = feas_colour_bounds(cont_vals, config.lon.feas_scale)

    # Node colours
    for node, data in G.nodes(data=True):
        if "STN" in node and "Local Optimum" not in node:
            if data.get('start_node', False):
                data['color'] = 'yellow'
            elif data.get('end_node', False):
                data['color'] = 'brown'
            continue

        if "Local Optimum" in node:
            sol_tuple = sol_tuple_ints(data.get('solution', []))

            if node_colour_mode == 'fitness':
                # Continuous colourscale across LON fitness range
                if max_fit > min_fit:
                    norm = (float(data['fitness']) - min_fit) / (max_fit - min_fit)
                else:
                    norm = 0.5
                data['color'] = px.colors.sample_colorscale(config.colorscale, float(np.clip(norm, 0.0, 0.9999)))[0]

            elif cont_map is not None:
                # Neighbourhood feasibility, or noisy node feasibility: continuous proportions
                p = lookup_map(cont_map, sol_tuple)
                data['color'] = scaled_colour(p, min_feas, max_feas, config.colorscale) if p is not None else 'grey'

            elif node_colour_mode == 'feasible':
                # True node feasibility: binary, drawn with the colourscale's end colours (feasible = max,
                # infeasible = min), the same colours the continuous paths give full and zero feasibility
                feas = lookup_map(opt_feas_map, sol_tuple)
                data['color'] = (scaled_colour(1.0 if int(feas) == 1 else 0.0, 0.0, 1.0, config.colorscale)
                                 if feas is not None else 'grey')

            else:
                data['color'] = 'grey'

            # Keep the "optimum = red" override ONLY when in fitness mode
            if node_colour_mode == 'fitness' and optimum is not None and data.get('fitness') == optimum and "Noisy" not in node:
                data['color'] = 'red'


def style_nodes(
    G: nx.MultiDiGraph,
    config: PlotConfig,
    opt_feas_map: Optional[Dict] = None,
    neigh_feas_map: Optional[Dict] = None,
    visit_prop_map: Optional[Dict] = None,
) -> None:
    """
    Apply all node styling (sizes, colors, and generation coloring).

    This is the main entry point for node styling that combines all styling
    operations.

    Args:
        G: NetworkX MultiDiGraph to modify
        config: PlotConfig object with all settings
        opt_feas_map: Optional mapping of solutions to feasibility values
        neigh_feas_map: Optional mapping of solutions to neighbor feasibility proportions
        visit_prop_map: Optional mapping of solutions to visit proportions (0..1)
    """
    optimum = config.optimum

    # Apply generation coloring first (for MO mode)
    if config.stn_plot_type == 'multiobjective':
        apply_generation_coloring(G, config.colorscale)

    # Apply sizes
    apply_node_sizes(G, config, optimum, visit_prop_map)

    # Apply colors
    apply_node_colors(G, config, opt_feas_map, neigh_feas_map, optimum)

    print('\033[32mNode Sizes and Colours Assigned\033[0m')
