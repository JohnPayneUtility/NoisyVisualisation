"""
Trace building functions for the visualization module.

This module contains functions for creating Plotly trace objects for
edges, nodes, labels, boxplots, and assembling the final figure.
"""

from typing import Dict, List, Tuple, Optional, Any
import networkx as nx
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from .config import PlotConfig
from .styling import continuous_feas_map, feas_colour_bounds
from ..common import hamming_distance, sol_tuple_ints, lookup_map
from ..common.geometry import quadratic_bezier, should_label_edge
from ..results.paths import PLOTS_DIR


def _precalculate_stn_edge_colors(G: nx.MultiDiGraph) -> Dict[Tuple, Dict[str, int]]:
    """
    Pre-calculate color indices for STN edge pairs to enable consistent curved edge rendering.

    Args:
        G: NetworkX graph containing edges

    Returns:
        Dictionary mapping (u, v) pairs to color index mappings
    """
    stn_edges_by_pair_color = {}
    for u_pre, v_pre, key_pre, data_pre in G.edges(data=True, keys=True):
        if data_pre.get("edge_type") in ("STN", "STN_SO"):
            pair_pre = (u_pre, v_pre)
            color_pre = data_pre.get('color', 'default_color')
            if pair_pre not in stn_edges_by_pair_color:
                stn_edges_by_pair_color[pair_pre] = {}
            if color_pre not in stn_edges_by_pair_color[pair_pre]:
                stn_edges_by_pair_color[pair_pre][color_pre] = 0

    # Create a mapping from color to index for each pair
    color_indices_for_pair = {}
    for pair, colors_dict in stn_edges_by_pair_color.items():
        sorted_colors = sorted(colors_dict.keys())
        color_indices_for_pair[pair] = {color: idx for idx, color in enumerate(sorted_colors)}

    return color_indices_for_pair


def create_edge_traces(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
    config: PlotConfig
) -> Tuple[List[go.Scatter3d], List[float], List[float], List[float], List[str], Optional[Tuple[float, float]]]:
    """
    Create Plotly traces for all edges in the graph.

    Args:
        G: NetworkX graph containing edges
        pos: Dictionary mapping node names to (x, y) positions
        config: PlotConfig object with settings

    Returns:
        Tuple of (edge_traces, edge_label_x, edge_label_y, edge_label_z, edge_labels, eval_range)
        where eval_range is (eval_min, eval_max) when colour_by_evals is enabled, else None.
    """
    traces = []
    edge_label_x = []
    edge_label_y = []
    edge_label_z = []
    edge_labels = []

    # Pre-calculate color indices for STN edges
    color_indices_for_pair = _precalculate_stn_edge_colors(G)

    option_curve_edges = config.curve_edges
    STN_edge_size_slider = config.stn.edge_size
    LON_edge_size_slider = config.lon.edge_size
    LON_edge_opacity = config.opacity.lon_edge
    STN_edge_opacity = config.opacity.stn_edge
    STN_hamming = config.stn.show_hamming
    LON_hamming = config.lon.show_hamming
    hide_LON_nodes = config.hide_lon_nodes
    hide_STN_nodes = config.hide_stn_nodes
    colour_by_evals = config.stn.colour_by_evals
    STN_node_min = config.node_size.stn_min

    # Pre-pass: compute global eval min/max across all STN/STN_SO edges
    eval_range: Optional[Tuple[float, float]] = None
    if colour_by_evals:
        stn_evals = [
            data.get('evals', 0)
            for _, _, _, data in G.edges(data=True, keys=True)
            if data.get('edge_type') in ('STN', 'STN_SO')
        ]
        if stn_evals:
            eval_min = float(min(stn_evals))
            eval_max = float(max(stn_evals))
            eval_range = (eval_min, eval_max)
        else:
            colour_by_evals = False  # nothing to colour

    print('Plotting edges...')

    cone_x, cone_y, cone_z, cone_u, cone_v, cone_w = [], [], [], [], [], []

    for u, v, key, data in G.edges(data=True, keys=True):
        # Skip edges if nodes don't have positions
        if u not in pos or v not in pos:
            print(f"Skipping edge ({u}, {v}) as node positions are missing.")
            continue

        # Skip edges involving hidden node types
        node_u_type = G.nodes[u].get('type', '')
        node_v_type = G.nodes[v].get('type', '')
        if hide_LON_nodes and ("LON" in str(node_u_type) or "LON" in str(node_v_type)):
            continue
        if hide_STN_nodes and any(t in str(node_u_type) or t in str(node_v_type) for t in ["STN", "NoisySTN"]):
            continue

        edge_type = data.get("edge_type", "")
        edge_color = data.get('color', 'grey')
        edge_opacity = 1.0
        mid_x, mid_y, mid_z = 0, 0, 0

        # Skip noisy path edges if the option is disabled
        if edge_type == 'NoisyPath_SO' and not config.stn.show_noisy_path:
            continue

        # Determine opacity based on edge type
        if edge_type == 'LON':
            edge_opacity = LON_edge_opacity
        elif edge_type in ('STN', 'STN_SO', 'STN_ALT'):
            edge_opacity = STN_edge_opacity
        elif edge_type in ('Noise', 'Noise_SO', 'NoisyPath_SO'):
            edge_opacity = STN_edge_opacity

        # Resolve display color for STN edges when colouring by evaluations
        if colour_by_evals and edge_type in ('STN', 'STN_SO') and eval_range is not None:
            edge_evals = float(data.get('evals', 0))
            eval_min, eval_max = eval_range
            norm_eval = (edge_evals - eval_min) / (eval_max - eval_min) if eval_max > eval_min else 0.5
            norm_eval = float(np.clip(norm_eval, 0.0, 1.0))
            display_color = px.colors.sample_colorscale(config.colorscale, norm_eval)[0]
        else:
            display_color = edge_color

        # Get start and end points (2D position + Z fitness)
        x0, y0 = pos[u][:2]
        x1, y1 = pos[v][:2]
        z0 = G.nodes[u].get('fitness', 0)
        z1 = G.nodes[v].get('fitness', 0)
        z0 = float(z0) if z0 is not None else 0
        z1 = float(z1) if z1 is not None else 0

        # Process curved STN edges
        if option_curve_edges and edge_type in ("STN", "STN_SO") and (u, v) in color_indices_for_pair:
            pair = (u, v)
            # Use algorithm color for curvature index (preserves multi-algo separation)
            current_edge_color = data.get('color', 'default_color')

            color_indices_map = color_indices_for_pair[pair]
            total_distinct_colors = len(color_indices_map)

            if current_edge_color in color_indices_map:
                color_idx = color_indices_map[current_edge_color]

                base_curvature = 0.2
                max_offset_factor = 1.5

                if total_distinct_colors > 1:
                    curvature = base_curvature * max_offset_factor * (
                        (color_idx - (total_distinct_colors - 1) / 2.0) / ((total_distinct_colors - 1) / 2.0)
                    )
                    if abs(curvature) < 0.01:
                        curvature = 0.05 * np.sign(color_idx - (total_distinct_colors - 1) / 2.0 + 1e-6)
                elif total_distinct_colors == 1:
                    curvature = base_curvature
                else:
                    curvature = 0

                # Prevent extremely large curvatures if start/end points are very close
                dist_xy = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)
                if dist_xy < 0.1:
                    curvature *= (dist_xy / 0.1)

                start_2d = (x0, y0)
                end_2d = (x1, y1)
                curve_xy = quadratic_bezier(start_2d, end_2d, curvature=curvature, n_points=20)

                z_values = np.linspace(z0, z1, len(curve_xy))

                edge_trace = go.Scatter3d(
                    x=list(curve_xy[:, 0]),
                    y=list(curve_xy[:, 1]),
                    z=list(z_values),
                    mode='lines',
                    line=dict(width=STN_edge_size_slider, color=display_color),
                    opacity=edge_opacity,
                    hoverinfo='none',
                    showlegend=False
                )
                traces.append(edge_trace)

                mid_index = len(curve_xy) // 2
                mid_x = curve_xy[mid_index, 0]
                mid_y = curve_xy[mid_index, 1]
                mid_z = z_values[mid_index]
            else:
                # Fallback to straight line
                edge_trace = go.Scatter3d(
                    x=[x0, x1], y=[y0, y1], z=[z0, z1], mode='lines',
                    line=dict(width=STN_edge_size_slider, color=display_color, dash='dot'),
                    opacity=edge_opacity * 0.8, hoverinfo='none', showlegend=False
                )
                traces.append(edge_trace)
                mid_x, mid_y, mid_z = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
        else:
            # Draw straight lines for LON, Noise edges, or STN if curving is off
            line_width = 1
            dash_style = 'solid'
            if edge_type == 'LON':
                norm_w = data.get('norm_weight', 0)
                line_width = 1 + norm_w * (LON_edge_size_slider - 1)
                display_color = data.get('color', 'black')
            elif edge_type in ('Noise', 'Noise_SO'):
                line_width = 3
                dash_style = 'solid'
                display_color = 'grey'
            elif edge_type == 'NoisyPath_SO':
                line_width = STN_edge_size_slider
                dash_style = 'dash'
            elif edge_type in ('STN', 'STN_SO'):
                line_width = STN_edge_size_slider
            elif edge_type == 'STN_ALT':
                # line_width = STN_edge_size_slider
                line_width = max(1, STN_edge_size_slider - 2)
                display_color = data.get('color', 'red')

            edge_trace = go.Scatter3d(
                x=[x0, x1],
                y=[y0, y1],
                z=[z0, z1],
                mode='lines',
                line=dict(width=max(0.5, line_width), color=display_color, dash=dash_style),
                opacity=edge_opacity,
                hoverinfo='none',
                showlegend=False
            )
            traces.append(edge_trace)
            mid_x, mid_y, mid_z = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2

            # Collect arrowhead data for STN_ALT edges (batched into one trace later)
            if edge_type == 'STN_ALT':
                dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
                # mag = np.sqrt(dx**2 + dy**2 + dz**2)
                # if mag > 0:
                #     dx, dy, dz = dx / mag, dy / mag, dz / mag
                cone_x.append(x1); cone_y.append(y1); cone_z.append(z1)
                cone_u.append(dx); cone_v.append(dy); cone_w.append(dz)

        # Add edge labels (Hamming distance) if requested
        if edge_type != 'STN_ALT' and should_label_edge(u, v, STN_hamming, LON_hamming):
            try:
                sol_u = G.nodes[u].get('solution')
                sol_v = G.nodes[v].get('solution')
                if sol_u and sol_v:
                    hd = hamming_distance(sol_u, sol_v)
                    edge_label_x.append(mid_x)
                    edge_label_y.append(mid_y)
                    edge_label_z.append(mid_z + 0.1)
                    edge_labels.append(f"H={hd}")
            except Exception as e:
                print(f"Error calculating Hamming distance for label ({u}, {v}): {e}")

    if cone_x:
        traces.append(go.Cone(
            x=cone_x, y=cone_y, z=cone_z,
            u=cone_u, v=cone_v, w=cone_w,
            colorscale=[[0, 'red'], [1, 'red']],
            showscale=False,
            sizemode='absolute',
            sizeref=STN_node_min,
            anchor='tip',
            opacity=STN_edge_opacity,
            hoverinfo='none',
        ))

    return traces, edge_label_x, edge_label_y, edge_label_z, edge_labels, eval_range


def create_edge_label_trace(
    edge_label_x: List[float],
    edge_label_y: List[float],
    edge_label_z: List[float],
    edge_labels: List[str]
) -> Optional[go.Scatter3d]:
    """
    Create a trace for edge labels.

    Args:
        edge_label_x: X coordinates for labels
        edge_label_y: Y coordinates for labels
        edge_label_z: Z coordinates for labels
        edge_labels: Label text

    Returns:
        Scatter3d trace for labels, or None if no labels
    """
    if not edge_labels:
        return None

    return go.Scatter3d(
        x=edge_label_x, y=edge_label_y, z=edge_label_z,
        mode='text', text=edge_labels,
        textposition="middle center",
        textfont=dict(size=10, color='black'),
        hoverinfo='none',
        showlegend=False
    )


def create_node_traces(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
    config: PlotConfig
) -> Tuple[go.Scatter3d, go.Scatter3d, go.Scatter3d]:
    """
    Create Plotly traces for nodes.

    Args:
        G: NetworkX graph containing nodes
        pos: Dictionary mapping node names to (x, y) positions
        config: PlotConfig object with settings

    Returns:
        Tuple of (LON_node_trace, STN_node_trace, noisy_node_trace)
    """
    print('Plotting nodes...')

    node_x, node_y, node_z = [], [], []
    node_sizes, node_colors, node_hover = [], [], []

    noisy_node_x, noisy_node_y, noisy_node_z = [], [], []
    noisy_node_sizes, noisy_node_colors, noisy_node_hover = [], [], []

    LON_node_x, LON_node_y, LON_node_z = [], [], []
    LON_node_sizes, LON_node_colors, LON_node_hover = [], [], []

    noisy_square = config.stn.noisy_nodes_square

    for node, attr in G.nodes(data=True):
        if node not in pos:
            continue
        if attr.get('type') == 'guide':
            continue

        x, y = pos[node][:2]
        z = attr.get('fitness', 0)
        fitness = attr.get('fitness', '')
        iterations = attr.get('iterations', '')
        evals = attr.get('evals', '')
        hover = f"Fitness: {fitness}<br>Gens: {iterations}<br>Evals: {evals}"
        node_type = str(attr.get('type', ''))
        if node_type.startswith('STN_MO'):
            # multiobjective front states: first seen at generation gen_idx, after first_evals evaluations; members
            # counted with repeated genotypes (observations) and distinct; links between trajectory and satellites
            links = G.in_edges(node, data=True) if node_type == 'STN_MO_Noise' else G.out_edges(node, data=True)
            hover = (f"Fitness: {fitness}<br>Gens: {attr.get('gen_idx', '')}<br>Evals: {attr.get('first_evals', '')}"
                     f"<br>Solutions (incl. repeats): {attr.get('n_observations', '')}"
                     f"<br>Unique solutions: {attr.get('front_size', '')}"
                     f"<br>Satellite connections: {sum(1 for *_, d in links if d.get('edge_type') == 'Noise_MO')}")

        if "Local Optimum" in node:
            LON_node_x.append(x)
            LON_node_y.append(y)
            LON_node_z.append(z)
            LON_node_sizes.append(attr.get('size', 1))
            LON_node_colors.append(attr.get('color', 'grey'))
            LON_node_hover.append(hover)
        elif noisy_square and attr.get('is_noisy', False):
            noisy_node_x.append(x)
            noisy_node_y.append(y)
            noisy_node_z.append(z)
            noisy_node_sizes.append(attr.get('size', 1))
            noisy_node_colors.append(attr.get('color', 'blue'))
            noisy_node_hover.append(hover)
        else:
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            node_sizes.append(attr.get('size', 1))
            node_colors.append(attr.get('color', 'blue'))
            node_hover.append(hover)

    LON_node_trace = go.Scatter3d(
        x=LON_node_x,
        y=LON_node_y,
        z=LON_node_z,
        mode='markers',
        marker=dict(
            size=LON_node_sizes,
            color=LON_node_colors,
            symbol='diamond' if config.lon.node_diamond else 'circle',
            opacity=config.opacity.lon_node
        ),
        text=LON_node_hover,
        hoverinfo='text',
        showlegend=False
    )

    node_trace = go.Scatter3d(
        x=node_x,
        y=node_y,
        z=node_z,
        mode='markers',
        marker=dict(
            size=node_sizes,
            color=node_colors
        ),
        opacity=config.opacity.stn_node,
        text=node_hover,
        hoverinfo='text',
        showlegend=False
    )

    noisy_node_trace = go.Scatter3d(
        x=noisy_node_x,
        y=noisy_node_y,
        z=noisy_node_z,
        mode='markers',
        marker=dict(
            size=noisy_node_sizes,
            color=noisy_node_colors,
            symbol='square',
        ),
        opacity=config.opacity.stn_node,
        text=noisy_node_hover,
        hoverinfo='text',
        showlegend=False
    )

    return LON_node_trace, node_trace, noisy_node_trace


def create_estimated_fitness_traces(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
    config: PlotConfig
) -> List[go.Scatter3d]:
    """
    Create cross marker traces for estimated fitness values.

    For each STN node that has an estimated fitness, places a cross marker
    at the same x,y position but at the estimated fitness z-value.

    Args:
        G: NetworkX graph containing nodes with estimated fitness attributes
        pos: Dictionary mapping node names to (x, y) positions
        config: PlotConfig object with settings

    Returns:
        List of Scatter3d traces for cross markers
    """
    traces = []

    for attr_key, count_key, color, label in [
        ('estimated_fitness_adopted', 'count_estimated_adopted', 'purple', 'Est. fitness (adopted)'),
        ('estimated_fitness_discarded', 'count_estimated_discarded', 'orange', 'Est. fitness (discarded)'),
    ]:
        # Check if this variant is enabled
        if attr_key == 'estimated_fitness_adopted' and not config.show_estimated_adopted:
            continue
        if attr_key == 'estimated_fitness_discarded' and not config.show_estimated_discarded:
            continue

        cross_x, cross_y, cross_z = [], [], []
        hover_texts = []

        for node, attr in G.nodes(data=True):
            if node not in pos:
                continue
            if attr.get('type') not in ('STN', 'STN_SO'):
                continue

            est_fit = attr.get(attr_key)
            if est_fit is None:
                continue

            x, y = pos[node][:2]
            cross_x.append(x)
            cross_y.append(y)
            cross_z.append(float(est_fit))
            true_fit = attr.get('fitness', 0)
            n_evals = attr.get(count_key, '?')
            hover_texts.append(f"True: {true_fit}<br>Est: {est_fit}<br>n: {n_evals}")

        if cross_x:
            trace = go.Scatter3d(
                x=cross_x,
                y=cross_y,
                z=cross_z,
                mode='markers',
                marker=dict(
                    size=5,
                    color=color,
                    symbol='cross',
                    opacity=1,
                ),
                text=hover_texts,
                hoverinfo='text',
                name=label,
                showlegend=True,
            )
            traces.append(trace)

    return traces


def create_boxplot_traces(
    pos: Dict[str, Tuple[float, float]],
    node_noise: Dict[str, List[float]],
    fitness_dict: Dict[str, float],
    config: PlotConfig,
    iqr_only: bool = False
) -> List[go.Scatter3d]:
    """
    Create mini boxplot traces for noisy fitness visualization.

    Args:
        pos: Dictionary mapping node names to (x, y) positions
        node_noise: Dictionary mapping node names to lists of noisy fitness values
        fitness_dict: Dictionary mapping node names to base fitness values
        config: PlotConfig object with settings
        iqr_only: If True, omit the min/max whiskers and caps, leaving only the
            Q1-Q3 box and median markers

    Returns:
        List of Scatter3d traces for boxplot elements
    """
    traces = []
    dx = 0.05  # horizontal offset for the mini boxplot
    opacity_noise_bar = config.opacity.noise_bar

    print('Plotting noise bar plots...')

    for node in pos:
        if node in fitness_dict and node in node_noise:
            x, y = pos[node][:2]
            base_z = fitness_dict[node]
            val = node_noise[node]

            # Accept either a pre-computed 5-tuple or a raw list of values
            if isinstance(val, tuple) and len(val) == 5:
                min_val, q1, med, q3, max_val = val
            elif hasattr(val, '__len__') and len(val) >= 2:
                arr = np.array(val, dtype=float)
                min_val = float(np.min(arr))
                q1 = float(np.percentile(arr, 25))
                med = float(np.median(arr))
                q3 = float(np.percentile(arr, 75))
                max_val = float(np.max(arr))
            else:
                continue

            # Map to z values
            if max_val == min_val:
                z_min = z_q1 = z_med = z_q3 = z_max = base_z
            else:
                z_min = min_val
                z_q1 = q1
                z_med = med
                z_q3 = q3
                z_max = max_val

            x_box = x

            # Create traces for each component of the boxplot
            traces_this_node = []
            if not iqr_only:
                trace_whisker_top = go.Scatter3d(
                    x=[x_box, x_box],
                    y=[y, y],
                    z=[z_q3, z_max],
                    mode='lines',
                    line=dict(color='grey', width=2),
                    opacity=opacity_noise_bar,
                    showlegend=False
                )
                trace_whisker_bottom = go.Scatter3d(
                    x=[x_box, x_box],
                    y=[y, y],
                    z=[z_q1, z_min],
                    mode='lines',
                    line=dict(color='grey', width=2),
                    opacity=opacity_noise_bar,
                    showlegend=False
                )
                trace_cap_top = go.Scatter3d(
                    x=[x_box - dx / 2, x_box + dx / 2],
                    y=[y, y],
                    z=[z_max, z_max],
                    mode='lines',
                    line=dict(color='grey', width=2),
                    opacity=opacity_noise_bar,
                    showlegend=False
                )
                trace_cap_bottom = go.Scatter3d(
                    x=[x_box - dx / 2, x_box + dx / 2],
                    y=[y, y],
                    z=[z_min, z_min],
                    mode='lines',
                    line=dict(color='grey', width=2),
                    opacity=opacity_noise_bar,
                    showlegend=False
                )
                traces_this_node.extend([
                    trace_whisker_top, trace_whisker_bottom,
                    trace_cap_top, trace_cap_bottom,
                ])
            trace_box = go.Scatter3d(
                x=[x_box, x_box],
                y=[y, y],
                z=[z_q1, z_q3],
                mode='lines',
                line=dict(color='black', width=2 if iqr_only else 4),
                opacity=opacity_noise_bar,
                showlegend=False
            )
            trace_medianx = go.Scatter3d(
                x=[x_box - dx, x_box + dx],
                y=[y, y],
                z=[z_med, z_med],
                mode='lines',
                line=dict(color='red', width=3),
                opacity=opacity_noise_bar,
                showlegend=False
            )
            trace_mediany = go.Scatter3d(
                x=[x, x],
                y=[y - dx, y + dx],
                z=[z_med, z_med],
                mode='lines',
                line=dict(color='red', width=3),
                opacity=opacity_noise_bar,
                showlegend=False
            )

            traces_this_node.extend([trace_box, trace_medianx, trace_mediany])
            traces.extend(traces_this_node)

    return traces


def create_axis_settings(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
    config: PlotConfig,
    node_noise: Optional[Dict[str, List[float]]] = None,
    axes_text_scale: float = 1.0,
) -> Tuple[Dict, Dict, Dict]:
    """
    Create axis settings dictionaries for the 3D plot.

    Args:
        G: NetworkX graph
        pos: Node positions
        config: PlotConfig object
        node_noise: Optional noisy fitness data

    Returns:
        Tuple of (xaxis_settings, yaxis_settings, zaxis_settings)
    """
    # Calculate substitute values for when custom axis range is missing
    axis_config = config.axis
    if len(G.nodes) > 0:
        x_values = [pos[node][0] for node in G.nodes() if node in pos]
        y_values = [pos[node][1] for node in G.nodes() if node in pos]
        fit_values = [data['fitness'] for _, data in G.nodes(data=True) if 'fitness' in data]

        if x_values:
            x_min_sub, x_max_sub = min(x_values) - 1, max(x_values) + 1
        else:
            x_min_sub, x_max_sub = -1, 1

        if y_values:
            y_min_sub, y_max_sub = min(y_values) - 1, max(y_values) + 1
        else:
            y_min_sub, y_max_sub = -1, 1

        if fit_values:
            z_min_sub, z_max_sub = min(fit_values) - 1, max(fit_values) + 1
        else:
            z_min_sub, z_max_sub = -1, 1

        if node_noise:
            z_max_sub = max(max(noisy_list) for noisy_list in node_noise.values()) + 1
            z_min_sub = min(min(noisy_list) for noisy_list in node_noise.values()) - 1

        # When z is clamped but x/y are not explicitly set, derive x/y ranges from
        # only the nodes whose fitness falls within the visible z window so that
        # Plotly's auto-scaling reflects the actual visible content.
        z_lo = axis_config.z_min
        z_hi = axis_config.z_max
        if (z_lo is not None or z_hi is not None) and axis_config.x_min is None and axis_config.x_max is None:
            vis_x = [
                pos[node][0]
                for node, data in G.nodes(data=True)
                if node in pos and 'fitness' in data
                and (z_lo is None or data['fitness'] >= z_lo)
                and (z_hi is None or data['fitness'] <= z_hi)
            ]
            if vis_x:
                x_min_sub, x_max_sub = min(vis_x) - 1, max(vis_x) + 1

        if (z_lo is not None or z_hi is not None) and axis_config.y_min is None and axis_config.y_max is None:
            vis_y = [
                pos[node][1]
                for node, data in G.nodes(data=True)
                if node in pos and 'fitness' in data
                and (z_lo is None or data['fitness'] >= z_lo)
                and (z_hi is None or data['fitness'] <= z_hi)
            ]
            if vis_y:
                y_min_sub, y_max_sub = min(vis_y) - 1, max(vis_y) + 1
    else:
        x_min_sub = x_max_sub = y_min_sub = y_max_sub = z_min_sub = z_max_sub = 1

    layout_type = config.layout_type
    show_xy_labels = layout_type in ('raw', 'hamming_delta_ref')
    if layout_type == 'hamming_delta_ref':
        x_title = 'H.D. from ref (N 0\'s)'
        y_title = 'H.D. from prev.'
    else:
        x_title = 'dim. 1'
        y_title = 'dim. 2'
    title_size = round(24 * axes_text_scale)
    tick_size = round(16 * axes_text_scale)
    xaxis_settings = dict(
        title=x_title if show_xy_labels else '',
        titlefont=dict(size=title_size, color='black'),
        tickfont=dict(size=tick_size, color='black'),
        showticklabels=show_xy_labels
    )
    yaxis_settings = dict(
        title=y_title if show_xy_labels else '',
        titlefont=dict(size=title_size, color='black'),
        tickfont=dict(size=tick_size, color='black'),
        showticklabels=show_xy_labels
    )

    z_axis_title = 'hypervolume' if config.stn_plot_type == 'multiobjective' else 'fitness'
    zaxis_settings = dict(
        title=z_axis_title,
        titlefont=dict(size=title_size, color='black'),
        tickfont=dict(size=tick_size, color='black'),
        type='log' if config.axis.log_z else '-',
    )

    # Apply custom axis options
    z_clamped = axis_config.z_min is not None or axis_config.z_max is not None

    if axis_config.x_min is not None or axis_config.x_max is not None:
        custom_x_min = axis_config.x_min if axis_config.x_min is not None else x_min_sub
        custom_x_max = axis_config.x_max if axis_config.x_max is not None else x_max_sub
        xaxis_settings["range"] = [custom_x_min, custom_x_max]
    elif z_clamped:
        # Explicitly set so Plotly clips to the z-filtered node range instead of all trace data
        xaxis_settings["range"] = [x_min_sub, x_max_sub]

    if axis_config.y_min is not None or axis_config.y_max is not None:
        custom_y_min = axis_config.y_min if axis_config.y_min is not None else y_min_sub
        custom_y_max = axis_config.y_max if axis_config.y_max is not None else y_max_sub
        yaxis_settings["range"] = [custom_y_min, custom_y_max]
    elif z_clamped:
        yaxis_settings["range"] = [y_min_sub, y_max_sub]

    if z_clamped:
        custom_z_min = axis_config.z_min if axis_config.z_min is not None else z_min_sub
        custom_z_max = axis_config.z_max if axis_config.z_max is not None else z_max_sub
        zaxis_settings["range"] = [custom_z_min, custom_z_max]

    return xaxis_settings, yaxis_settings, zaxis_settings


def create_figure(
    traces: List[go.Scatter3d],
    config: PlotConfig,
    xaxis_settings: Dict,
    yaxis_settings: Dict,
    zaxis_settings: Dict,
    output_path: str = str(PLOTS_DIR / '3dplot.html'),
    scene_annotations: List[Dict] = None,
) -> go.Figure:
    """
    Assemble all traces into a final Plotly figure.

    Args:
        traces: List of all trace objects
        config: PlotConfig object
        xaxis_settings: X-axis configuration
        yaxis_settings: Y-axis configuration
        zaxis_settings: Z-axis configuration
        output_path: Path to write HTML file

    Returns:
        Assembled Plotly Figure
    """
    print('Assembling figure...')

    camera_eye = config.camera.get_camera_eye()

    fig = go.Figure(data=traces)
    scene_dict = dict(
        camera=dict(eye=camera_eye),
        xaxis=xaxis_settings,
        yaxis=yaxis_settings,
        zaxis=zaxis_settings
    )
    if scene_annotations:
        scene_dict['annotations'] = scene_annotations
    fig.update_layout(
        showlegend=False,
        width=1200,
        height=1200,
        scene=scene_dict,
        margin=dict(l=0, r=0, t=0, b=0),
        template="plotly_white"
    )

    print('Displaying plot')
    fig.write_html(output_path)

    return fig


def create_evals_colorbar_trace(eval_min: float, eval_max: float, colorscale: str = 'Viridis') -> go.Scatter3d:
    """
    Create an invisible dummy trace whose sole purpose is to render a Viridis
    colorbar representing the evaluations scale used when colour_by_evals is on.

    Args:
        eval_min: Minimum evaluation count across all STN edges
        eval_max: Maximum evaluation count across all STN edges

    Returns:
        A go.Scatter3d trace with showscale=True and zero visible geometry.
    """
    return go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(
            color=[eval_min, eval_max],
            colorscale=colorscale,
            cmin=eval_min,
            cmax=eval_max,
            colorbar=dict(
                title='Evaluations',
                thickness=20,
                len=0.6,
                x=1.02,
            ),
            showscale=True,
            size=0.001,
            opacity=0,
        ),
        showlegend=False,
        hoverinfo='none',
    )


def create_lon_colorbar_trace(cmin: float, cmax: float, title: str, x_pos: float = 1.02, colorscale: str = 'Viridis') -> go.Scatter3d:
    """
    Create an invisible dummy trace whose sole purpose is to render a Viridis
    colorbar for LON node colouring (fitness or neighbourhood feasibility).

    Args:
        cmin: Minimum value of the colour scale
        cmax: Maximum value of the colour scale
        title: Label shown on the colorbar
        x_pos: Horizontal position of the colorbar (default 1.02; shift right if
               the evals colorbar is also present)

    Returns:
        A go.Scatter3d trace with showscale=True and zero visible geometry.
    """
    return go.Scatter3d(
        x=[None], y=[None], z=[None],
        mode='markers',
        marker=dict(
            color=[cmin, cmax],
            colorscale=colorscale,
            cmin=cmin,
            cmax=cmax,
            colorbar=dict(
                title=title,
                thickness=20,
                len=0.6,
                x=x_pos,
            ),
            showscale=True,
            size=0.001,
            opacity=0,
        ),
        showlegend=False,
        hoverinfo='none',
    )


def create_lon_mesh_trace(
    x: List[float],
    y: List[float],
    z: List[float],
    colour_values: Optional[List[float]] = None,
    opacity: float = 0.3,
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
) -> Optional[go.Mesh3d]:
    """
    Create a Mesh3d surface over LON nodes using Delaunay triangulation in the x/y plane.

    Returns None if fewer than 3 nodes are available (triangulation requires at least 3 points).
    If colour_values is provided, vertices are coloured by that array; otherwise a flat colour is used.
    cmin/cmax fix the colour range (None: Plotly's own range over colour_values, as before).
    """
    if len(x) < 3:
        return None
    if colour_values is not None:
        return go.Mesh3d(
            x=x, y=y, z=z,
            delaunayaxis='z',
            intensity=colour_values,
            intensitymode='vertex',
            cmin=cmin,
            cmax=cmax,
            colorscale='Viridis',
            showscale=False,
            opacity=opacity,
            showlegend=False,
            hoverinfo='none',
        )
    return go.Mesh3d(
        x=x, y=y, z=z,
        delaunayaxis='z',
        opacity=opacity,
        color='lightblue',
        showlegend=False,
        hoverinfo='none',
    )


def create_lon_surface_trace(
    x: List[float],
    y: List[float],
    z: List[float],
    colour_values: Optional[List[float]] = None,
    opacity: float = 0.4,
    grid_resolution: int = 50,
    colorscale: str = 'Viridis',
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
) -> Optional[go.Surface]:
    """
    Create a Surface trace over LON nodes by interpolating onto a regular grid.

    Uses scipy griddata with linear interpolation; points outside the convex hull
    of the LON nodes are left as NaN and are not rendered.

    If colour_values is provided it is interpolated onto the same grid and passed as
    surfacecolor, decoupling colour from the z (fitness) geometry. Otherwise colour
    defaults to z-value (Plotly default behaviour).

    cmin/cmax pin the colour scale's data range explicitly (e.g. to match the range
    used for LON node colouring) instead of Plotly auto-scaling to the interpolated
    grid's own min/max, which can differ from the underlying node value range.

    Returns None if fewer than 3 nodes are available.
    """
    import numpy as np
    from scipy.interpolate import griddata

    if len(x) < 3:
        return None

    points = np.column_stack([x, y])
    xi = np.linspace(min(x), max(x), grid_resolution)
    yi = np.linspace(min(y), max(y), grid_resolution)
    xi_grid, yi_grid = np.meshgrid(xi, yi)

    zi_grid = griddata(points=points, values=z, xi=(xi_grid, yi_grid), method='linear')

    surface_kwargs = dict(
        x=xi_grid,
        y=yi_grid,
        z=zi_grid,
        opacity=opacity,
        showscale=False,
        showlegend=False,
        hoverinfo='none',
    )

    if colour_values is not None:
        ci_grid = griddata(points=points, values=colour_values, xi=(xi_grid, yi_grid), method='linear')
        surface_kwargs['surfacecolor'] = ci_grid
        surface_kwargs['colorscale'] = colorscale
        if cmin is not None and cmax is not None:
            surface_kwargs['cmin'] = cmin
            surface_kwargs['cmax'] = cmax

    return go.Surface(**surface_kwargs)


_GUIDE_COLORS = {1: 'grey', 2: 'coral', 3: 'steelblue'}
_GUIDE_NAMES = {1: 'Guide: endpoints', 2: 'Guide: single bit', 3: 'Guide: Hamming weight'}


def create_guide_traces(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
) -> List[go.Scatter3d]:
    """
    Create Plotly traces for the three binary guide series.

    Reads guide nodes (type='guide', guide_series in {1,2,3}) from G and emits
    one Scatter3d marker trace per series, all at z=0 with no edges.
    """
    series_data: Dict[int, Tuple[List, List, List, List]] = {
        s: ([], [], [], []) for s in (1, 2, 3)
    }

    for node, attr in G.nodes(data=True):
        if attr.get('type') != 'guide' or node not in pos:
            continue
        s = attr.get('guide_series')
        if s not in series_data:
            continue
        x_list, y_list, z_list, hover_list = series_data[s]
        x, y = pos[node][:2]
        x_list.append(x)
        y_list.append(y)
        z_list.append(0.0)
        hover_list.append(f"{_GUIDE_NAMES.get(s, 'Guide')}<br>Solution: {attr.get('solution')}")

    traces = []
    for s, (x_list, y_list, z_list, hover_list) in series_data.items():
        if not x_list:
            continue
        traces.append(go.Scatter3d(
            x=x_list,
            y=y_list,
            z=z_list,
            mode='markers',
            marker=dict(size=5, color=_GUIDE_COLORS[s], symbol='circle'),
            text=hover_list,
            hoverinfo='text',
            name=_GUIDE_NAMES[s],
            showlegend=True,
        ))

    return traces


def build_all_traces(
    G: nx.MultiDiGraph,
    pos: Dict[str, Tuple[float, float]],
    config: PlotConfig,
    node_noise: Optional[Dict[str, List[float]]] = None,
    fitness_dict: Optional[Dict[str, float]] = None,
    neigh_feas_map: Optional[Dict] = None,
    node_feas_map: Optional[Dict] = None,
) -> List[go.Scatter3d]:
    """
    Build all traces for the visualization.

    This is the main entry point that combines edge, node, and boxplot traces.

    Args:
        G: NetworkX graph
        pos: Node positions
        config: PlotConfig object
        node_noise: Optional noisy fitness data
        fitness_dict: Optional base fitness data
        neigh_feas_map: Optional neighbourhood feasibility (selected source)
        node_feas_map: Optional node feasibility (selected source); continuous only with the noisy source

    Returns:
        List of all Scatter3d traces
    """
    traces = []

    # Create edge traces
    edge_traces, edge_label_x, edge_label_y, edge_label_z, edge_labels, eval_range = create_edge_traces(G, pos, config)
    traces.extend(edge_traces)

    # Add evaluation colorbar when colour_by_evals is enabled
    if eval_range is not None:
        traces.append(create_evals_colorbar_trace(*eval_range, colorscale=config.colorscale))

    # Add edge labels
    edge_label_trace = create_edge_label_trace(edge_label_x, edge_label_y, edge_label_z, edge_labels)
    if edge_label_trace:
        traces.append(edge_label_trace)

    # Create node traces
    LON_node_trace, node_trace, noisy_node_trace = create_node_traces(G, pos, config)
    traces.append(LON_node_trace)
    traces.append(node_trace)
    traces.append(noisy_node_trace)

    # Bounds of a neighbourhood-feasibility surface, for its own colourbar (set below when one is drawn)
    surface_bar = None

    # Add LON mesh / surface if enabled — collect node coords once and share
    if config.lon.display_mesh or config.lon.display_surface:
        lon_nodes = [n for n in G.nodes() if "Local Optimum" in n and n in pos]
        lon_x = [pos[n][0] for n in lon_nodes]
        lon_y = [pos[n][1] for n in lon_nodes]
        lon_z = [G.nodes[n].get('fitness', 0) for n in lon_nodes]

        # Resolve per-node colour values for the selected surface colour mode (mesh keeps
        # its own unchanged behaviour — flat colour unless neigh_feas is selected). Missing
        # neigh_feas lookups default to 0.0 for the colour value itself, but are excluded from
        # valid_neigh_vals so the surface's cmin/cmax range matches apply_node_colors, which
        # also excludes unmapped nodes from its min/max calculation.
        colour_values = None
        valid_neigh_vals = []
        if config.lon.surface_colour == 'neigh_feas' and neigh_feas_map:
            resolved = []
            for n in lon_nodes:
                sol = sol_tuple_ints(G.nodes[n].get('solution', []))
                val = lookup_map(neigh_feas_map, sol)
                if val is not None:
                    valid_neigh_vals.append(float(val))
                resolved.append(float(val) if val is not None else 0.0)
            colour_values = resolved

        if config.lon.display_mesh:
            # Normalised scale: the mesh keeps Plotly's own range (None); fixed scale: 0..1
            mesh_bounds = (0.0, 1.0) if (colour_values is not None and config.lon.feas_scale == 'fixed') else (None, None)
            mesh_trace = create_lon_mesh_trace(lon_x, lon_y, lon_z, colour_values,
                                               cmin=mesh_bounds[0], cmax=mesh_bounds[1])
            if mesh_trace is not None:
                traces.append(mesh_trace)
        if config.lon.display_surface:
            # cmin/cmax mirror the range used for LON node colouring (node_styling.py's
            # apply_node_colors) so the surface's colourscale lines up with the node colours,
            # instead of Plotly auto-scaling to the interpolated grid's own min/max.
            surf_colour_values = colour_values
            surf_cmin = surf_cmax = None
            if config.lon.surface_colour == 'neigh_feas' and colour_values is not None:
                surf_cmin, surf_cmax = feas_colour_bounds(valid_neigh_vals, config.lon.feas_scale)
            elif config.lon.surface_colour == 'fitness' and lon_z:
                surf_colour_values = lon_z
                surf_cmin, surf_cmax = min(lon_z), max(lon_z)

            surface_trace = create_lon_surface_trace(
                lon_x, lon_y, lon_z, surf_colour_values,
                colorscale=config.colorscale, cmin=surf_cmin, cmax=surf_cmax,
            )
            if surface_trace is not None:
                traces.append(surface_trace)
                if config.lon.surface_colour == 'neigh_feas' and colour_values is not None:
                    surface_bar = (surf_cmin, surf_cmax)

    # Add LON colorbar when a continuous colour scale is in use (fitness, neighbourhood feasibility, or noisy
    # node feasibility); feasibility bounds come from the same helper as the node colours
    lon_mode = config.lon.node_colour_mode
    cont_map = continuous_feas_map(config, node_feas_map, neigh_feas_map)
    if lon_mode == 'fitness' or cont_map is not None:
        local_optimum_nodes = [n for n in G.nodes() if "Local Optimum" in n]
        if local_optimum_nodes:
            if lon_mode == 'fitness':
                all_fit = [G.nodes[n]['fitness'] for n in local_optimum_nodes]
                cmin, cmax, title = min(all_fit), max(all_fit), 'Fitness'
            else:
                cont_vals = [lookup_map(cont_map, sol_tuple_ints(G.nodes[n].get('solution', [])))
                             for n in local_optimum_nodes]
                cmin, cmax = feas_colour_bounds(cont_vals, config.lon.feas_scale)
                title = 'Neighbourhood<br>Feasibility' if lon_mode == 'neigh' else 'Node<br>Feasibility'
            # Shift right if an evals colorbar is also present to avoid overlap
            x_pos = 1.17 if eval_range is not None else 1.02
            traces.append(create_lon_colorbar_trace(cmin, cmax, title, x_pos, colorscale=config.colorscale))

    # Neighbourhood-feasibility surface colourbar, unless the node colourbar already describes it ('neigh' nodes
    # use the same map and bounds); placed after the colourbars already present
    if surface_bar is not None and lon_mode != 'neigh':
        n_bars = (eval_range is not None) + (lon_mode == 'fitness' or cont_map is not None)
        traces.append(create_lon_colorbar_trace(*surface_bar, 'Surface:<br>Neighbourhood<br>Feasibility',
                                                1.02 + 0.15 * n_bars, colorscale=config.colorscale))

    # Add boxplot traces if needed
    if config.plot_type in ('NLon_box', 'NLon_IQR') and node_noise and fitness_dict:
        boxplot_traces = create_boxplot_traces(
            pos, node_noise, fitness_dict, config,
            iqr_only=(config.plot_type == 'NLon_IQR')
        )
        traces.extend(boxplot_traces)

    # Add STN fitness boxplots if enabled
    if config.show_stn_boxplots:
        stn_node_noise = {}
        stn_fitness_dict = {}
        for node, attr in G.nodes(data=True):
            if attr.get('type') not in ('STN', 'STN_SO') or node not in pos:
                continue
            boxplot_stats = attr.get('fitness_boxplot_stats')
            if boxplot_stats is not None:
                stn_node_noise[node] = boxplot_stats
                stn_fitness_dict[node] = attr.get('fitness', 0)
        if stn_node_noise:
            stn_boxplot_traces = create_boxplot_traces(pos, stn_node_noise, stn_fitness_dict, config)
            traces.extend(stn_boxplot_traces)

    # Add estimated fitness cross markers if enabled
    if config.show_estimated_adopted or config.show_estimated_discarded:
        estimated_traces = create_estimated_fitness_traces(G, pos, config)
        traces.extend(estimated_traces)

    return traces
