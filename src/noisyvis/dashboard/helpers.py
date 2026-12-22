"""
Dashboard helper functions.

This module contains utility functions for the dashboard that are NOT plotting functions.
Plotting functions have been moved to src/plotting/performance/.

For backward compatibility, the plot functions are re-exported from the new location.
"""

import numpy as np
import math

# Re-export plot functions from their new location for backward compatibility
from ..viz.plots.performance import (
    plot2d_line,
    plot2d_box,
    plot2d_line_mo,
    plot2d_box_mo,
)

# Re-export hamming_distance from common for backward compatibility
from ..common import hamming_distance


# ==============================================================================
# Color Utilities
# ==============================================================================

def convert_to_rgba(color, opacity=1.0):
    """Convert a color to RGBA string format."""
    from matplotlib.colors import to_rgba
    rgba = to_rgba(color, alpha=opacity)
    return f"rgba({int(rgba[0]*255)}, {int(rgba[1]*255)}, {int(rgba[2]*255)}, {rgba[3]})"


def fitness_to_color(fitness, min_fitness, max_fitness, alpha):
    """
    Convert a fitness value to a color on a blue-to-green gradient.

    Args:
        fitness: The fitness value to convert
        min_fitness: Minimum fitness in the range
        max_fitness: Maximum fitness in the range
        alpha: Opacity value (0-1)

    Returns:
        str: RGBA color string
    """
    # Normalize fitness value to a 0-1 scale
    if max_fitness == min_fitness:
        ratio = 0.5
    else:
        ratio = (fitness - min_fitness) / (max_fitness - min_fitness)
    # Define colors for the extremes
    low_rgb = np.array([0, 0, 255])   # Blue
    high_rgb = np.array([0, 255, 0])  # Green
    rgb = low_rgb + ratio * (high_rgb - low_rgb)
    rgb = rgb.astype(int)
    return f'rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, {alpha})'


# ==============================================================================
# Run Selection Utilities
# ==============================================================================

def select_top_runs_by_fitness(all_run_trajectories, n_runs_display, optimisation_goal):
    """
    Select the top N runs based on final fitness.

    Args:
        all_run_trajectories: List of trajectory runs
        n_runs_display: Number of runs to select
        optimisation_goal: 'max' or 'min'

    Returns:
        list: Top N runs sorted by fitness
    """
    if optimisation_goal == 'max':
        sorted_runs = sorted(all_run_trajectories,
                            key=lambda run: run[1][-1],
                            reverse=True)
    else:
        sorted_runs = sorted(all_run_trajectories,
                            key=lambda run: run[1][-1],
                            reverse=False)
    top_runs = sorted_runs[:n_runs_display]
    return top_runs


def get_mean_run(all_run_trajectories):
    """Get the run closest to the mean final fitness."""
    final_fitnesses = [run[1][-1] for run in all_run_trajectories]
    mean_final_fitness = np.mean(final_fitnesses)
    closest_run_idx = np.argmin([abs(fitness - mean_final_fitness) for fitness in final_fitnesses])
    return all_run_trajectories[closest_run_idx]


def get_median_run(all_run_trajectories):
    """Get the run closest to the median final fitness."""
    final_fitnesses = [run[1][-1] for run in all_run_trajectories]
    median_final_fitness = np.median(final_fitnesses)
    closest_run_idx = np.argmin([abs(fitness - median_final_fitness) for fitness in final_fitnesses])
    return all_run_trajectories[closest_run_idx]


def determine_optimisation_goal(all_trajectories_list):
    """Determine if optimization is minimization or maximization."""
    first_run = all_trajectories_list[0][0]
    starting_fitness = first_run[1][0]
    ending_fitness = first_run[1][-1]
    return "min" if ending_fitness < starting_fitness else "max"


# ==============================================================================
# Local Optima Network (LON) Utilities
# ==============================================================================

def filter_negative_LO(local_optima):
    """
    Filter out local optima with negative fitness values.

    Args:
        local_optima: Dictionary with local_optima, fitness_values, and edges

    Returns:
        dict: Filtered local optima data
    """
    filtered_nodes = []
    filtered_fitness_values = []

    for opt, fitness in zip(local_optima["local_optima"], local_optima["fitness_values"]):
        if fitness >= 0:
            filtered_nodes.append(opt)
            filtered_fitness_values.append(fitness)

    allowed_nodes = {tuple(opt) for opt in filtered_nodes}

    filtered_edges = {}
    for (source, target), weight in local_optima["edges"].items():
        if tuple(source) in allowed_nodes and tuple(target) in allowed_nodes:
            filtered_edges[(source, target)] = weight

    return {
        "local_optima": filtered_nodes,
        "fitness_values": filtered_fitness_values,
        "edges": filtered_edges
    }


# ==============================================================================
# Data Format Conversion
# ==============================================================================

def convert_to_split_edges_format(data):
    """
    Convert a compressed LON dictionary with `edges` to a format with separate
    `edge_transitions` and `edge_weights`.

    Args:
        data: Original compressed LON data with edges dict

    Returns:
        dict: Modified data with edge_transitions and edge_weights lists
    """
    converted_data = {
        "local_optima": data["local_optima"],
        "fitness_values": data["fitness_values"],
        "edge_transitions": [],
        "edge_weights": [],
    }

    for (source, target), weight in data["edges"].items():
        converted_data["edge_transitions"].append((source, target))
        converted_data["edge_weights"].append(weight)

    return converted_data


def convert_to_single_edges_format(data):
    """
    Convert a compressed LON dictionary with separate `edge_transitions` and
    `edge_weights` to a format with `edges`.

    Args:
        data: Modified compressed LON data with edge_transitions and edge_weights

    Returns:
        dict: Original format with edges dict
    """
    converted_data = {
        "local_optima": data["local_optima"],
        "fitness_values": data["fitness_values"],
        "edges": {},
    }

    for transition, weight in zip(data["edge_transitions"], data["edge_weights"]):
        if isinstance(transition, (list, tuple)) and len(transition) == 2:
            source, target = map(tuple, transition)
            converted_data["edges"][(source, target)] = weight
        else:
            raise ValueError(f"Invalid transition format: {transition}")

    return converted_data


def filter_local_optima(converted_data, fitness_percent):
    """
    Filter local optima to keep only those in the top fitness percentage.

    Args:
        converted_data: Dictionary with local_optima, fitness_values, and edges
        fitness_percent: Percentage (0 < x <= 100) of top fitness values to keep

    Returns:
        dict: Filtered data
    """
    if not (0 < fitness_percent <= 100):
        raise ValueError("fitness_percent must be between 0 and 100.")

    local_optima = converted_data["local_optima"]
    fitness_values = converted_data["fitness_values"]
    edges = converted_data.get("edges", {})

    n = len(local_optima)
    num_to_keep = max(1, math.ceil((fitness_percent / 100) * n))

    pairs = [(i, opt, fit) for i, (opt, fit) in enumerate(zip(local_optima, fitness_values))]
    pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
    top_pairs = pairs_sorted[:num_to_keep]

    kept_indices = {i for i, _, _ in top_pairs}

    new_local_optima = [local_optima[i] for i in range(n) if i in kept_indices]
    new_fitness_values = [fitness_values[i] for i in range(n) if i in kept_indices]

    kept_set = set(tuple(opt) if isinstance(opt, list) else opt for opt in new_local_optima)

    new_edges = {}
    for (source, target), weight in edges.items():
        src = tuple(source) if isinstance(source, list) else source
        tgt = tuple(target) if isinstance(target, list) else target
        if src in kept_set and tgt in kept_set:
            new_edges[(source, target)] = weight

    return {
        "local_optima": new_local_optima,
        "fitness_values": new_fitness_values,
        "edges": new_edges,
    }


def _filter_penalty(plot_df, penalty_value):
    if penalty_value is not None and 'penalty' in plot_df.columns:
        plot_df = plot_df[plot_df['penalty'] == penalty_value]
    return plot_df


# ---------- Fit function -> x-axis label mapping ----------
FIT_FUNC_XAXIS_LABELS = {
    'OneMax_fitness': 'sigma (s.d. of gaussian Noise N(0, sigma))',
    'OneMax_prior_bitflip_fitness': 'p (probability of single bit flip (p/n))',
    'OneMax_prior_mult_bitflip_fitness': 'k (number of bit flips)',
    'OneMax_prior_pq_bitwise_fitness': 'q (bitwise flip probability q/n), probability of applying noise 1/n',
    'OneMax_prior_1q_bitwise_fitness': 'q (bitwise flip probability q/n)',
    'eval_noisy_kp_v1': 'd, where d x mean(W) is s.d. of noise',
    'eval_noisy_kp_v1_penalty': 'd, where d x mean(W) is s.d. of noise',
    'eval_noisy_kp_v2': 'd, where d x mean(W) is s.d. of noise',
    'eval_noisy_kp_v2_penalty': 'd, where d x mean(W) is s.d. of noise',
    'eval_noisy_kp_v3': 'd, where d x mean(W) is s.d. of noise',
    'eval_noisy_kp_prior_bitflip': 'p (probability of single bit flip (p/n))',
    'eval_noisy_kp_prior_mult_bitflip': 'k (number of bit flips)',
    'eval_noisy_kp_pq_prior_bitwise': 'q (bitwise flip probability q/n), probability of applying noise 1/n',
    'eval_noisy_kp_1q_prior_bitwise': 'q (bitwise flip probability q/n)',
    'rastrigin_eval': 'sigma (s.d. of gaussian Noise N(0, sigma))',
    'birastrigin_eval': 'sigma (s.d. of gaussian Noise N(0, sigma))',
}

# ---------- Fit function -> short noise parameter name (for series labels) ----------
FIT_FUNC_NOISE_PARAM_LABEL = {
    'OneMax_fitness': 'sigma',
    'OneMax_prior_bitflip_fitness': 'p',
    'OneMax_prior_mult_bitflip_fitness': 'k',
    'OneMax_prior_pq_bitwise_fitness': 'q',
    'OneMax_prior_1q_bitwise_fitness': 'q',
    'eval_noisy_kp_v1': 'd',
    'eval_noisy_kp_v1_penalty': 'd',
    'eval_noisy_kp_v2': 'd',
    'eval_noisy_kp_v2_penalty': 'd',
    'eval_noisy_kp_v3': 'd',
    'eval_noisy_kp_prior_bitflip': 'p',
    'eval_noisy_kp_prior_mult_bitflip': 'k',
    'eval_noisy_kp_pq_prior_bitwise': 'q',
    'eval_noisy_kp_1q_prior_bitwise': 'q',
    'rastrigin_eval': 'sigma',
    'birastrigin_eval': 'sigma',
}

def _get_so_xaxis_label(fit_func):
    """Return the x-axis label for the given fit_func, or None if unset."""
    if not fit_func:
        return None
    return FIT_FUNC_XAXIS_LABELS.get(fit_func, fit_func)

def _get_noise_param_label(fit_func):
    """Return the short noise parameter name for series labels (e.g. 'sigma', 'd'), defaulting to 'noise'."""
    if not fit_func:
        return 'noise'
    return FIT_FUNC_NOISE_PARAM_LABEL.get(fit_func, 'noise')


def _get_problem_goal(opt_goal):
    """Return the problem_goal ('maximise' or 'minimise') from the opt_goal store."""
    return opt_goal or 'maximise'


# ==============================================================================
# LON Feasibility Source (true / noisy)
# ==============================================================================

# Stored NoisyBinaryCoLON columns behind the noisy feasibility source (aggregated by the runner; read, never
# recalculated here).
NOISY_FEAS_COLUMNS = ("noisy_feasibility", "noisy_neighbour_feasibility", "edge_noisy_feasibility")


def _opt_key(opt):
    """The LON_data store's genotype key: '1,0,1'."""
    return ",".join(str(int(x)) for x in opt)


def noisy_feas_maps(rows):
    """String-keyed noisy feasibility lookups read from the stored columns, or None when unavailable.

    Every row must carry list-valued noisy_feasibility and noisy_neighbour_feasibility aligned with its
    local_optima, and a dict-valued edge_noisy_feasibility keyed like its edges; otherwise None (missing
    noisy data is never filled with zero). Like the existing maps, a genotype or edge seen in several rows
    keeps its first value.
    """
    from ..viz.graph.lon import edge_key

    if not rows:
        return None
    opt_map, neigh_map, edge_map = {}, {}, {}
    for row in rows:
        optima = row.get("local_optima")
        node_feas = row.get("noisy_feasibility")
        neigh_feas = row.get("noisy_neighbour_feasibility")
        edge_feas = row.get("edge_noisy_feasibility")
        if not (isinstance(optima, list) and isinstance(node_feas, list) and isinstance(neigh_feas, list)
                and isinstance(edge_feas, dict) and len(node_feas) == len(optima) == len(neigh_feas)):
            return None
        for opt, p_node, p_neigh in zip(optima, node_feas, neigh_feas):
            key = _opt_key(opt)
            opt_map.setdefault(key, float(p_node))
            neigh_map.setdefault(key, float(p_neigh))
        for (source, target), p_edge in edge_feas.items():
            edge_map.setdefault(edge_key(source, target), float(p_edge))
    return {"noisy_opt_feas_map": opt_map, "noisy_neigh_feas_map": neigh_map, "noisy_edge_feas_map": edge_map}


def feas_source_options(lon_data, current):
    """(options, value) of the LON-feas-source dropdown: Noisy only when the LON_data store carries noisy maps."""
    available = isinstance(lon_data, dict) and "noisy_opt_feas_map" in lon_data
    options = [{"label": "True", "value": "true"},
               {"label": "Noisy", "value": "noisy", "disabled": not available}]
    value = current if (available and current in ("true", "noisy")) else "true"
    return options, value


def select_feas_maps(lon_data, feas_source):
    """(effective_source, opt_feas_map, neigh_feas_map, edge_feas_map) for the LON plot.

    'noisy' with noisy maps in the store -> the stored noisy maps (edge map per edge_key). Otherwise the existing
    true maps, with edge_feas_map None so edges keep the target-node feasibility colouring.
    """
    if not isinstance(lon_data, dict):
        return "true", {}, {}, None
    if feas_source == "noisy" and "noisy_opt_feas_map" in lon_data:
        return ("noisy", lon_data.get("noisy_opt_feas_map") or {}, lon_data.get("noisy_neigh_feas_map") or {},
                lon_data.get("noisy_edge_feas_map") or {})
    return "true", lon_data.get("opt_feas_map", {}) or {}, lon_data.get("neigh_feas_map", {}) or {}, None


# ==============================================================================
# LON Fitness Source (mean noisy penalised fitness / mean noisy value)
# ==============================================================================

def noisy_value_fitness(rows):
    """The rows' stored mean_noisy_value lists, concatenated in row order like update_lon_data's fitness_values.

    None unless every row carries a mean_noisy_value list aligned with its local_optima (never zero-filled).
    """
    if not rows:
        return None
    values = []
    for row in rows:
        optima = row.get("local_optima")
        means = row.get("mean_noisy_value")
        if not (isinstance(optima, list) and isinstance(means, list) and len(means) == len(optima)):
            return None
        values.extend(float(v) for v in means)
    return values


def fitness_source_options(lon_data, current):
    """(options, value) of the LON-fitness-source dropdown: 'Mean noisy value' only when the store carries it."""
    available = isinstance(lon_data, dict) and "noisy_value_fitness_values" in lon_data
    options = [{"label": "Mean noisy penalised fitness", "value": "penalised"},
               {"label": "Mean noisy value", "value": "value", "disabled": not available}]
    value = current if (available and current in ("penalised", "value")) else "penalised"
    return options, value


def select_fitness_values(lon_data, fitness_source):
    """(effective_source, lon_data) for the LON plot.

    'value' with the stored list -> a shallow copy of the store whose fitness_values are the mean noisy values
    (aligned with local_optima); otherwise the store itself, unchanged ('penalised': the stored fitness_values).
    """
    if fitness_source == "value" and isinstance(lon_data, dict) and "noisy_value_fitness_values" in lon_data:
        selected = dict(lon_data)
        selected["fitness_values"] = lon_data["noisy_value_fitness_values"]
        return "value", selected
    return "penalised", lon_data
