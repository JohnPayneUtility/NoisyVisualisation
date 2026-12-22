"""Stage 4 dashboard: Feasibility source (true / noisy) and Feasibility colour scale (normalised / fixed).

    controls     LON-feas-source (default True, Noisy disabled until the LON data carries noisy maps),
                 LON-feas-scale (default normalised), 'By feasibility (0/1)' renamed 'Node feasibility'
    selection    noisy_feas_maps reads the stored runner columns (aligned with genotypes and edge keys, never
                 recalculated, None when anything is missing); select_feas_maps falls back to True
    colouring    True node/edge feasibility stays binary, drawn with the colourscale's end colours (feasible =
                 max, infeasible = min); noisy node and edge feasibility and (true or noisy)
                 neighbourhood feasibility are continuous through one shared bounds helper, with consistent
                 bounds for nodes, colourbar, surface and mesh; normalised = min/max present, fixed = 0..1;
                 equal values -> midpoint; fitness colouring untouched by the scale; a neighbourhood-feasibility
                 surface gets its own colourbar unless the nodes are coloured by neighbourhood feasibility

Only importable, warehouse-free modules (layout components, dashboard.helpers, viz); the callback modules
load the production warehouse at import and are exercised by test_dashboard_package's isolated probe.
"""

from __future__ import annotations

import math

import networkx as nx
import plotly.express as px
import pytest
from omegaconf import OmegaConf

import noisyvis.experiments.lon_runner as lon_runner
from noisyvis.dashboard.helpers import feas_source_options, noisy_feas_maps, select_feas_maps
from noisyvis.dashboard.layout.components import create_lon_options_section
from noisyvis.viz.config import LONConfig, PlotConfig
from noisyvis.viz.graph.lon import add_lon_edges, edge_key
from noisyvis.viz.styling import apply_node_colors, feas_colour_bounds, scaled_colour
from noisyvis.viz.traces import build_all_traces, create_lon_mesh_trace

VIRIDIS = "Viridis"


def sample(t):
    return px.colors.sample_colorscale(VIRIDIS, float(min(max(t, 0.0), 0.9999)))[0]


def key(opt):
    return ",".join(str(int(x)) for x in opt)


def config(mode="feasible", source="true", scale="normalised", edge_feas=False, **lon):
    cfg = PlotConfig()
    cfg.lon.node_colour_mode = mode
    cfg.lon.feas_source = source
    cfg.lon.feas_scale = scale
    cfg.lon.edge_colour_feas = edge_feas
    for name, value in lon.items():
        setattr(cfg.lon, name, value)
    return cfg


SOLS = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)]


def lon_graph(solutions=SOLS):
    G = nx.MultiDiGraph()
    mapping = {}
    for i, sol in enumerate(solutions):
        label = f"Local Optimum {i + 1}"
        G.add_node(label, solution=list(sol), fitness=float(10 + i), type="LON", size=5)
        mapping[(tuple(sol), "LON")] = label
    return G, mapping


def node_colours(G):
    return {tuple(d["solution"]): d["color"] for _, d in G.nodes(data=True)}


def find(component, wanted):
    """The component with id `wanted` anywhere below `component` (a component or a list of them)."""
    if isinstance(component, (list, tuple)):
        for child in component:
            hit = find(child, wanted)
            if hit is not None:
                return hit
        return None
    if getattr(component, "id", None) == wanted:
        return component
    return find(getattr(component, "children", None) or [], wanted)


# ---------------------------------------------------------------- controls

def test_feasibility_dropdowns_and_rename():
    section = create_lon_options_section()
    source = find(section, "LON-feas-source")
    assert source.value == "true" and source.clearable is False
    assert source.options == [{"label": "True", "value": "true"},
                              {"label": "Noisy", "value": "noisy", "disabled": True}]
    scale = find(section, "LON-feas-scale")
    assert scale.value == "normalised" and scale.clearable is False
    assert scale.options == [{"label": "Normalised colour scale", "value": "normalised"},
                             {"label": "Fixed colour scale", "value": "fixed"}]
    colour_mode = find(section, "LON-node-colour-mode")
    assert colour_mode.value == "fitness"
    assert colour_mode.options == [{"label": "Basic", "value": "basic"},
                                   {"label": "By fitness (range)", "value": "fitness"},
                                   {"label": "Node feasibility", "value": "feasible"},
                                   {"label": "By neighbour feasibility proportion", "value": "neigh"}]


def test_plot_config_defaults_keep_existing_behaviour():
    assert (LONConfig().feas_source, LONConfig().feas_scale) == ("true", "normalised")


@pytest.mark.parametrize("store, current, enabled, value", [
    ({"opt_feas_map": {"0,1": 1}}, "noisy", False, "true"),          # historical CoLON: noisy unavailable
    ([], "noisy", False, "true"),                                     # no selection (blank records)
    (None, "true", False, "true"),
    ({"opt_feas_map": {}, "noisy_opt_feas_map": {"0,1": 0.5}}, "noisy", True, "noisy"),
    ({"opt_feas_map": {}, "noisy_opt_feas_map": {"0,1": 0.5}}, "true", True, "true"),
])
def test_feasibility_source_is_offered_only_with_noisy_data(store, current, enabled, value):
    options, chosen = feas_source_options(store, current)
    assert options[1] == {"label": "Noisy", "value": "noisy", "disabled": not enabled}
    assert chosen == value


# ---------------------------------------------------------------- reading the stored columns

def _runner_row():
    """A real NoisyBinaryCoLON results row: two runs merged by the runner, then its row builder."""
    items = {0: (10, 4), 1: (7, 3), 2: (5, 6), 3: (8, 5), 4: (6, 2), 5: (9, 7)}
    args = (6, (1.0,), "binary_attribute", 1, 2, 12, "eval_noisy_kp_v2_penalty",
            {"items_dict": items, "capacity": 13, "noise_intensity": 1, "penalty": 10},
            "noisyvis.problems.constraints.knap_violation", {"items_dict": items, "capacity": 13})
    settings = {"comparison_mode": "fitness", "re_evaluate_accepted_sol": False,
                "only_improving_perturbations": False, "include_start_nodes": False}
    agg = lon_runner._new_noisy_colon_aggregate()
    for seed in (1, 2):
        lon_runner._merge_noisy_colon(agg, lon_runner._run_single_noisy_colon_worker(seed, *args, **settings))
    cfg = OmegaConf.create({"lon": {"name": "t", "n_flips_mut": 1, "n_flips_pert": 2},
                            "problem": {"fitness_fn": "eval_noisy_kp_v2_penalty"}})
    prob = {"name": "kp", "type": "discrete", "goal": "max", "dimensions": 6, "opt_global": None, "PID": "x"}
    return lon_runner._noisy_colon_row(cfg, prob, agg, settings, args[7])


def test_noisy_maps_are_the_stored_values_aligned_with_genotypes_and_edges():
    row = _runner_row()
    assert row["n_local_optima"] > 2
    maps = noisy_feas_maps([row])
    for i, opt in enumerate(row["local_optima"]):
        assert maps["noisy_opt_feas_map"][key(opt)] == row["noisy_feasibility"][i]
        assert maps["noisy_neigh_feas_map"][key(opt)] == row["noisy_neighbour_feasibility"][i]
    assert len(maps["noisy_edge_feas_map"]) == len(row["edges"])
    for (src, dst), p in row["edge_noisy_feasibility"].items():
        assert maps["noisy_edge_feas_map"][edge_key(src, dst)] == p
    # edge proportions are their own: at least one edge differs from its target's node proportion
    assert any(p != row["noisy_feasibility"][row["local_optima"].index(dst)]
               for (_, dst), p in row["edge_noisy_feasibility"].items()) or len(row["edges"]) == 0


HISTORICAL_COLON = {"local_optima": [(0, 1)], "fitness_values": [3.0], "edges": {((0, 1), (0, 1)): 2},
                    "optima_feasibility": [1], "neighbour_feasibility": [0.5], "visit_proportions": [2.0]}
NOISY = {"local_optima": [(0, 1)], "noisy_feasibility": [0.25], "noisy_neighbour_feasibility": [0.4],
         "edge_noisy_feasibility": {((0, 1), (0, 1)): 0.5}}


@pytest.mark.parametrize("rows", [
    [HISTORICAL_COLON],                                                       # original BinaryCoLON row
    [{"local_optima": [(0, 1)], "fitness_values": [3.0], "edges": {}}],      # BinaryLON row
    [dict(HISTORICAL_COLON, noisy_feasibility=math.nan, noisy_neighbour_feasibility=math.nan,
          edge_noisy_feasibility=math.nan)],                                  # warehouse NaN for old rows
    [NOISY, HISTORICAL_COLON],                                                # any row lacking them
    [dict(NOISY, noisy_feasibility=[0.25, 0.5])],                             # misaligned lengths
    [],
], ids=["binary-colon", "binary-lon", "nan", "mixed", "misaligned", "empty"])
def test_missing_noisy_fields_mean_unavailable_never_zero(rows):
    assert noisy_feas_maps(rows) is None


def test_select_feas_maps():
    true_opt, true_neigh = {"0,1": 1}, {"0,1": 0.5}
    historical = {"opt_feas_map": true_opt, "neigh_feas_map": true_neigh}
    noisy = dict(historical, **noisy_feas_maps([NOISY]))
    assert select_feas_maps(historical, "true") == ("true", true_opt, true_neigh, None)
    assert select_feas_maps(historical, "noisy") == ("true", true_opt, true_neigh, None)   # safe fallback
    assert select_feas_maps(noisy, "true") == ("true", true_opt, true_neigh, None)
    assert select_feas_maps(noisy, "noisy") == ("noisy", {"0,1": 0.25}, {"0,1": 0.4}, {"0,1|0,1": 0.5})
    assert select_feas_maps([], "noisy") == ("true", {}, {}, None)


# ---------------------------------------------------------------- node colouring

def test_true_node_feasibility_stays_binary_under_both_scales():
    for scale in ("normalised", "fixed"):
        G, _ = lon_graph()
        apply_node_colors(G, config("feasible", "true", scale), {key(SOLS[0]): 1, key(SOLS[1]): 0})
        colours = node_colours(G)
        assert (colours[SOLS[0]], colours[SOLS[1]], colours[SOLS[2]]) == (sample(1.0), sample(0.0), "grey")


def test_noisy_node_feasibility_is_continuous_and_matches_the_neighbourhood_path():
    values = {key(SOLS[0]): 0.2, key(SOLS[1]): 0.4, key(SOLS[2]): 0.6, key(SOLS[3]): 0.9}
    G, _ = lon_graph()
    apply_node_colors(G, config("feasible", "noisy"), opt_feas_map=values)
    noisy = node_colours(G)
    G2, _ = lon_graph()
    apply_node_colors(G2, config("neigh", "noisy"), neigh_feas_map=values)
    assert noisy == node_colours(G2)                        # same continuous machinery
    assert noisy[SOLS[1]] != noisy[SOLS[2]]                 # 0.4 vs 0.6: no 0.5 threshold
    assert noisy[SOLS[0]] == sample(0.0) and noisy[SOLS[3]] == sample(1.0)   # normalised to 0.2..0.9


def test_missing_noisy_node_is_grey():
    G, _ = lon_graph()
    apply_node_colors(G, config("feasible", "noisy"), opt_feas_map={key(SOLS[0]): 0.5})
    assert node_colours(G)[SOLS[1]] == "grey"


def test_neighbourhood_default_colours_are_unchanged():
    """Normalised neighbourhood colouring reproduces the pre-Stage-4 formula exactly."""
    values = {key(SOLS[0]): 0.1, key(SOLS[1]): 0.4, key(SOLS[2]): 0.7}
    G, _ = lon_graph()
    apply_node_colors(G, config("neigh"), neigh_feas_map=values)
    colours = node_colours(G)
    for sol, p in zip(SOLS[:3], (0.1, 0.4, 0.7)):
        assert colours[sol] == sample((p - 0.1) / (0.7 - 0.1))
    assert colours[SOLS[3]] == "grey"


def test_fixed_scale_samples_the_raw_proportion():
    values = {key(SOLS[0]): 0.2, key(SOLS[1]): 0.6}
    for mode, kwargs in (("neigh", {"neigh_feas_map": values}), ("feasible", {"opt_feas_map": values})):
        G, _ = lon_graph()
        apply_node_colors(G, config(mode, "noisy", "fixed"), **kwargs)
        colours = node_colours(G)
        assert (colours[SOLS[0]], colours[SOLS[1]]) == (sample(0.2), sample(0.6))


@pytest.mark.parametrize("scale, expected", [("normalised", 0.5), ("fixed", 0.4)])
def test_equal_values_never_divide_by_zero(scale, expected):
    values = {key(s): 0.4 for s in SOLS}
    G, _ = lon_graph()
    apply_node_colors(G, config("neigh", scale=scale), neigh_feas_map=values)
    assert set(node_colours(G).values()) == {sample(expected)}
    assert scaled_colour(0.4, 0.4, 0.4, VIRIDIS) == sample(0.5)


def test_fitness_colouring_ignores_the_feasibility_scale():
    colours = []
    for scale in ("normalised", "fixed"):
        G, _ = lon_graph()
        apply_node_colors(G, config("fitness", "noisy", scale), {key(SOLS[0]): 0.3}, {key(SOLS[0]): 0.3})
        colours.append(node_colours(G))
    assert colours[0] == colours[1]


def test_bounds_helper():
    assert feas_colour_bounds([0.3, None, 0.7], "normalised") == (0.3, 0.7)
    assert feas_colour_bounds([0.3, 0.7], "fixed") == (0.0, 1.0)
    assert feas_colour_bounds([None], "normalised") == (0.0, 1.0)


# ---------------------------------------------------------------- edges

A, B, C = (0, 0, 1), (0, 1, 1), (1, 0, 1)


def edge_colours(edges, cfg, opt_map=None, edge_map=None):
    G, mapping = lon_graph([A, B, C])
    add_lon_edges(G, {"edges": edges}, mapping, cfg, opt_map, edge_map)
    by_label = {label: sol for (sol, _), label in mapping.items()}
    return {(by_label[u], by_label[v]): d["color"] for u, v, d in G.edges(data=True)}


def test_true_edges_keep_binary_target_colouring_and_weight_colouring():
    edges = {(A, B): 1, (B, C): 3}
    assert edge_colours(edges, config(edge_feas=True), {key(B): 1, key(C): 0}) == {(A, B): sample(1.0),
                                                                                   (B, C): sample(0.0)}
    plasma = edge_colours(edges, config(edge_feas=False), {key(B): 1, key(C): 0})
    assert plasma == {(A, B): px.colors.sample_colorscale("plasma", 0.0)[0],
                      (B, C): px.colors.sample_colorscale("plasma", 0.9999)[0]}


def test_noisy_edges_use_their_own_stored_proportion():
    edges = {(A, B): 1, (C, B): 1, (B, C): 1}
    node_map = {key(B): 1.0, key(C): 0.0}                    # targets' node proportions (must be ignored)
    edge_map = {edge_key(A, B): 0.2, edge_key(C, B): 0.8}    # (B, C) has no stored value
    colours = edge_colours(edges, config(source="noisy", edge_feas=True), node_map, edge_map)
    assert colours[(A, B)] == sample(0.0) and colours[(C, B)] == sample(1.0)   # normalised 0.2..0.8
    assert colours[(A, B)] != colours[(C, B)]               # same target, different edge values
    assert colours[(B, C)] == "black"                       # missing stays the default

    fixed = edge_colours(edges, config(source="noisy", scale="fixed", edge_feas=True), node_map, edge_map)
    assert (fixed[(A, B)], fixed[(C, B)]) == (sample(0.2), sample(0.8))


# ---------------------------------------------------------------- colourbar, surface and mesh bounds

def _traces(cfg, opt_map=None, neigh_map=None):
    G, _ = lon_graph()
    apply_node_colors(G, cfg, opt_map, neigh_map)
    pos = {f"Local Optimum {i + 1}": (float(i % 2), float(i // 2)) for i in range(len(SOLS))}
    return build_all_traces(G, pos, cfg, None, None, neigh_map, opt_map)


def _colourbar(traces):
    bars = [t for t in traces if getattr(t, "marker", None) is not None and t.marker.showscale]
    assert len(bars) == 1
    return bars[0].marker.cmin, bars[0].marker.cmax, bars[0].marker.colorbar.title.text


VALUES = {key(SOLS[0]): 0.2, key(SOLS[1]): 0.4, key(SOLS[2]): 0.6, key(SOLS[3]): 0.8}


@pytest.mark.parametrize("scale, bounds", [("normalised", (0.2, 0.8)), ("fixed", (0.0, 1.0))])
def test_colourbars_match_the_node_bounds(scale, bounds):
    assert _colourbar(_traces(config("neigh", scale=scale), neigh_map=VALUES)) == \
           bounds + ("Neighbourhood<br>Feasibility",)
    assert _colourbar(_traces(config("feasible", "noisy", scale), opt_map=VALUES)) == bounds + ("Node<br>Feasibility",)


def test_true_node_feasibility_has_no_colourbar_and_fitness_colourbar_is_unchanged():
    traces = _traces(config("feasible", "true", "fixed"), opt_map={key(SOLS[0]): 1})
    assert not [t for t in traces if getattr(t, "marker", None) is not None and t.marker.showscale]
    assert _colourbar(_traces(config("fitness", scale="fixed"))) == (10.0, 13.0, "Fitness")


@pytest.mark.parametrize("scale, bounds", [("normalised", (0.2, 0.8)), ("fixed", (0.0, 1.0))])
def test_surface_uses_the_same_bounds(scale, bounds):
    traces = _traces(config("neigh", scale=scale, display_surface=True, surface_colour="neigh_feas"),
                     neigh_map=VALUES)
    [surface] = [t for t in traces if t.type == "surface"]
    assert (surface.cmin, surface.cmax) == bounds


SURFACE_TITLE = "Surface:<br>Neighbourhood<br>Feasibility"


def _colourbars(traces):
    """Every colourbar as (cmin, cmax, title, x), in trace order."""
    return [(t.marker.cmin, t.marker.cmax, t.marker.colorbar.title.text, t.marker.colorbar.x)
            for t in traces if getattr(t, "marker", None) is not None and t.marker.showscale]


@pytest.mark.parametrize("scale, bounds", [("normalised", (0.2, 0.8)), ("fixed", (0.0, 1.0))])
def test_neighbourhood_surface_gets_its_own_colourbar(scale, bounds):
    traces = _traces(config("fitness", scale=scale, display_surface=True, surface_colour="neigh_feas"),
                     neigh_map=VALUES)
    assert _colourbars(traces) == [(10.0, 13.0, "Fitness", 1.02), bounds + (SURFACE_TITLE, 1.17)]
    [surface] = [t for t in traces if t.type == "surface"]
    assert (surface.cmin, surface.cmax) == bounds                  # the bar describes the surface's own range


def test_surface_colourbar_alone_with_binary_node_feasibility():
    traces = _traces(config("feasible", "true", display_surface=True, surface_colour="neigh_feas"),
                     opt_map={key(SOLS[0]): 1}, neigh_map=VALUES)
    assert _colourbars(traces) == [(0.2, 0.8, SURFACE_TITLE, 1.02)]


def test_neighbourhood_nodes_and_surface_share_one_colourbar():
    traces = _traces(config("neigh", display_surface=True, surface_colour="neigh_feas"), neigh_map=VALUES)
    assert _colourbars(traces) == [(0.2, 0.8, "Neighbourhood<br>Feasibility", 1.02)]


@pytest.mark.parametrize("neigh_map, lon", [
    ({}, dict(display_surface=True, surface_colour="neigh_feas")),       # no values: surface coloured by z
    (VALUES, dict(display_surface=False, surface_colour="neigh_feas")),  # no surface
    (VALUES, dict(display_mesh=True, surface_colour="neigh_feas")),      # mesh only
    (VALUES, dict(display_surface=True, surface_colour="fitness")),      # fitness surface: unchanged
])
def test_no_surface_colourbar_otherwise(neigh_map, lon):
    traces = _traces(config("fitness", **lon), neigh_map=neigh_map)
    assert _colourbars(traces) == [(10.0, 13.0, "Fitness", 1.02)]


def test_mesh_bounds():
    traces = _traces(config("neigh", scale="fixed", display_mesh=True, surface_colour="neigh_feas"),
                     neigh_map=VALUES)
    [mesh] = [t for t in traces if t.type == "mesh3d"]
    assert (mesh.cmin, mesh.cmax) == (0.0, 1.0)
    default = create_lon_mesh_trace([0, 1, 0], [0, 0, 1], [1, 2, 3], [0.2, 0.4, 0.6])
    assert (default.cmin, default.cmax) == (None, None)          # normalised: Plotly's own range, as before


# ---------------------------------------------------------------- fitness source (Stage 4b)

from noisyvis.dashboard.helpers import (convert_to_single_edges_format, convert_to_split_edges_format,
                                        fitness_source_options, noisy_value_fitness, select_fitness_values)
from noisyvis.viz.graph.lon import add_lon_nodes


def test_fitness_source_dropdown():
    source = find(create_lon_options_section(), "LON-fitness-source")
    assert source.value == "penalised" and source.clearable is False
    assert source.options == [{"label": "Mean noisy penalised fitness", "value": "penalised"},
                              {"label": "Mean noisy value", "value": "value", "disabled": True}]


@pytest.mark.parametrize("store, current, enabled, value", [
    ({"fitness_values": [1.0]}, "value", False, "penalised"),         # historical rows: no mean noisy value
    ([], "value", False, "penalised"),                                 # no selection (blank records)
    ({"fitness_values": [1.0], "noisy_value_fitness_values": [2.0]}, "value", True, "value"),
    ({"fitness_values": [1.0], "noisy_value_fitness_values": [2.0]}, "penalised", True, "penalised"),
])
def test_mean_noisy_value_is_offered_only_with_stored_values(store, current, enabled, value):
    options, chosen = fitness_source_options(store, current)
    assert options[1] == {"label": "Mean noisy value", "value": "value", "disabled": not enabled}
    assert chosen == value


def test_noisy_value_fitness_is_the_stored_column_aligned_with_the_store():
    row = _runner_row()
    assert noisy_value_fitness([row]) == row["mean_noisy_value"]
    other = dict(NOISY, local_optima=[(0, 1), (1, 1)], mean_noisy_value=[7.0, 8.5])
    assert noisy_value_fitness([row, other]) == row["mean_noisy_value"] + [7.0, 8.5]   # row order, like the store


@pytest.mark.parametrize("rows", [
    [HISTORICAL_COLON],
    [{"local_optima": [(0, 1)], "fitness_values": [3.0], "edges": {}}],
    [dict(HISTORICAL_COLON, mean_noisy_value=math.nan)],
    [dict(NOISY, mean_noisy_value=[1.0, 2.0])],                         # misaligned
    [dict(NOISY, mean_noisy_value=[1.0]), HISTORICAL_COLON],            # mixed
    [],
], ids=["binary-colon", "binary-lon", "nan", "misaligned", "mixed", "empty"])
def test_missing_mean_noisy_value_means_unavailable(rows):
    assert noisy_value_fitness(rows) is None


def test_select_fitness_values():
    store = {"local_optima": [(0, 1)], "fitness_values": [-205.5], "noisy_value_fitness_values": [377.3]}
    source, same = select_fitness_values(store, "penalised")
    assert source == "penalised" and same is store
    source, chosen = select_fitness_values(store, "value")
    assert source == "value" and chosen["fitness_values"] == [377.3]
    assert store["fitness_values"] == [-205.5]                                  # the store is not modified
    assert {k: v for k, v in chosen.items() if k != "fitness_values"} == \
           {k: v for k, v in store.items() if k != "fitness_values"}
    historical = {"local_optima": [(0, 1)], "fitness_values": [3.0]}
    assert select_fitness_values(historical, "value") == ("penalised", historical)   # safe fallback


def _node_fitness(store, source):
    """The node fitness the LON plot builds from the store under `source` (update_plot's graph path)."""
    _, selected = select_fitness_values(store, source)
    cfg = PlotConfig()
    cfg.noisy_lon.samples = 0
    G = nx.MultiDiGraph()
    mapping, _ = add_lon_nodes(G, convert_to_single_edges_format(selected), {}, cfg, "f1_l-d_kp_10_269")
    return {tuple(d["solution"]): d["fitness"] for _, d in G.nodes(data=True)}


def test_plotted_node_fitness_follows_the_fitness_source():
    row = _runner_row()
    store = convert_to_split_edges_format({k: row[k] for k in ("local_optima", "fitness_values", "edges")})
    store["noisy_value_fitness_values"] = noisy_value_fitness([row])
    by_value = _node_fitness(store, "value")
    by_penalised = _node_fitness(store, "penalised")
    for i, opt in enumerate(row["local_optima"]):
        assert by_value[tuple(opt)] == row["mean_noisy_value"][i]
        assert by_penalised[tuple(opt)] == row["fitness_values"][i]


def test_deb_infeasible_looking_optimum_is_negative_only_when_penalised():
    store = convert_to_split_edges_format({"local_optima": [(1, 1, 0), (0, 1, 1)], "fitness_values": [-205.5, 50.0],
                                           "edges": {((1, 1, 0), (0, 1, 1)): 1}})
    store["noisy_value_fitness_values"] = [377.3, 50.0]
    assert _node_fitness(store, "penalised")[(1, 1, 0)] == -205.5
    assert _node_fitness(store, "value")[(1, 1, 0)] == 377.3
