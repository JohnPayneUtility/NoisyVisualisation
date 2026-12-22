"""NoisyBinaryCoLON through lon_runner (noisy CoLON, Stage 3).

    dispatch     lon.colon_impl: absent -> BinaryCoLON path (historical row, no new columns); NoisyBinaryCoLON ->
                 the noisy worker; anything else raises; settings, compression, violation_fn and fitness_fn are
                 validated before any worker runs
    forwarding   the noisy worker seeds, resolves its callables and forwards every construction setting
    aggregation  counts and sums add up per genotype and edge, in any merge order, without aliasing; true
                 feasibility is kept once and checked; means come from totals, never from per-run means
    row          every per-node list follows local_optima, every per-edge dict has the keys of edges; both mean
                 penalised fitness (= fitness_values) and mean noisy value are kept; metadata scalars
    persistence  pickle round trip; warehouse append onto a historical CoLON row; dashboard LON table columns
    real runs    sequential == parallel totals; V1 noisy feasibility == true feasibility; one isolated end-to-end
                 run of run_colon_parallel.py, sequential and parallel

In-process tests replace lon_runner._log_and_persist_lon_df, so nothing is written outside tmp_path and the
isolated harness root.
"""

from __future__ import annotations

import concurrent.futures
import copy
import random
import shutil
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

import noisyvis.experiments.lon_runner as lon_runner
from harness.run_isolated import run_isolated
from noisyvis.algorithms.operators import binary_attribute
from noisyvis.dashboard.tables import get_lon_display_columns
from noisyvis.experiments.config.workflows import resolve_colon_config
from noisyvis.problems.constraints import knap_violation
from noisyvis.problems.knapsack import eval_noisy_kp_v2_penalty
from noisyvis.results.store import save_or_append_results

TEST_CONFIGS = Path(__file__).resolve().parent / "configs"
DELETE = object()

NEW_LIST_COLUMNS = ("mean_noisy_fitness", "mean_noisy_value", "noisy_feasibility", "noisy_neighbour_feasibility",
                    "obs_counts")
NEW_EDGE_COLUMNS = ("edge_true_feasibility", "edge_noisy_feasibility", "edge_noisy_feas_counts")
NEW_SCALAR_COLUMNS = ("colon_impl", "comparison_mode", "re_evaluate_accepted_sol", "only_improving_perturbations",
                      "fitness_fn", "noise_intensity", "penalty", "num_runs")
NODE_LIST_COLUMNS = ("fitness_values", "optima_feasibility", "neighbour_feasibility", "visit_counts",
                     "visit_proportions") + NEW_LIST_COLUMNS


def load_cfg(name, **sections):
    """A test config with per-section overrides; DELETE removes a key."""
    raw = OmegaConf.to_container(OmegaConf.load(TEST_CONFIGS / f"{name}.yaml"))
    for section, updates in sections.items():
        raw.setdefault(section, {})
        for key, value in updates.items():
            if value is DELETE:
                raw[section].pop(key, None)
            else:
                raw[section][key] = value
    return OmegaConf.create(raw)


def noisy_cfg(**sections):
    return load_cfg("noisy_colon_knapsack", **sections)


@pytest.fixture
def captured(monkeypatch):
    frames = []
    monkeypatch.setattr(lon_runner, "_log_and_persist_lon_df", lambda df, track=True: frames.append(df))
    return frames


class Recorder:
    def __init__(self, results=None):
        self.results = results
        self.calls = []

    def __call__(self, seed, *args, **kwargs):
        self.calls.append((seed, args, kwargs))
        if self.results is None:
            raise AssertionError("this worker must not be called")
        return copy.deepcopy(self.results[len(self.calls) - 1])


# ---------------------------------------------------------------- hand-built worker results

A, B, C = (1, 0), (0, 1), (1, 1)


def node(visits, obs, fit_sum, value_sum, noisy_feas, nb_evals, nb_noisy_feas):
    return {"visits": visits, "obs": obs, "fit_sum": fit_sum, "value_sum": value_sum, "noisy_feas": noisy_feas,
            "nb_evals": nb_evals, "nb_noisy_feas": nb_noisy_feas}


RUN1 = {"local_optima": [A, B],
        "node_stats": {A: node(1, 1, 10.0, 12.0, 1, 10, 4), B: node(2, 2, 5.0, 9.0, 0, 20, 0)},
        "true_feas": {A: 1, B: 0}, "true_neigh_feas": {A: 0.5, B: 0.1},
        "edges": {(A, B): 1, (B, B): 1}, "edge_noisy_feas": {(A, B): 0, (B, B): 0},
        "comparison_mode": "fitness", "re_evaluate_accepted_sol": False}
RUN2 = {"local_optima": [A, C],
        "node_stats": {A: node(3, 3, 6.0, 6.0, 0, 30, 3), C: node(1, 1, 7.0, 7.0, 1, 10, 10)},
        "true_feas": {A: 1, C: 1}, "true_neigh_feas": {A: 0.5, C: 1.0},
        "edges": {(A, A): 2, (A, C): 1}, "edge_noisy_feas": {(A, A): 0, (A, C): 1},
        "comparison_mode": "fitness", "re_evaluate_accepted_sol": False}


def merged(*runs):
    agg = lon_runner._new_noisy_colon_aggregate()
    for run in runs:
        lon_runner._merge_noisy_colon(agg, run)
    return agg


# ---------------------------------------------------------------- dispatch and validation

def test_absent_colon_impl_keeps_the_binary_colon_path(monkeypatch, captured):
    historical = ([A, B], [3.0, 1.0], {(A, B): 2}, [1, 0], {(A, B): 0}, [0.5, 0.1], {A: 1, B: 2})
    old, new = Recorder([historical]), Recorder()
    monkeypatch.setattr(lon_runner, "_run_single_colon_worker", old)
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", new)
    cfg = load_cfg("colon_knapsack_noisy", run={"num_runs": 1}, mlflow={"enabled": False},
                   lon={"compression_accs": ["None"]})
    assert "colon_impl" not in cfg.lon

    lon_runner.run_colon_experiment(cfg)

    assert len(old.calls) == 1 and new.calls == []
    [df] = captured
    assert not set(df.columns) & set(NEW_LIST_COLUMNS + NEW_EDGE_COLUMNS + NEW_SCALAR_COLUMNS)
    row = df.iloc[0]
    assert row["fitness_values"] == [3.0, 1.0] and row["visit_counts"] == [1, 2]


def test_noisy_colon_impl_runs_the_noisy_worker_with_every_setting(monkeypatch, captured):
    old, new = Recorder(), Recorder([RUN1, RUN2])
    monkeypatch.setattr(lon_runner, "_run_single_colon_worker", old)
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", new)
    cfg = noisy_cfg(run={"num_runs": 2, "seed": 5},
                    lon={"comparison_mode": "deb", "re_evaluate_accepted_sol": True,
                         "only_improving_perturbations": True})

    lon_runner.run_colon_experiment(cfg)

    assert old.calls == []
    assert [seed for seed, _, _ in new.calls] == [5, 6]
    for _, args, kwargs in new.calls:
        assert kwargs == {"comparison_mode": "deb", "re_evaluate_accepted_sol": True,
                          "only_improving_perturbations": True, "include_start_nodes": False}
        (len_sol, weights, attr, n_mut, n_pert, attempts, fitness_fn, fit_params, viol_fn, viol_params) = args
        assert (len_sol, weights, attr, n_mut, n_pert, attempts) == (10, (1.0,), "binary_attribute", 1, 2, 15)
        assert fitness_fn == "eval_noisy_kp_v2_penalty" and viol_fn == "noisyvis.problems.constraints.knap_violation"
        assert fit_params["noise_intensity"] == 1 and fit_params["penalty"] == 10
        assert len(fit_params["items_dict"]) == 10 and viol_params["capacity"] == fit_params["capacity"]
    [df] = captured
    row = df.iloc[0]
    assert (row["colon_impl"], row["comparison_mode"], row["re_evaluate_accepted_sol"],
            row["only_improving_perturbations"]) == ("NoisyBinaryCoLON", "deb", True, True)


@pytest.mark.parametrize("sections, message", [
    ({"lon": {"colon_impl": "NoisyCoLON"}}, "colon_impl"),
    ({"lon": {"comparison_mode": DELETE}}, "comparison_mode"),
    ({"lon": {"re_evaluate_accepted_sol": DELETE}}, "re_evaluate_accepted_sol"),
    ({"lon": {"only_improving_perturbations": DELETE}}, "only_improving_perturbations"),
    ({"lon": {"comparison_mode": "pareto"}}, "comparison_mode"),
    ({"lon": {"compression_accs": ["None", 1]}}, "compression"),
    ({"problem": {"violation_fn": DELETE}}, "violation_fn"),
    ({"problem": {"fitness_fn": "eval_noisy_kp_v2"}}, "return_violation"),
], ids=["unknown-impl", "no-mode", "no-re-eval", "no-only-improving", "bad-mode", "compression",
        "no-violation-fn", "fitness-fn-without-return-violation"])
def test_invalid_configs_raise_before_any_worker_runs(monkeypatch, captured, sections, message):
    old, new = Recorder(), Recorder()
    monkeypatch.setattr(lon_runner, "_run_single_colon_worker", old)
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", new)
    with pytest.raises(ValueError, match=message):
        lon_runner.run_colon_experiment(noisy_cfg(**sections))
    assert old.calls == [] and new.calls == [] and captured == []


def test_worker_seeds_and_forwards_to_noisy_binary_colon(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs, draw=random.random())
        return "result"

    monkeypatch.setattr(lon_runner, "NoisyBinaryCoLON", fake)
    items = {0: (5, 4), 1: (4, 3), 2: (3, 2)}
    out = lon_runner._run_single_noisy_colon_worker(
        7, 3, (1.0,), "binary_attribute", 1, 2, 5, "eval_noisy_kp_v2_penalty",
        {"items_dict": items, "capacity": 6, "noise_intensity": 1}, "noisyvis.problems.constraints.knap_violation",
        {"items_dict": items, "capacity": 6},
        comparison_mode="deb", re_evaluate_accepted_sol=True, only_improving_perturbations=False,
        include_start_nodes=False)

    assert out == "result"
    random.seed(7)
    assert seen.pop("draw") == random.random()
    assert seen.pop("fitness_function") == (eval_noisy_kp_v2_penalty, {"items_dict": items, "capacity": 6,
                                                                        "noise_intensity": 1})
    assert seen.pop("violation_function") == (knap_violation, {"items_dict": items, "capacity": 6})
    assert seen == {"pert_attempts": 5, "len_sol": 3, "weights": (1.0,), "attr_function": binary_attribute,
                    "n_flips_mut": 1, "n_flips_pert": 2, "improv_method": "best", "include_start_nodes": False,
                    "only_improving_perturbations": False, "comparison_mode": "deb",
                    "re_evaluate_accepted_sol": True}


# ---------------------------------------------------------------- aggregation

def test_repeated_genotypes_and_edges_are_summed():
    agg = merged(RUN1, RUN2)
    assert agg["local_optima"] == [A, B, C] and agg["n_runs"] == 2
    assert agg["node_stats"][A] == node(4, 4, 16.0, 18.0, 1, 40, 7)
    assert agg["node_stats"][B] == RUN1["node_stats"][B] and agg["node_stats"][C] == RUN2["node_stats"][C]
    assert agg["edges"] == {(A, B): 1, (B, B): 1, (A, A): 2, (A, C): 1}
    assert agg["edge_noisy_feas"] == {(A, B): 0, (B, B): 0, (A, A): 0, (A, C): 1}
    assert agg["true_feas"] == {A: 1, B: 0, C: 1} and agg["true_neigh_feas"] == {A: 0.5, B: 0.1, C: 1.0}


def test_merge_order_does_not_change_the_totals_and_never_aliases_runs():
    run1, run2 = copy.deepcopy(RUN1), copy.deepcopy(RUN2)
    forward, backward = merged(run1, run2), merged(run2, run1)
    for key in ("node_stats", "edges", "edge_noisy_feas", "true_feas", "true_neigh_feas"):
        assert forward[key] == backward[key]
    assert set(forward["local_optima"]) == set(backward["local_optima"])
    assert run1 == RUN1 and run2 == RUN2                      # inputs untouched
    assert forward["node_stats"][A] is not run1["node_stats"][A]


def test_contradictory_true_feasibility_raises():
    bad = copy.deepcopy(RUN2)
    bad["true_feas"][A] = 0
    with pytest.raises(ValueError, match="true feasibility"):
        merged(RUN1, bad)


# ---------------------------------------------------------------- the results row

@pytest.fixture
def noisy_row(monkeypatch, captured):
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", Recorder([RUN1, RUN2]))
    lon_runner.run_colon_experiment(noisy_cfg(run={"num_runs": 2}))
    [df] = captured
    assert len(df) == 1
    return df


def test_statistics_come_from_totals_not_from_per_run_means(noisy_row):
    row = noisy_row.iloc[0]
    a = row["local_optima"].index(A)
    assert row["mean_noisy_fitness"][a] == 4.0           # 16 / 4, not mean(10, 2) = 6
    assert row["noisy_feasibility"][a] == 0.25           # 1 / 4, not mean(1, 0) = 0.5
    assert row["noisy_neighbour_feasibility"][a] == 7 / 40   # not mean(0.4, 0.1) = 0.25
    assert row["mean_noisy_value"][a] == 4.5
    assert row["visit_counts"][a] == 4 and row["obs_counts"][a] == 4
    assert row["visit_proportions"][a] == 2.0            # arrivals per run: may exceed 1


def test_both_means_are_kept_and_fitness_values_is_mean_penalised_fitness(noisy_row):
    row = noisy_row.iloc[0]
    assert row["fitness_values"] == row["mean_noisy_fitness"]
    b = row["local_optima"].index(B)                     # truly infeasible: penalised 2.5, unpenalised 4.5
    assert (row["mean_noisy_fitness"][b], row["mean_noisy_value"][b]) == (2.5, 4.5)


def test_per_node_lists_and_per_edge_dicts_are_aligned(noisy_row):
    row = noisy_row.iloc[0]
    optima, stats = row["local_optima"], row["noisy_node_stats"]
    assert row["n_local_optima"] == len(optima) == 3 and set(stats) == set(optima)
    for column in NODE_LIST_COLUMNS:
        assert len(row[column]) == len(optima), column
    truth = {A: (1, 0.5), B: (0, 0.1), C: (1, 1.0)}
    for i, opt in enumerate(optima):
        assert (row["optima_feasibility"][i], row["neighbour_feasibility"][i]) == truth[opt]
        assert row["visit_counts"][i] == stats[opt]["visits"] and row["obs_counts"][i] == stats[opt]["obs"]
        assert row["mean_noisy_fitness"][i] == stats[opt]["fit_sum"] / stats[opt]["obs"]
    edges = row["edges"]
    assert edges == {(A, B): 1, (B, B): 1, (A, A): 2, (A, C): 1}
    for column in NEW_EDGE_COLUMNS:
        assert set(row[column]) == set(edges), column
    assert row["edge_true_feasibility"] == {(A, B): 0, (B, B): 0, (A, A): 1, (A, C): 1}
    assert row["edge_noisy_feasibility"] == {(A, B): 0.0, (B, B): 0.0, (A, A): 0.0, (A, C): 1.0}


def test_metadata_scalars(noisy_row):
    row = noisy_row.iloc[0]
    assert (row["colon_impl"], row["comparison_mode"], row["re_evaluate_accepted_sol"],
            row["only_improving_perturbations"]) == ("NoisyBinaryCoLON", "fitness", False, False)
    assert (row["fitness_fn"], row["noise_intensity"], row["penalty"], row["num_runs"]) == \
           ("eval_noisy_kp_v2_penalty", 1, 10, 2)
    assert (row["compression_val"], row["LON_Algo"], row["PID"]) == ("None", "NoisyCoLON_harness", "f1_l-d_kp_10_269")


def test_penalty_defaults_to_the_fitness_functions_own_default(monkeypatch, captured):
    cfg = noisy_cfg(run={"num_runs": 1})
    del cfg.problem.fitness_params["penalty"]
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", Recorder([RUN1]))
    lon_runner.run_colon_experiment(cfg)
    assert captured[-1].iloc[0]["penalty"] == 10   # eval_noisy_kp_v2_penalty's default


# ---------------------------------------------------------------- persistence and dashboard compatibility

def test_row_survives_pickle_and_appends_onto_historical_colon_rows(monkeypatch, captured, tmp_path):
    historical = ([A, B], [3.0, 1.0], {(A, B): 2}, [1, 0], {(A, B): 0}, [0.5, 0.1], {A: 1, B: 2})
    monkeypatch.setattr(lon_runner, "_run_single_colon_worker", Recorder([historical]))
    lon_runner.run_colon_experiment(load_cfg("colon_knapsack_noisy", run={"num_runs": 1}, mlflow={"enabled": False},
                                             lon={"compression_accs": ["None"]}))
    monkeypatch.setattr(lon_runner, "_run_single_noisy_colon_worker", Recorder([RUN1, RUN2]))
    lon_runner.run_colon_experiment(noisy_cfg(run={"num_runs": 2}))
    old_df, new_df = captured

    new_df.to_pickle(tmp_path / "row.pkl")
    pd.testing.assert_frame_equal(pd.read_pickle(tmp_path / "row.pkl"), new_df)

    warehouse = tmp_path / "lon_results.pkl"
    save_or_append_results(old_df, warehouse)
    save_or_append_results(new_df, warehouse)
    both = pd.read_pickle(warehouse)
    assert len(both) == 2
    assert both.iloc[0]["fitness_values"] == [3.0, 1.0]
    assert all(pd.isna(both.iloc[0][c]) for c in NEW_LIST_COLUMNS + NEW_EDGE_COLUMNS + NEW_SCALAR_COLUMNS)
    assert both.iloc[1]["edge_noisy_feasibility"] == new_df.iloc[0]["edge_noisy_feasibility"]

    # the dashboard's LON table must only ever see scalar columns
    for column in get_lon_display_columns(both):
        assert not any(isinstance(v, (list, tuple, dict)) for v in both[column]), column


# ---------------------------------------------------------------- real runs

ITEMS6, CAP6 = {0: (10, 4), 1: (7, 3), 2: (5, 6), 3: (8, 5), 4: (6, 2), 5: (9, 7)}, 13


def _real_args(fitness_fn="eval_noisy_kp_v2_penalty"):
    return (6, (1.0,), "binary_attribute", 1, 2, 12, fitness_fn,
            {"items_dict": ITEMS6, "capacity": CAP6, "noise_intensity": 1, "penalty": 10},
            "noisyvis.problems.constraints.knap_violation", {"items_dict": ITEMS6, "capacity": CAP6})


SETTINGS = {"comparison_mode": "deb", "re_evaluate_accepted_sol": False, "only_improving_perturbations": False,
            "include_start_nodes": False}


def test_sequential_and_parallel_aggregation_agree():
    seeds = range(1, 5)
    sequential = merged(*(lon_runner._run_single_noisy_colon_worker(s, *_real_args(), **SETTINGS) for s in seeds))
    parallel = lon_runner._new_noisy_colon_aggregate()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(lon_runner._run_single_noisy_colon_worker, s, *_real_args(), **SETTINGS)
                   for s in reversed(seeds)]
        for fut in concurrent.futures.as_completed(futures):
            lon_runner._merge_noisy_colon(parallel, fut.result())

    assert set(parallel["local_optima"]) == set(sequential["local_optima"]) and len(sequential["local_optima"]) > 1
    for key in ("edges", "edge_noisy_feas", "true_feas", "true_neigh_feas"):
        assert parallel[key] == sequential[key]
    for opt, stats in sequential["node_stats"].items():
        assert parallel["node_stats"][opt] == pytest.approx(stats)


@pytest.mark.parametrize("mode", ["fitness", "deb"])
def test_v1_aggregated_noisy_feasibility_equals_true_feasibility(monkeypatch, captured, mode):
    cfg = noisy_cfg(run={"num_runs": 3}, lon={"comparison_mode": mode},
                    problem={"fitness_fn": "eval_noisy_kp_v1_penalty"})
    cfg.problem.fitness_params.noise_intensity = 2
    lon_runner.run_colon_experiment(cfg)
    row = captured[-1].iloc[0]
    assert row["n_local_optima"] > 1
    assert row["noisy_feasibility"] == [float(f) for f in row["optima_feasibility"]]
    assert row["noisy_neighbour_feasibility"] == row["neighbour_feasibility"]

    # ...while the objective is noisy: some mean differs from the true penalised fitness
    items = resolve_colon_config(cfg).problem.fitness_params
    def true_fitness(bits):
        value = sum(items.items_dict[i][0] * b for i, b in enumerate(bits))
        weight = sum(items.items_dict[i][1] * b for i, b in enumerate(bits))
        return value - 10 * max(0, weight - items.capacity)
    assert any(abs(mean - true_fitness(opt)) > 1e-9
               for opt, mean in zip(row["local_optima"], row["mean_noisy_fitness"]))


def _harness_row(overrides):
    run = run_isolated("run_colon_parallel.py", "noisy_colon_knapsack", "none", overrides, keep_root=True)
    try:
        df = pd.read_pickle(Path(run.root) / "data" / "temp" / "lon_results.pkl")
        warehouse = pd.read_pickle(Path(run.root) / "data" / "warehouse" / "lon_results.pkl")
    finally:
        shutil.rmtree(run.root, ignore_errors=True)
    assert len(df) == 1 and len(warehouse) == 1
    return df.iloc[0]


def test_run_colon_parallel_end_to_end_sequential_and_parallel():
    sequential = _harness_row(["run.parallel=false"])
    parallel = _harness_row(["run.parallel=true", "run.num_workers=2"])
    for row in (sequential, parallel):
        assert row["colon_impl"] == "NoisyBinaryCoLON" and row["num_runs"] == 4
        for column in NODE_LIST_COLUMNS:
            assert len(row[column]) == row["n_local_optima"], column
        for column in NEW_EDGE_COLUMNS:
            assert set(row[column]) == set(row["edges"]), column
    assert set(parallel["local_optima"]) == set(sequential["local_optima"])
    assert parallel["edges"] == sequential["edges"]
    assert parallel["edge_noisy_feas_counts"] == sequential["edge_noisy_feas_counts"]
    for opt, stats in sequential["noisy_node_stats"].items():
        assert parallel["noisy_node_stats"][opt] == pytest.approx(stats)
