"""The Pareto tab's "Pareto Rank Layers (Multi)" plot type: several runs on one pair of objective axes.

    selection    mo_frames.rank_multi_runs / rank_multi_controls: the first available run by default, kept
                 selections, the first-run fallback, an explicit clear left empty
    ranks        each run ranked on its own (rank_layer_data of that run), never against the others
    budget       gen_at_budget / budget_steps: each run's latest generation-end state within a shared
                 evaluation budget; the budget positions hold every run's change points, first state and
                 final count; an exact budget is kept as typed
    figure       viz.plots.pareto.plot_rank_layers_multi: a palette, symbol and dash per run, shades by
                 absolute rank, one legend group per run
    compatible   rank_runs_compatibility: incompatible objective spaces are never overlaid

Small fixture runs (test_pareto_rank_layers.record_of) and constructed Lab cases; in-process, writes nothing.
The real Dash callback chain is test_pareto_rank_layers.test_chain_multi_runs_smoke.
"""

from __future__ import annotations

import pandas as pd
import pytest
from plotly.colors import sample_colorscale

from harness.mo_runs import A, B, C, Lab
from noisyvis.dashboard import mo_frames
from noisyvis.dashboard.mo_frames import (
    NO_SELECTION_MESSAGE,
    budget_steps,
    gen_at_budget,
    rank_layer_data,
    rank_multi_controls,
    rank_multi_runs,
    rank_multi_selection,
    rank_multi_trigger,
    rank_steps,
)
from noisyvis.tracking.logger import clear_active_logger, get_active_logger
from noisyvis.viz.plots.pareto import plot_rank_layers_multi
from noisyvis.viz.plots.pareto.rank_layers import (
    MULTI_LEGEND_RANKS,
    RUN_DASHES,
    RUN_PALETTES,
    RUN_SHADE_FLOOR,
    RUN_SYMBOLS,
    run_rank_color,
)
from test_pareto_rank_layers import record_of, version_1

SOURCES = ("population", "noisy_archive", "clean_archive")
META = {"noise": 1.0, "seed": 1, "fit_func": "noisy_mokp_v1", "PID": "f1_l-d_kp_10_269", "problem_name": "knapsack"}


@pytest.fixture(autouse=True)
def no_active_logger():
    clear_active_logger()
    yield
    assert get_active_logger() is None, "an active logger leaked out of the test"


def frame(records):
    """A server frame and its STN rows for (algo_name, record, metadata overrides) triples."""
    df = pd.DataFrame([{**META, "algo_name": name, **extra, "mo_record": record} for name, record, extra in records])
    rows = [{"algo_name": name, "noise": df.at[i, "noise"], "_row": i} for i, (name, _, _) in enumerate(records)]
    return df, rows


@pytest.fixture(scope="module")
def runs():
    """SEMO (1 evaluation per generation), NSGA-II (12 per generation, 40 generations), a short MoUMDA run
    that ends early, and a version-1 copy of the NSGA-II record, all on the same knapsack."""
    df, rows = frame([("SEMO", record_of("SEMO", "kp1", True), {}), ("NSGA2", record_of("NSGA2", "kp1", True), {}),
                      ("MoUMDA", record_of("MoUMDA", "kp1"), {"seed": 2}),
                      ("NSGA2-v1", version_1("NSGA2", "kp1", True), {"seed": 3})])
    return df, rows, {name: i for i, name in enumerate(("SEMO", "NSGA2", "MoUMDA", "NSGA2-v1"))}


def view(df, row):
    return mo_frames.row_view(df, row)


# ------------------------------------------------------------------------------ selection

def test_selection_defaults_to_the_first_run_keeps_valid_runs_and_stays_cleared(runs):
    df, rows, row = runs
    options = rank_multi_runs(df, rows)
    assert [o["value"] for o in options] == [o["value"] for o in mo_frames.rank_layer_runs(df, rows)]
    assert len({o["label"] for o in options}) == len(options)
    assert options[0]["label"] == "MoUMDA · noise 1.0 · seed 2 · noisy_mokp_v1 · f1_l-d_kp_10_269 (10)"
    assert options[2]["label"].endswith("(no population recorded)")
    first = options[0]["value"]
    assert rank_multi_controls(df, rows, None)["runs"] == [first]                      # the first run only
    picked = [row["SEMO"], row["NSGA2"]]
    assert rank_multi_controls(df, rows, picked, trigger="runs")["runs"] == picked
    fewer = [r for r in rows if r["_row"] != row["NSGA2"]]
    assert rank_multi_controls(df, fewer, picked, trigger="runs")["runs"] == [row["SEMO"]]   # still available
    none_left = [r for r in rows if r["_row"] == row["MoUMDA"]]
    assert rank_multi_controls(df, none_left, picked, trigger="runs")["runs"] == [row["MoUMDA"]]  # fallback
    cleared = rank_multi_controls(df, rows, [], trigger="runs")
    assert cleared["runs"] == [] and cleared["status"] == NO_SELECTION_MESSAGE and cleared["nav_disabled"]
    assert rank_multi_selection(df, rows, [])["unavailable"] == NO_SELECTION_MESSAGE
    one = rank_multi_selection(df, rows, [row["SEMO"]])
    assert [r["row"] for r in one["runs"]] == [row["SEMO"]] and one["runs"][0]["layers"]["points"]


# ------------------------------------------------------------------------------ independent ranks

@pytest.mark.parametrize("pool", SOURCES)
@pytest.mark.parametrize("combined", [False, True])
def test_each_run_is_ranked_on_its_own(runs, pool, combined):
    """In a multi-run selection, each run's layers are exactly its own rank_layer_data at its latest state
    within the budget (or combined), whatever else is selected."""
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2"], row["MoUMDA"]]
    for budget in (150, 400):
        for basis in ("noisy", "true"):
            selection = rank_multi_selection(df, rows, picked, basis, budget, None, pool, combined)
            for run in selection["runs"]:
                v = view(df, run["row"])
                gen = None if combined else gen_at_budget(v, budget)
                assert run["layers"] == rank_layer_data(v, gen, basis, None, pool, combined), (run["label"], budget)
                alone = rank_multi_selection(df, rows, [run["row"]], basis, budget, None, pool, combined)
                assert alone["runs"][0]["layers"] == run["layers"]


def test_a_dominated_run_keeps_its_own_ranks():
    """Run A's members keep their ranks among A even when run B dominates all of them."""
    def lab_record(points):
        lab = Lab()
        population = [lab.evaluate(bits, true, observed) for bits, true, observed in points]
        lab.observe(population)
        record = lab.log.finalise()
        clear_active_logger()
        return record
    weak = lab_record([(A, (100, 50), (100.0, 50.0)), (B, (90, 60), (90.0, 60.0))])
    strong = lab_record([(C, (500, 1), (500.0, 1.0))])
    df, rows = frame([("A", weak, {}), ("B", strong, {})])
    selection = rank_multi_selection(df, rows, [0, 1], "noisy", 10)
    a = next(run for run in selection["runs"] if run["row"] == 0)
    assert [(p["rank"], p["x"]) for p in a["layers"]["points"]] == [(0, 100.0), (1, 90.0)]


# ------------------------------------------------------------------------------ the evaluation budget

def test_each_run_shows_its_latest_state_within_the_budget(runs):
    """At-or-before, generation-end: below a run's first state it has not started; between states it shows
    the earlier one; at a state's count that state; beyond its final count its final state. No displayed
    member was evaluated after the budget."""
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2"], row["MoUMDA"]]
    views = [view(df, r) for r in picked]
    for budget in sorted({0, 1, 5, 11, 12, 13, 150, 437, 10 ** 6, *budget_steps(views, "population").tolist()}):
        selection = rank_multi_selection(df, rows, picked, "noisy", budget)
        assert selection["budget"] == min(budget, max(v.evals_through(v.n_generations - 1) for v in views))
        for run, v in zip(selection["runs"], views):
            within = [g for g in range(v.n_generations) if v.evals_through(g) <= budget]
            if not within:
                assert run["state"] == "not_started" and run["layers"] is None, (run["label"], budget)
                continue
            assert run["generation"] == max(within) and run["n_evals"] == v.evals_through(max(within))
            assert run["state"] == ("final" if max(within) == v.n_generations - 1 else "shown")
            shown = [e for p in run["layers"]["points"] for e in p["eval_ids"]]
            assert max(shown) < budget, (run["label"], budget)


def test_budget_positions_hold_every_change_point_first_state_and_final_count(runs):
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2"], row["MoUMDA"]]
    views = [view(df, r) for r in picked]
    for pool in SOURCES:
        expected = sorted({c for v in views for c in [v.evals_through(int(s)) for s in rank_steps(v, pool).starts]
                           + [v.evals_through(0), v.evals_through(v.n_generations - 1)]})
        assert budget_steps(views, pool).tolist() == expected, pool
    # a run whose last membership change comes before its final count still has its final count
    semo = views[0]
    assert semo.evals_through(int(rank_steps(semo, "population").starts[-1])) < semo.n_evals
    assert semo.n_evals in budget_steps(views, "population")
    final = max(v.n_evals for v in views)
    first = max(v.evals_through(0) for v in views)
    assert rank_multi_controls(df, rows, picked, trigger="last")["evals"] == final
    first_state = rank_multi_controls(df, rows, picked, trigger="first")
    assert first_state["evals"] == first and "not started" not in first_state["status"]


def test_an_exact_budget_is_kept_and_the_slider_follows(runs):
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2"], row["MoUMDA"]]
    steps = budget_steps([view(df, r) for r in picked], "population").tolist()
    i = next(i for i in range(len(steps) - 1) if steps[i + 1] - steps[i] > 1)
    between = steps[i] + 1
    typed = rank_multi_controls(df, rows, picked, step=0, evals=between, trigger="evals")
    assert (typed["evals"], typed["step"]) == (between, i)                   # kept, not snapped
    moved = rank_multi_controls(df, rows, picked, step=i + 1, evals=between, trigger="step")
    assert (moved["evals"], moved["step"]) == (steps[i + 1], i + 1)
    for invalid in (None, "", "abc"):
        c = rank_multi_controls(df, rows, picked, step=i, evals=invalid, trigger="evals")
        assert (c["evals"], c["step"]) == (steps[i], i), invalid
    assert rank_multi_controls(df, rows, picked, step=0, evals=10 ** 7, trigger="evals")["evals"] == steps[-1]
    below = rank_multi_controls(df, rows, picked, step=5, evals=0, trigger="evals")
    assert (below["evals"], below["step"]) == (0, 0)
    # a run-set or source change keeps the budget (clamped); combining hides the navigation and keeps it
    assert rank_multi_controls(df, rows, picked[:2], evals=between, trigger="runs")["evals"] == between
    combined = rank_multi_controls(df, rows, picked, step=i, evals=between, trigger="combine", combined=True)
    assert combined["evals"] == between and combined["nav_style"] == {"display": "none"}
    assert "combined across generations" in combined["status"]
    assert rank_multi_controls(df, rows, picked, evals=between, trigger="combine")["nav_style"] == {}
    assert rank_multi_trigger(["paretoMultiEvals.value", "paretoMultiStep.value"]) == "evals"
    assert rank_multi_trigger(["paretoMultiRuns.value", "paretoMultiLast.n_clicks"]) == "runs"


# ------------------------------------------------------------------------------ the shared rank filter

def test_the_shared_rank_filter_spans_every_run_and_never_reranks(runs):
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2"], row["MoUMDA"]]
    full = rank_multi_selection(df, rows, picked, "noisy", 300)
    counts = [run["layers"]["n_ranks"] for run in full["runs"]]
    controls = rank_multi_controls(df, rows, picked, "noisy", evals=300, trigger="evals")
    assert controls["rank_max"] == max(counts) - 1 and controls["rank_value"] == controls["rank_max"]
    for k in range(max(counts)):
        filtered = rank_multi_selection(df, rows, picked, "noisy", 300, k)
        for run, whole in zip(filtered["runs"], full["runs"]):
            assert run["layers"]["points"] == [p for p in whole["layers"]["points"] if p["rank"] <= k]
            assert run["layers"]["max_rank_shown"] == min(k, whole["layers"]["n_ranks"] - 1)
        colours = {(t.legendgroup, t.name.split(" (")[0]): t.marker.color for t in plot_rank_layers_multi(filtered).data
                   if t.name and t.name.startswith("Rank")}
        assert all(c == run_rank_color(int(g[3:]), int(n.split()[1])) for (g, n), c in colours.items())


# ------------------------------------------------------------------------------ colours and legend

def lightness(colour):
    r, g, b = (float(v) for v in colour[colour.index("(") + 1:-1].split(","))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_run_colours_shade_by_absolute_rank():
    """Rank 0 is a palette's darkest shade, each further rank lighter, and no rank lighter than the floor;
    a shade depends only on the slot and the rank."""
    for slot in range(8):
        palette = RUN_PALETTES[slot % len(RUN_PALETTES)]
        assert run_rank_color(slot, 0) == sample_colorscale(palette, [1.0])[0]
        shades = [lightness(run_rank_color(slot, r)) for r in (0, 1, 2, 3, 5, 10, 100, 10 ** 9)]
        assert shades == sorted(shades) and len(set(shades)) == len(shades)
        assert shades[-1] <= lightness(sample_colorscale(palette, [RUN_SHADE_FLOOR])[0]) + 1e-6
        assert run_rank_color(slot, 3) == run_rank_color(slot + len(RUN_PALETTES), 3)
    assert len({run_rank_color(slot, 2) for slot in range(len(RUN_PALETTES))}) == len(RUN_PALETTES)


def test_legend_groups_symbols_dashes_and_draw_order(runs):
    df, rows, row = runs
    picked = [row["NSGA2"], row["MoUMDA"], row["SEMO"]]
    selection = rank_multi_selection(df, rows, picked, "noisy", 300)
    fig = plot_rank_layers_multi(selection, staircase=True)
    markers = [t for t in fig.data if t.mode == "markers" and t.name.startswith("Rank")]
    for run in selection["runs"]:
        slot, n_ranks = run["slot"], run["layers"]["n_ranks"]
        mine = [t for t in markers if t.legendgroup == f"run{slot}"]
        assert sorted(int(t.name.split()[1]) for t in mine) == list(range(n_ranks))   # every rank drawn
        assert all(t.marker.symbol == RUN_SYMBOLS[slot] for t in mine)
        assert all(t.legendgrouptitle.text.startswith(run["label"] + " — ") for t in mine)
        assert all(t.showlegend == (int(t.name.split()[1]) < MULTI_LEGEND_RANKS) for t in mine)
        assert all(t.legendrank == 1000 * slot + int(t.name.split()[1]) for t in mine)
        assert sum(len(t.x) for t in mine) == len(run["layers"]["points"])
        assert all(t.line.dash == RUN_DASHES[slot] for t in fig.data if t.mode == "lines" and t.legendgroup == f"run{slot}")
    ranks = [int(t.name.split()[1]) for t in markers]
    zeros = [i for i, r in enumerate(ranks) if r == 0]
    assert zeros == list(range(len(ranks) - len(zeros), len(ranks)))                 # every rank 0 drawn last
    assert fig.layout.legend.groupclick == "toggleitem" and fig.layout.legend.traceorder == "grouped"
    assert fig.layout.title.text.startswith("Pareto rank layers — 3 runs compared (noisy objectives), current population, at most 300 evaluations")
    hover = markers[-1].text[0]
    assert hover.startswith("<b>") and "<b>Rank 0</b>" in hover


# ------------------------------------------------------------------------------ compatibility and v1

def test_incompatible_objective_spaces_are_refused(runs):
    df, rows, row = runs
    lab = Lab()
    lab.observe([lab.evaluate(A, (100, 50), (100.0, 50.0))])
    small = lab.log.finalise()
    clear_active_logger()
    mixed, mixed_rows = frame([("SEMO", record_of("SEMO", "kp1", True), {}), ("Lab", small, {}),
                               ("NSGA2", record_of("NSGA2", "kp1", True), {"fit_func": "noisy_mokp_violation_v1"}),
                               ("MoUMDA", record_of("MoUMDA", "kp1"), {"fit_func": "noisy_mokp_v2", "noise": 4.0}),
                               ("COCZ", record_of("SEMO", "cocz1"), {"fit_func": "noisyOnes_COCZ", "PID": "COCZ10",
                                                                     "problem_name": "COCZ"})])
    for picked, reason in (([0, 1], "problem size differs"), ([0, 2], "objective definition differs"),
                           ([0, 4], "objective directions differ")):
        message = rank_multi_selection(mixed, mixed_rows, picked)["unavailable"]
        assert message.startswith(f"Selected runs are not comparable: {reason} ("), message
        assert plot_rank_layers_multi(rank_multi_selection(mixed, mixed_rows, picked)).layout.title.text == message
        assert rank_multi_controls(mixed, mixed_rows, picked, trigger="runs")["status"] == message
    # another algorithm, noise intensity and noise model of the same family are comparable
    assert "runs" in rank_multi_selection(mixed, mixed_rows, [0, 3])


def test_version_1_runs_show_archives_and_explain_their_population(runs):
    df, rows, row = runs
    picked = [row["SEMO"], row["NSGA2-v1"]]
    population = rank_multi_selection(df, rows, picked, "noisy", 200, None, "population")
    semo, old = population["runs"]
    assert semo["layers"]["points"] and old["state"] == "unavailable" and old["layers"] is None
    assert "population not recorded" in rank_multi_controls(df, rows, picked, evals=200, trigger="evals")["status"]
    for pool in ("noisy_archive", "clean_archive"):
        for combined in (False, True):
            selection = rank_multi_selection(df, rows, picked, "true", 200, None, pool, combined)
            assert all(run["layers"]["points"] for run in selection["runs"]), (pool, combined)
    legend = plot_rank_layers_multi(population)
    assert any(t.name == "nothing shown" and "population not recorded" in t.legendgrouptitle.text for t in legend.data)
