"""The Pareto-front tab: one figure, dispatched through the Pareto plot registry, and the controls of the
Pareto Rank Layers plot type."""

import plotly.graph_objects as go
from dash import Input, Output, State, ctx, no_update

from ..instance import app
from ..data import df
from ..mo_frames import (
    DEFAULT_RANK_POOL,
    PARETO_NOISY_PAIRS,
    RANK_LAYERS_MULTI_PLOT,
    RANK_LAYERS_PLOT,
    pareto_front_entries,
    pareto_pair_entries,
    pareto_runs,
    rank_layer_controls,
    rank_layer_selection,
    rank_layer_trigger,
    rank_multi_controls,
    rank_multi_selection,
    rank_multi_trigger,
)
from ...problems.instances import get_knapsack_problem_stats
from ...viz.plots import get_pareto_plot
from ...viz.plots.base import FRONT_KEYS, UNSUPPORTED_METRIC_TITLE, create_empty_figure, selected_front

# Plots that draw fronts in objective space: they follow the front type and the attainment option
FRONT_PLOTS = ('Basic', 'Subplots', 'SubplotsMulti', 'SubplotsHighlight', 'paretoAnimation')
# Plots that accept gridlines= (the "Show invalid solution gridlines" option)
GRIDLINE_PLOTS = ('Basic',)


def knapsack_gridlines(pid):
    """
    The (x, y) invalid-solution gridlines for the selected problem: for a knapsack PID, the sum of its item
    values (objective 1 can never exceed it) and zero weight (objective 2 can never go below it); None when
    the PID's problem is not 'knapsack'.
    """
    if not pid or not isinstance(pid, str):  # the PID store starts as []
        return None
    if 'PID' not in df.columns or 'problem_name' not in df.columns:
        return None
    if 'knapsack' not in set(df.loc[df['PID'] == pid, 'problem_name']):
        return None
    stats = get_knapsack_problem_stats(pid)
    return None if stats is None else (stats['sum_values'], 0.0)


@app.callback(
    Output("plotParetoFront", "figure"),
    [Input('STN_data', 'data'),
     Input('paretoFrontPlotType', 'value'),
     Input('IndVsDist_IndType', 'value'),
     Input('IndVsDist_DistType', 'value'),
     Input('paretoPlotNumRuns', 'value'),
     Input('paretoPlotWindowSize', 'value'),
     Input('paretoAttainmentSurface', 'value'),
     Input('paretoInvalidGridlines', 'value'),
     Input('PID', 'data'),
     Input('paretoRankRun', 'value'),
     Input('paretoRankBasis', 'value'),
     Input('paretoRankGeneration', 'value'),
     Input('paretoRankMax', 'value'),
     Input('paretoRankStaircase', 'value'),
     Input('paretoRankSource', 'value'),
     Input('paretoRankCombine', 'value'),
     Input('paretoMultiRuns', 'value'),
     Input('paretoMultiBasis', 'value'),
     Input('paretoMultiSource', 'value'),
     Input('paretoMultiCombine', 'value'),
     Input('paretoMultiEvals', 'value'),
     Input('paretoMultiMax', 'value'),
     Input('paretoMultiStaircase', 'value')],
)
def updateParetoPlot(stn_rows, paretoFrontPlotType, IndVsDist_IndType, IndVsDist_DistType, nruns, windowSize,
                     attainment, invalid_gridlines=None, pid=None, rank_run=None, rank_basis=None,
                     rank_generation=None, rank_max=None, rank_staircase=None, rank_source=None,
                     rank_combine=None, multi_runs=None, multi_basis=None, multi_source=None, multi_combine=None,
                     multi_evals=None, multi_max=None, multi_staircase=None):
    """
    Update the Pareto front plot based on the selected plot type.
    Uses the plotting registry for dynamic dispatch.

    The fronts are built server-side from the selected rows (STN_data): the "Noisy (A vs B)" plot types
    draw their own two fronts (mo_frames.PARETO_NOISY_PAIRS); every other type draws or measures the front
    type selected in IndVsDist_IndType. The GRIDLINE_PLOTS also draw the selected problem's invalid-solution
    gridlines (knapsack_gridlines) when that option is ticked. Pareto Rank Layers draws the selected run's
    data source (its population or a passive archive) at the exact generation or combined across
    generations, under the rank basis, up to the highest rank shown (mo_frames.rank_layer_selection); it
    reads only its own controls. Pareto Rank Layers (Multi) draws the selected runs together, each ranked on
    its own at its latest state within the shared evaluation budget (mo_frames.rank_multi_selection), from
    its own controls.
    """
    plot_func = get_pareto_plot(paretoFrontPlotType)
    if plot_func is None:
        return go.Figure()

    if paretoFrontPlotType == 'RankLayers':
        combined = bool(rank_combine)
        layers, run_label = rank_layer_selection(df, stn_rows, rank_run, rank_basis, rank_generation, rank_max,
                                                 rank_source, combined)
        revision = f"{rank_run}-{layers.get('basis')}"
        if (rank_source or 'population') != 'population' or combined:  # the population keeps its revision
            revision += f"-{rank_source}-{combined}"
        return plot_func(layers, run_label, staircase=bool(rank_staircase), uirevision=revision)

    if paretoFrontPlotType == 'RankLayersMulti':
        selection = rank_multi_selection(df, stn_rows, multi_runs, multi_basis, multi_evals, multi_max,
                                         multi_source, bool(multi_combine))
        return plot_func(selection, staircase=bool(multi_staircase),
                         uirevision=f"multi-{multi_basis}-{multi_source}-{bool(multi_combine)}")

    attainment = bool(attainment)
    if paretoFrontPlotType in PARETO_NOISY_PAIRS:
        front_a, front_b = PARETO_NOISY_PAIRS[paretoFrontPlotType]
        frontdata, series_labels = pareto_runs(df, stn_rows, lambda view: pareto_pair_entries(view, front_a, front_b))
        return plot_func(frontdata, series_labels, labels=(FRONT_KEYS[front_a][3], FRONT_KEYS[front_b][3]))

    front = selected_front(IndVsDist_IndType)
    if front is None:
        return create_empty_figure(UNSUPPORTED_METRIC_TITLE)
    frontdata, series_labels = pareto_runs(df, stn_rows, lambda view: pareto_front_entries(view, front))

    # Only the plots that accept it receive gridlines=
    extra = {}
    if paretoFrontPlotType in GRIDLINE_PLOTS and invalid_gridlines:
        extra['gridlines'] = knapsack_gridlines(pid)

    # Handle plot-specific arguments
    if paretoFrontPlotType == 'SubplotsMulti':
        fig = plot_func(frontdata, series_labels, nruns=nruns, IndVsDist_IndType=front, attainment=attainment,
                        **extra)
    elif paretoFrontPlotType in FRONT_PLOTS:
        fig = plot_func(frontdata, series_labels, IndVsDist_IndType=front, attainment=attainment, **extra)
    elif paretoFrontPlotType in ('IndVsDist', 'IGDVsDist'):
        fig = plot_func(frontdata, series_labels, distance_method=IndVsDist_DistType, nruns=nruns,
                        IndVsDist_IndType=front)
    elif paretoFrontPlotType == 'MoveCorr':
        fig = plot_func(frontdata, series_labels, IndVsDist_IndType=front, window=windowSize)
    else:
        # PPM, Hist, Scatter: the front type only
        fig = plot_func(frontdata, series_labels, IndVsDist_IndType=front)
    return fig


@app.callback(
    [Output('paretoFrontOptions', 'style'),
     Output('paretoRankLayerOptions', 'style'),
     Output('paretoMultiOptions', 'style')],
    Input('paretoFrontPlotType', 'value'),
)
def toggle_pareto_plot_options(paretoFrontPlotType):
    """Pareto Rank Layers and Pareto Rank Layers (Multi) each show their own controls instead of the front
    plots' ones; every other type is unchanged."""
    hidden = {'display': 'none'}
    if paretoFrontPlotType == RANK_LAYERS_PLOT:
        return hidden, {}, hidden
    if paretoFrontPlotType == RANK_LAYERS_MULTI_PLOT:
        return hidden, hidden, {}
    return {}, hidden, hidden


# The rank-layer control props update_rank_layer_controls sets, and their rank_layer_controls keys
RANK_CONTROL_OUTPUTS = (
    ('paretoRankRun', 'options', 'run_options'), ('paretoRankRun', 'value', 'run'),
    ('paretoRankStep', 'max', 'step_max'), ('paretoRankStep', 'marks', 'step_marks'),
    ('paretoRankStep', 'value', 'step'), ('paretoRankStep', 'disabled', 'nav_disabled'),
    ('paretoRankGeneration', 'max', 'gen_max'), ('paretoRankGeneration', 'value', 'gen'),
    ('paretoRankGeneration', 'disabled', 'nav_disabled'), ('paretoRankStepLabel', 'children', 'status'),
    ('paretoRankMax', 'max', 'rank_max'), ('paretoRankMax', 'marks', 'rank_marks'),
    ('paretoRankMax', 'value', 'rank_value'), ('paretoRankMax', 'disabled', 'rank_disabled'),
    ('paretoRankNavigation', 'style', 'nav_style'),
)


@app.callback(
    [Output('paretoRankRun', 'options'),
     Output('paretoRankRun', 'value'),
     Output('paretoRankStep', 'max'),
     Output('paretoRankStep', 'marks'),
     Output('paretoRankStep', 'value'),
     Output('paretoRankStep', 'disabled'),
     Output('paretoRankGeneration', 'max'),
     Output('paretoRankGeneration', 'value'),
     Output('paretoRankGeneration', 'disabled'),
     Output('paretoRankStepLabel', 'children'),
     Output('paretoRankMax', 'max'),
     Output('paretoRankMax', 'marks'),
     Output('paretoRankMax', 'value'),
     Output('paretoRankMax', 'disabled'),
     Output('paretoRankNavigation', 'style')],
    [Input('STN_data', 'data'),
     Input('paretoRankRun', 'value'),
     Input('paretoRankBasis', 'value'),
     Input('paretoRankStep', 'value'),
     Input('paretoRankGeneration', 'value'),
     Input('paretoRankFirst', 'n_clicks'),
     Input('paretoRankLast', 'n_clicks'),
     Input('paretoRankSource', 'value'),
     Input('paretoRankCombine', 'value')],
    [State('paretoRankMax', 'value'),
     State('paretoRankMax', 'max')],
)
def update_rank_layer_controls(stn_rows, rank_run, rank_basis, rank_step, rank_generation, _first, _last,
                               rank_source, rank_combine, rank_max_value, rank_max):
    """
    Keep the rank-layer controls in step with the selected rows and with each other (one circular callback:
    the run, step and generation are both its inputs and its outputs). The changed inputs pick the trigger
    (mo_frames.rank_layer_trigger, by priority), and mo_frames.rank_layer_controls the new values for the
    data source, combined across generations or not; a prop whose value does not change is not sent (so the
    generation hidden while combined is the one shown again).
    """
    state = rank_layer_controls(df, stn_rows, rank_run, rank_basis, rank_step, rank_generation,
                                rank_layer_trigger(ctx.triggered_prop_ids), rank_max_value, rank_max,
                                rank_source or DEFAULT_RANK_POOL, bool(rank_combine))
    current = {('paretoRankRun', 'value'): rank_run, ('paretoRankStep', 'value'): rank_step,
               ('paretoRankGeneration', 'value'): rank_generation}
    return tuple(no_update if (component, prop) in current and current[(component, prop)] == state[key]
                 else state[key] for component, prop, key in RANK_CONTROL_OUTPUTS)


# The multi-run rank-layer control props update_rank_multi_controls sets, and their rank_multi_controls keys
RANK_MULTI_CONTROL_OUTPUTS = (
    ('paretoMultiRuns', 'options', 'run_options'), ('paretoMultiRuns', 'value', 'runs'),
    ('paretoMultiStep', 'max', 'step_max'), ('paretoMultiStep', 'marks', 'step_marks'),
    ('paretoMultiStep', 'value', 'step'), ('paretoMultiStep', 'disabled', 'nav_disabled'),
    ('paretoMultiEvals', 'value', 'evals'), ('paretoMultiEvals', 'max', 'evals_max'),
    ('paretoMultiEvals', 'disabled', 'nav_disabled'), ('paretoMultiStatus', 'children', 'status'),
    ('paretoMultiMax', 'max', 'rank_max'), ('paretoMultiMax', 'marks', 'rank_marks'),
    ('paretoMultiMax', 'value', 'rank_value'), ('paretoMultiMax', 'disabled', 'rank_disabled'),
    ('paretoMultiNavigation', 'style', 'nav_style'),
)


@app.callback(
    [Output('paretoMultiRuns', 'options'),
     Output('paretoMultiRuns', 'value'),
     Output('paretoMultiStep', 'max'),
     Output('paretoMultiStep', 'marks'),
     Output('paretoMultiStep', 'value'),
     Output('paretoMultiStep', 'disabled'),
     Output('paretoMultiEvals', 'value'),
     Output('paretoMultiEvals', 'max'),
     Output('paretoMultiEvals', 'disabled'),
     Output('paretoMultiStatus', 'children'),
     Output('paretoMultiMax', 'max'),
     Output('paretoMultiMax', 'marks'),
     Output('paretoMultiMax', 'value'),
     Output('paretoMultiMax', 'disabled'),
     Output('paretoMultiNavigation', 'style')],
    [Input('STN_data', 'data'),
     Input('paretoMultiRuns', 'value'),
     Input('paretoMultiBasis', 'value'),
     Input('paretoMultiStep', 'value'),
     Input('paretoMultiEvals', 'value'),
     Input('paretoMultiFirst', 'n_clicks'),
     Input('paretoMultiLast', 'n_clicks'),
     Input('paretoMultiSource', 'value'),
     Input('paretoMultiCombine', 'value')],
    [State('paretoMultiMax', 'value'),
     State('paretoMultiMax', 'max')],
)
def update_rank_multi_controls(stn_rows, multi_runs, multi_basis, multi_step, multi_evals, _first, _last,
                               multi_source, multi_combine, multi_max_value, multi_max):
    """
    Keep the multi-run rank-layer controls in step with the selected rows and with each other (one circular
    callback: the runs, budget slider and budget box are both its inputs and its outputs). The changed inputs
    pick the trigger (mo_frames.rank_multi_trigger, by priority), and mo_frames.rank_multi_controls the new
    values; a prop whose value does not change is not sent (so a typed budget stays as typed, and the budget
    hidden while combined is the one shown again).
    """
    state = rank_multi_controls(df, stn_rows, multi_runs, multi_basis, multi_step, multi_evals,
                                rank_multi_trigger(ctx.triggered_prop_ids), multi_max_value, multi_max,
                                multi_source or DEFAULT_RANK_POOL, bool(multi_combine))
    current = {('paretoMultiRuns', 'value'): multi_runs, ('paretoMultiStep', 'value'): multi_step,
               ('paretoMultiEvals', 'value'): multi_evals}
    return tuple(no_update if (component, prop) in current and current[(component, prop)] == state[key]
                 else state[key] for component, prop, key in RANK_MULTI_CONTROL_OUTPUTS)
