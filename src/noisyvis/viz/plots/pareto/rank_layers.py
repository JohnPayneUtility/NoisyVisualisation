"""
Pareto rank layers plot.

This module draws one run's candidate pool (its population or a passive archive, at one generation or
combined across generations) in objective space, coloured by each member's non-dominated rank
(dashboard.mo_frames.rank_layer_data prepares the layers), and several runs' pools on one pair of axes,
each run ranked on its own and drawn in its own palette (dashboard.mo_frames.rank_multi_selection).
"""

import math

import plotly.graph_objects as go
from plotly.colors import sample_colorscale

from ..base import (
    DEFAULT_TEMPLATE,
    DEFAULT_MARKER_SIZE,
    create_empty_figure,
    front_line,
    generation_color,
)

# Rank 0 has its own colour, outside the colourscale of the other ranks
RANK0_COLOR = '#d62728'
RANK_COLORSCALE = 'Viridis'
RANK0_MARKER_SIZE = 11
MAX_MARKER_SIZE = 22
# With more ranks than this, only the first ones get legend entries and a colourbar shows the rest
LEGEND_MAX_RANKS = 10
# Identity lists in the hover are cut after this many ids (the counts stay exact)
HOVER_ID_LIMIT = 10

SPACE_LABELS = {'noisy': 'noisy y', 'true': 'true f(x)'}

# Several runs on one pair of axes: each run (by its slot, its place in the selection) has its own single-hue
# palette, marker symbol and staircase dash
RUN_PALETTES = ('Blues', 'Oranges', 'Greens', 'Purples', 'Reds', 'Greys')
RUN_SYMBOLS = ('circle', 'square', 'diamond', 'triangle-up', 'cross', 'x', 'star', 'hexagon')
RUN_DASHES = ('solid', 'dash', 'dot', 'dashdot')
# The lightest shade of a run's palette (0 is white on these scales, 1 the darkest)
RUN_SHADE_FLOOR = 0.3
RUN_RANK0_OUTLINE = '#222222'
# Each run lists its first ranks in the legend; every rank is still drawn
MULTI_LEGEND_RANKS = 5


def rank_color(rank, n_ranks):
    """The colour of a rank: rank 0's own colour, else ranks 1..n_ranks-1 along the colourscale (the
    midpoint when rank 1 is the only one). Fixed by the whole population's rank count, so showing fewer
    ranks never recolours one."""
    if rank == 0:
        return RANK0_COLOR
    return generation_color(rank, 1, max(n_ranks - 1, 1), RANK_COLORSCALE)


def run_rank_color(slot, rank):
    """A run's colour for a rank: its palette sampled by absolute rank, darkest for rank 0 and lighter for
    each further rank, never lighter than RUN_SHADE_FLOOR. It depends on nothing but the slot and the rank,
    so a rank keeps its shade whatever the budget, source, basis, filter or the run's number of ranks."""
    position = 1.0 - (1.0 - RUN_SHADE_FLOOR) * rank / (rank + 2)
    return sample_colorscale(RUN_PALETTES[slot % len(RUN_PALETTES)], [position])[0]


def _marker_size(rank, count):
    base = RANK0_MARKER_SIZE if rank == 0 else DEFAULT_MARKER_SIZE
    return min(base + 2 * math.sqrt(count - 1), MAX_MARKER_SIZE)


def _plural(n, noun):
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _number(value):
    return f"{float(value):.10g}"


def _vector(values):
    return "(" + ", ".join(_number(v) for v in values) + ")"


def _ids(ids):
    shown = ", ".join(str(i) for i in ids[:HOVER_ID_LIMIT])
    more = len(ids) - HOVER_ID_LIMIT
    return shown + (f" … and {more} more" if more > 0 else "")


def _hover(point, basis, pool='population'):
    """One point's hover text: its rank, both spaces' values, the other basis's ranks and its members (and,
    for an archive's members, when they entered it and how many remain in the final archive)."""
    other = 'true' if basis == 'noisy' else 'noisy'
    others = "; ".join(f"{_vector(v)} ×{n}" for v, n in point['other_values'])
    other_ranks = ", ".join(f"{r} ×{n}" for r, n in point['other_ranks'])
    labels = dict(SPACE_LABELS)
    if pool == 'clean_archive':  # a clean-archive genotype's y is that of its entry evaluation
        labels['noisy'] = f"{SPACE_LABELS['noisy']} (entry evaluation)"
    lines = [
        f"<b>Rank {point['rank']}</b> ({basis} objectives)",
        f"{labels[basis]}: {_vector((point['x'], point['y']))}",
        f"{labels[other]}: {others}",
        f"{other} ranks: {other_ranks}",
        f"×{_plural(point['count'], 'member')} · {_plural(len(set(point['eval_ids'])), 'evaluation')} · "
        f"{_plural(len(set(point['geno_ids'])), 'genotype')} · {_plural(len(set(point['obs_ids'])), 'observation')}",
        f"eval ids: {_ids(point['eval_ids'])}",
        f"genotype ids: {_ids(point['geno_ids'])}",
        f"observation ids: {_ids(point['obs_ids'])}",
    ]
    if 'entry_generations' in point:
        lines.append(f"entered the archive at gen: {_ids(sorted(set(point['entry_generations'])))}")
    if 'in_final' in point:
        lines.append(f"in the final archive: {point['in_final']} of {point['count']}")
    return "<br>".join(lines)


def _axis_range(extent):
    low, high = extent
    pad = (high - low) * 0.05 or 0.5
    return [low - pad, high + pad]


def _axis_titles(basis, weights):
    space = SPACE_LABELS[basis]
    return [f"Objective {i + 1} ({space}, {'maximised' if w > 0 else 'minimised'})" for i, w in enumerate(weights)]


def _ranks_of(points):
    """The points of each rank, in their order."""
    by_rank = {}
    for point in points:
        by_rank.setdefault(point['rank'], []).append(point)
    return by_rank


def _staircase_trace(points, weights, color, legendgroup, width=1, dash=None):
    """A rank's attainment staircase (front_line), beneath the markers and outside the legend and hover."""
    xs, ys, shape = front_line([(p['x'], p['y']) for p in points], weights, attainment=True)
    line = dict(color=color, width=width) if dash is None else dict(color=color, width=width, dash=dash)
    return go.Scatter(x=xs, y=ys, mode='lines', line=line, line_shape=shape, opacity=0.6, hoverinfo='skip',
                      showlegend=False, legendgroup=legendgroup)


def _rank_trace(points, name, legendgroup, legendrank, showlegend, marker, text, **extra):
    """One rank's markers, each point's hover from text."""
    return go.Scatter(
        x=[p['x'] for p in points], y=[p['y'] for p in points], mode='markers',
        name=name, legendgroup=legendgroup, legendrank=legendrank, showlegend=showlegend, marker=marker,
        text=text, hovertemplate='%{text}<extra></extra>', **extra)


def plot_rank_layers(layers, series_label=None, staircase=False, uirevision=None):
    """
    Plot a candidate pool's rank layers: one marker trace per shown rank, coloured by rank_color.

    Unlike the front plots, the data is one pool (a population or a passive archive, at one generation or
    combined across generations), not a run's front entries.

    Args:
        layers: dashboard.mo_frames.rank_layer_data (or {'unavailable': message})
        series_label: the run's label, for the title
        staircase: If True, also join each shown rank by its attainment staircase
        uirevision: kept zoom and legend state while it stays the same (e.g. the run and basis)

    Returns:
        go.Figure: Plotly figure with the rank layers
    """
    if 'unavailable' in layers:
        return create_empty_figure(layers['unavailable'])
    gen, basis = layers['generation'], layers['basis']
    pool, combined, source = layers.get('pool', 'population'), layers.get('combined', False), layers.get('pool_label')
    if not layers['points']:
        if combined:
            return create_empty_figure(f"The combined {source} is empty")
        return create_empty_figure(f"The {source or 'population'} at generation {gen} is empty")

    n_ranks, weights = layers['n_ranks'], layers['weights']
    by_rank = _ranks_of(layers['points'])

    fig = go.Figure()
    if staircase:
        for rank, points in sorted(by_rank.items(), reverse=True):
            if len(points) >= 2:
                fig.add_trace(_staircase_trace(points, weights, rank_color(rank, n_ranks), f"rank{rank}"))

    # highest rank first, so rank 0 is drawn last (on top); legendrank keeps the legend in rank order
    for rank, points in sorted(by_rank.items(), reverse=True):
        members = sum(p['count'] for p in points)
        fig.add_trace(_rank_trace(
            points, f"Rank {rank} ({_plural(members, 'member')})", f"rank{rank}", rank,
            n_ranks <= LEGEND_MAX_RANKS or rank < LEGEND_MAX_RANKS,
            dict(color=rank_color(rank, n_ranks), size=[_marker_size(rank, p['count']) for p in points],
                 opacity=1.0 if rank == 0 else 0.85, line=dict(color='white', width=1.0 if rank == 0 else 0.5)),
            [_hover(p, basis, pool) for p in points]))

    if n_ranks > LEGEND_MAX_RANKS:
        # a colourbar for ranks 1..n_ranks-1, on a trace with no points
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
            marker=dict(color=[1], colorscale=RANK_COLORSCALE, cmin=1, cmax=n_ranks - 1, showscale=True,
                        colorbar=dict(title='Rank', thickness=15, len=0.7))))

    axis_titles = _axis_titles(basis, weights)
    shown = f"{layers['n_shown']} of {layers['n_members']} members shown"
    ranks = f"ranks 0–{layers['max_rank_shown']} of {n_ranks}"
    if combined:
        final = f" · {layers['n_final']} in the final archive" if 'n_final' in layers else ""
        status = f"{shown} · {layers['n_genotypes']} genotypes{final} · {ranks}"
        scope = f", {source}, all generations combined"
    else:
        start, end = layers['step_range']
        unchanged = f"gen {start}" if start == end else f"gens {start}–{end}"
        what = 'population' if source is None else 'archive'
        status = f"Step {layers['step'] + 1} of {layers['n_steps']} · {what} unchanged over {unchanged} · {shown}"
        status += f" · {ranks}" if source is None else f" · {layers['n_genotypes']} genotypes · {ranks}"
        scope = f", Gen {gen}" if source is None else f", {source}, Gen {gen}"
    run = f" - {series_label}" if series_label else ""
    fig.update_layout(
        title=f"Pareto rank layers ({basis} objectives){run}{scope}<br><sup>{status}</sup>",
        xaxis_title=axis_titles[0],
        yaxis_title=axis_titles[1],
        xaxis=dict(range=_axis_range(layers['axis_extent'][0])),
        yaxis=dict(range=_axis_range(layers['axis_extent'][1])),
        template=DEFAULT_TEMPLATE,
        legend_title=f"Rank ({basis})",
        uirevision=uirevision,
        height=600,
    )
    return fig


def _run_state_text(run):
    """A run's state in a multi-run plot: what it shows at the budget, or why it shows nothing."""
    if run['state'] == 'unavailable':
        return f"population not recorded (mo_record version {run['version']})"
    if run['state'] == 'not_started':
        return f"not started (first state at {run['first_evals']:,} evals)"
    n_ranks = run['layers']['n_ranks']
    ranks = _plural(n_ranks, 'rank')
    if n_ranks > MULTI_LEGEND_RANKS:
        ranks += f" (ranks {MULTI_LEGEND_RANKS}–{n_ranks - 1} not listed)"
    if run['state'] == 'combined':
        return f"combined across generations, {ranks}"
    final = 'final state, ' if run['state'] == 'final' else ''
    return f"{final}gen {run['generation']} ({run['n_evals']:,} evals), {ranks}"


def plot_rank_layers_multi(selection, staircase=False, uirevision=None):
    """
    Plot several runs' rank layers on one pair of objective axes: each run ranked on its own (never against
    the others), in its own palette (by slot) shaded by absolute rank (run_rank_color), with its own marker
    symbol and staircase dash, and one legend group per run titled by the run and what it shows.

    Every run's ranks 1.. are drawn first, then every run's rank 0, so the runs' fronts are on top. Each run
    lists its first MULTI_LEGEND_RANKS ranks in the legend; clicking a rank toggles it and clicking a run's
    title toggles the run. A run without a state at the budget keeps a legend entry saying why.

    Args:
        selection: dashboard.mo_frames.rank_multi_selection (or {'unavailable': message})
        staircase: If True, also join each shown rank of each run by its attainment staircase
        uirevision: kept zoom and legend state while it stays the same

    Returns:
        go.Figure: Plotly figure with the runs' rank layers
    """
    if 'unavailable' in selection:
        return create_empty_figure(selection['unavailable'])
    runs, basis, pool, weights = selection['runs'], selection['basis'], selection['pool'], selection['weights']
    scope = ("all generations combined" if selection['combined']
             else f"at most {selection['budget']:,} evaluations")
    drawn = [run for run in runs if run['layers'] is not None and run['layers']['points']]
    if not drawn:
        return create_empty_figure(f"No selected run has a {selection['pool_label']} state with {scope}")

    titles = {run['slot']: f"{run['label']} — {_run_state_text(run)}" for run in runs}
    fig = go.Figure()
    if staircase:
        for run in drawn:
            slot = run['slot']
            for rank, points in sorted(_ranks_of(run['layers']['points']).items(), reverse=True):
                if len(points) >= 2:
                    fig.add_trace(_staircase_trace(points, weights, run_rank_color(slot, rank), f"run{slot}",
                                                   width=2 if rank == 0 else 1,
                                                   dash=RUN_DASHES[slot % len(RUN_DASHES)]))

    # every run's ranks 1.. (highest first), then every run's rank 0 on top; legendrank orders the legend
    # by run, then rank
    items = [(run, rank, points) for run in drawn for rank, points in _ranks_of(run['layers']['points']).items()]
    items.sort(key=lambda item: (item[1] == 0, -item[1], item[0]['slot']))
    for run, rank, points in items:
        slot = run['slot']
        members = sum(p['count'] for p in points)
        marker = dict(color=run_rank_color(slot, rank), symbol=RUN_SYMBOLS[slot % len(RUN_SYMBOLS)],
                      size=[_marker_size(rank, p['count']) for p in points], opacity=1.0 if rank == 0 else 0.8,
                      line=dict(color=RUN_RANK0_OUTLINE if rank == 0 else 'white', width=1.0 if rank == 0 else 0.5))
        fig.add_trace(_rank_trace(
            points, f"Rank {rank} ({_plural(members, 'member')})", f"run{slot}", 1000 * slot + rank,
            rank < MULTI_LEGEND_RANKS, marker,
            [f"<b>{run['label']}</b><br>" + _hover(p, basis, pool) for p in points],
            legendgrouptitle=dict(text=titles[slot])))
    for run in runs:
        if run in drawn:
            continue
        slot = run['slot']  # a legend entry for a run that shows nothing at the budget
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode='markers', name='nothing shown', legendgroup=f"run{slot}",
            legendrank=1000 * slot, legendgrouptitle=dict(text=titles[slot]), hoverinfo='skip',
            marker=dict(color=run_rank_color(slot, 0), symbol=RUN_SYMBOLS[slot % len(RUN_SYMBOLS)])))

    extents = [run['layers']['axis_extent'] for run in drawn]
    x_extent = [min(e[0][0] for e in extents), max(e[0][1] for e in extents)]
    y_extent = [min(e[1][0] for e in extents), max(e[1][1] for e in extents)]
    shown = max(run['layers']['max_rank_shown'] for run in drawn)
    axis_titles = _axis_titles(basis, weights)
    status = (f"ranks 0–{shown} shown, each run ranked on its own · "
              f"{len(drawn)} of {_plural(len(runs), 'run')} with points")
    fig.update_layout(
        title=(f"Pareto rank layers — {_plural(len(runs), 'run')} compared ({basis} objectives), "
               f"{selection['pool_label']}, {scope}<br><sup>{status}</sup>"),
        xaxis_title=axis_titles[0],
        yaxis_title=axis_titles[1],
        xaxis=dict(range=_axis_range(x_extent)),
        yaxis=dict(range=_axis_range(y_extent)),
        template=DEFAULT_TEMPLATE,
        legend=dict(traceorder='grouped', groupclick='toggleitem', title=dict(text=f"Runs and ranks ({basis})")),
        uirevision=uirevision,
        height=650,
    )
    return fig
