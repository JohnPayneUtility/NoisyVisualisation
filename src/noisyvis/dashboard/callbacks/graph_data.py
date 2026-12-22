"""STN/LON data-store callbacks: the selected LON PID, the LON and STN run data for the current
selection, and the processed STN series that feed the shared-graph plot."""

import pandas as pd
from dash import Input, Output, State

from ..instance import app
from ..data import df, df_LONs, LON_display_columns
from ..helpers import (NOISY_FEAS_COLUMNS, _filter_penalty, convert_to_split_edges_format, feas_source_options,
                       fitness_source_options, noisy_value_fitness,
                       noisy_feas_maps)
from ..layout.stores import LON_TABLE_SELECTED_PID_STORE
from ..mo_frames import DEFAULT_STN_POV, DEFAULT_STN_VIEW, row_view, stn_view_entries, stn_view_fronts


# Store PID from selected LON row so it is accessible from the initial layout
@app.callback(
    Output(LON_TABLE_SELECTED_PID_STORE, 'data'),
    Input("LON_table", "selected_rows"),
    State("LON_table", "data"),
    prevent_initial_call=True
)
def update_lon_table_selected_pid(selected_rows, lon_table_data):
    if selected_rows and lon_table_data:
        return lon_table_data[selected_rows[0]].get("PID")
    return None

# Filter LON dataframe by selected problem using table 1 selection
@app.callback(
    Output('LON_data', 'data'),
    Input("LON_table", "selected_rows"),
    State("LON_table", "data")
)
def update_lon_data(selected_rows, LON_table_data):
    if not selected_rows:
        blank_df = pd.DataFrame(columns=df_LONs.columns)
        return blank_df.to_dict('records')

    selected_data = [LON_table_data[i] for i in selected_rows]

    # columns needed for plotting; feasibility may be absent for regular LONs
    LON_plotting_cols = [
        'local_optima', 'fitness_values', 'edges',
        'optima_feasibility', 'neighbour_feasibility', 'visit_proportions',
    ] + list(NOISY_FEAS_COLUMNS) + ['mean_noisy_value']

    df_filtered = pd.DataFrame(selected_data)
    mask = pd.Series(True, index=df_LONs.index)
    for col in LON_display_columns:
        if col in df_filtered.columns:
            allowed = df_filtered[col].unique()
            if any(pd.isnull(allowed)):
                mask &= (df_LONs[col].isin(allowed) | df_LONs[col].isnull())
            else:
                mask &= df_LONs[col].isin(allowed)

    df_result = df_LONs[mask]
    # tolerate missing feasibility columns
    df_result = df_result.loc[:, [c for c in LON_plotting_cols if c in df_result.columns]]
    rows = df_result.to_dict('records')

    combined = {
        "local_optima": [],
        "fitness_values": [],
        "edges": {},
        # feasibility maps (string-keyed for JSON)
        "opt_feas_map": {},      # "1,0,1,..." -> 0/1
        "neigh_feas_map": {},    # "1,0,1,..." -> float in [0,1]
        "visit_prop_map": {},    # "1,0,1,..." -> float (visit_proportion)
    }

    def key_str_from_opt(opt):
        # opt is a list/tuple of bits
        return ",".join(str(int(x)) for x in opt)

    for row in rows:
        los = row.get("local_optima", [])
        fvs = row.get("fitness_values", [])
        feas_raw = row.get("optima_feasibility")
        feas_list = feas_raw if isinstance(feas_raw, list) else [0] * len(los)
        neigh_raw = row.get("neighbour_feasibility")
        neigh_list = neigh_raw if isinstance(neigh_raw, list) else [0.0] * len(los)
        vp_raw = row.get("visit_proportions")
        vp_list = vp_raw if isinstance(vp_raw, list) else [0.0] * len(los)

        combined["local_optima"].extend(los)
        combined["fitness_values"].extend(fvs)

        # merge edges (weights) — keep tuple internally then convert in split-format helper
        for (source, target), weight in row.get("edges", {}).items():
            source = tuple(source)
            target = tuple(target)
            combined["edges"][(source, target)] = combined["edges"].get((source, target), 0) + weight

        # fill feasibility and visit maps (string keys for JSON safety)
        for opt, feas, neigh, vp in zip(los, feas_list, neigh_list, vp_list):
            k = key_str_from_opt(opt)
            combined["opt_feas_map"].setdefault(k, int(feas))
            combined["neigh_feas_map"].setdefault(k, float(neigh))
            combined["visit_prop_map"].setdefault(k, float(vp))

    # your helper expects only core keys; convert & then attach the maps
    payload_for_split = {
        "local_optima": combined["local_optima"],
        "fitness_values": combined["fitness_values"],
        "edges": combined["edges"],
    }
    dict_result_SE = convert_to_split_edges_format(payload_for_split)

    # attach JSON-safe feasibility and visit maps
    dict_result_SE["opt_feas_map"] = combined["opt_feas_map"]
    dict_result_SE["neigh_feas_map"] = combined["neigh_feas_map"]
    dict_result_SE["visit_prop_map"] = combined["visit_prop_map"]

    # Noisy feasibility (NoisyBinaryCoLON rows): the stored aggregated columns, beside the true maps, only
    # when every row has them; the Feasibility source dropdown chooses between them in update_plot
    noisy_maps = noisy_feas_maps(rows)
    if noisy_maps is not None:
        dict_result_SE.update(noisy_maps)

    # Mean noisy value (NoisyBinaryCoLON rows): aligned with fitness_values, only when every row has it; the
    # Fitness source dropdown chooses between them in update_plot
    noisy_values = noisy_value_fitness(rows)
    if noisy_values is not None:
        dict_result_SE["noisy_value_fitness_values"] = noisy_values

    return dict_result_SE

@app.callback(
    Output('STN_data', 'data'),
    Input("table2", "selected_rows"),
    Input('penalty-filter-dropdown', 'value'),
    State("table2", "data")
)
def update_stn_data(selected_rows, penalty_value, table2_data):
    if not selected_rows:
        blank_df = pd.DataFrame(columns=df.columns)
        return blank_df.to_dict('records')

    # rows selected in table2 (deduped algorithm rows)
    selected_data = [table2_data[i] for i in selected_rows]
    df_selected = pd.DataFrame(selected_data)

    # Only filter by the identity keys for an algorithm series
    KEYS = ["PID", "fit_func", "algo_type", "algo_name", "noise", "experiment_name"]

    mask = pd.Series(True, index=df.index)
    for col in KEYS:
        # skip if missing for any reason
        if col not in df_selected.columns or col not in df.columns:
            continue
        col_vals = df_selected[col]
        has_nulls = col_vals.isna().any()
        allowed = col_vals.dropna().unique()
        if len(allowed) == 0 and has_nulls:
            mask &= df[col].isna()
        elif has_nulls:
            mask &= df[col].isin(allowed) | df[col].isna()
        else:
            mask &= df[col].isin(allowed)

    df_result = _filter_penalty(df[mask], penalty_value)

    print(
        f"[STN filter] selected_rows={selected_rows} -> matched_rows={len(df_result)}",
        flush=True
    )
    # Multi-objective records stay on the server: the browser store gets each row's metadata and its
    # row id (_row, the index of the server-side df), which process_STN_data resolves.
    return (df_result.drop(columns=['mo_record'], errors='ignore')
            .assign(_row=df_result.index).to_dict('records'))

@app.callback(
    [Output('STN_data_processed', 'data'),
     Output('STN_series_labels', 'data'),
     Output('noisy_fitnesses_data', 'data'),
     Output('STN_MO_data', 'data'),
     Output('STN_MO_series_labels', 'data')],
    [Input('STN_data', 'data'),
     Input('mo_plot_type', 'value'),
     Input('mo_stn_pov', 'value')],
)
def process_STN_data(stn_rows, mo_plot_type, mo_stn_pov, group_cols=['algo_name', 'noise']):
    print('Processing data...', flush=True)
    frame = pd.DataFrame(stn_rows)
    STN_data, STN_series, Noise_data = [], [], []
    MO_data, MO_series = [], []

    if frame.empty:
        return STN_data, STN_series, Noise_data, MO_data, MO_series

    # the multiobjective STN view and point of view (dashboard.mo_frames.STN_VIEWS)
    view_id, pov = mo_plot_type or DEFAULT_STN_VIEW, mo_stn_pov or DEFAULT_STN_POV

    grouped = frame.groupby(group_cols)
    
    required = {'rep_sols','rep_fits','rep_noisy_fits','sol_iterations','sol_transitions'}
    has_required = required.issubset(frame.columns)

    for group_key, group_df in grouped:
        runs = []

        for _, row in group_df.iterrows():
            if not has_required:
                continue
            if row['rep_sols'] is None:
                continue

            runs.append([
                row['rep_sols'],
                row['rep_fits'],
                row['rep_noisy_fits'],
                row['sol_iterations'],
                row['sol_transitions'],
                [],                                             # index 5: noisy_sol_variants removed
                row.get('rep_fitness_boxplot_stats', []),       # index 6: replaces noisy_variant_fitnesses
                row.get('rep_noisy_sols', []),
                row.get('rep_estimated_fits_whenadopted', []),
                row.get('rep_estimated_fits_whendiscarded', []),
                row.get('count_estimated_fits_whenadopted', []),
                row.get('count_estimated_fits_whendiscarded', []),
                row.get('sol_iterations_evals', []),      # index 12: evals-based iterations
                row.get('alternative_rep_sols', []),      # index 13: alt representation solutions
                row.get('alternative_rep_fits', []),      # index 14: alt representation fitnesses
            ])

        STN_data.append(runs)
        STN_series.append(group_key)

        # --- MO runs (view- and POV-dependent), built server-side from each row's mo_record ---
        mo_runs = []
        for _, row in group_df.iterrows():
            view = row_view(df, row['_row']) if '_row' in row and pd.notna(row['_row']) else None
            if view is None:
                continue
            mo_runs.append(stn_view_entries(view, view_id, pov))   # never empty: generation 0 is an item

        print(f'MO runs in series: {len(mo_runs)}', flush=True)
        MO_data.append(mo_runs)
        MO_series.append(group_key)
    print('Data processing complete', flush=True)
    return STN_data, STN_series, Noise_data, MO_data, MO_series


@app.callback(
    Output('mo_stn_pov', 'disabled'),
    Input('mo_plot_type', 'value'),
)
def toggle_mo_stn_pov(mo_plot_type):
    """The point of view only applies to a view that pairs two fronts."""
    return stn_view_fronts(mo_plot_type or DEFAULT_STN_VIEW)[1] is None


# Offer the Noisy feasibility source and the Mean noisy value fitness source only when the LON data carries them
@app.callback(
    Output('LON-feas-source', 'options'),
    Output('LON-feas-source', 'value'),
    Output('LON-fitness-source', 'options'),
    Output('LON-fitness-source', 'value'),
    Input('LON_data', 'data'),
    State('LON-feas-source', 'value'),
    State('LON-fitness-source', 'value'),
)
def toggle_lon_source_options(lon_data, current_feas_source, current_fitness_source):
    return (*feas_source_options(lon_data, current_feas_source),
            *fitness_source_options(lon_data, current_fitness_source))
