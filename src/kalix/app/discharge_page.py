"""Historical evaluation in browser memory and a separately saved all-data final fit."""

import json

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html, no_update

from kalix.analysis.discharge import MODEL_NAMES, DischargeResult, TreeFeatures
from kalix.app.data_jobs import DataJobs
from kalix.app.figures import discharge_model_figure, discharge_response_figure
from kalix.context import AppContext
from kalix.services import (
    discharge_model_summary,
    discharge_training_inputs,
    fit_final_discharge_model,
    train_discharge_model,
)

MODEL_EXPLANATIONS = {
    "persistence": "No training: estimate today's flow by keeping yesterday's measured flow.",
    "routing": (
        "A fitted formula combines yesterday's flow with delayed responses to rain and melt."
    ),
    "trees": (
        "Many small decision trees learn patterns in yesterday's flow, rain, melt and season."
    ),
    "trees_flow": (
        "The same tree method using only yesterday's flow and season, without rain or melt."
    ),
    "trees_selected": "The original trees with the extra inputs recorded in this evaluation.",
}
PERCENT_COLUMNS = (
    "Average error reduction vs. yesterday (%)",
    "Average error reduction vs. original (%)",
)


def _pack(result: DischargeResult) -> dict:
    """Split orientation avoids repeating column names on every historical day."""
    return {
        "metadata": result.metadata,
        **{
            name: json.loads(getattr(result, name).to_json(orient="split", date_format="iso"))
            for name in ("predictions", "metrics", "folds", "responses")
        },
    }


def _frame(payload: dict, name: str) -> pd.DataFrame:
    value = payload[name]
    frame = pd.DataFrame(value["data"], columns=value["columns"], index=value["index"])
    if name == "predictions":
        frame.index = pd.to_datetime(frame.index)
    return frame


def _table(frame: pd.DataFrame, *, descriptions=None, percent_columns=()):
    def display(value, column):
        if pd.isna(value):
            return "—"
        if column in percent_columns:
            return f"{value:+.1f}%"
        return f"{value:.3f}" if isinstance(value, float) else str(value)

    def cell(value, column):
        direction = ""
        if column in percent_columns and pd.notna(value):
            direction = "score-better" if value > 0 else "score-worse" if value < 0 else ""
        return html.Td(display(value, column), className=direction)

    return html.Div(
        className="table-wrap",
        children=html.Table(
            [
                html.Thead(
                    html.Tr(
                        [
                            html.Th(column, title=(descriptions or {}).get(column, ""))
                            for column in frame.columns
                        ]
                    )
                ),
                html.Tbody(
                    [
                        html.Tr(
                            [
                                cell(value, column)
                                for column, value in zip(frame.columns, row, strict=True)
                            ]
                        )
                        for row in frame.itertuples(index=False, name=None)
                    ]
                ),
            ]
        ),
    )


def model_guide():
    """Beginner-facing explanations; no data access or model fitting."""
    return html.Div(
        [
            html.H3("What is this model doing?"),
            html.P(
                "Discharge means river flow: how many cubic metres of water pass the gauge "
                "each second (m³/s). The catchment is the land area draining to this gauge. "
                "We learn from past examples to estimate a day's flow. "
                "Decision trees learn small if/then rules; boosted trees combine many of "
                "these rules, each helping correct earlier mistakes."
            ),
            html.P(
                "For example, yesterday's flow could be 80 m³/s after rising from 50, or "
                "after falling from 95. Extra discharge history lets the trees distinguish "
                "these situations using measurements from 2, 3 and 7 days ago."
            ),
            html.P(
                "Remaining snow (SWE, snow water equivalent) is the water stored in the "
                "snowpack, expressed as a water depth in mm, not a snow depth. We use "
                "yesterday's remaining snow estimated by our snowpack model. Melt is different: "
                "it is water released from snow during the day. "
                "Rain and melt are water inputs, not river flow; water takes time to reach "
                "the gauge."
            ),
            html.Details(
                [
                    html.Summary("Meet the models"),
                    html.Dl(
                        [
                            item
                            for model, label in MODEL_NAMES.items()
                            for item in (
                                html.Dt(html.Strong(label)),
                                html.Dd(MODEL_EXPLANATIONS[model]),
                            )
                        ]
                    ),
                ]
            ),
        ],
        className="discharge-guide",
    )


def _group_label(grouping, label):
    if grouping == "Year":
        year = int(label)
        return f"{year}–{year + 1}"
    if grouping == "Season":
        return {
            "DJF": "Winter (Dec–Feb)",
            "MAM": "Spring (Mar–May)",
            "JJA": "Summer (Jun–Aug)",
            "SON": "Autumn (Sep–Nov)",
        }.get(label, label)
    if grouping == "Flow":
        return f"{label} flow"
    return "All compared days"


def score_tables(metrics: pd.DataFrame, labels: dict):
    """Present the existing scores in ordinary units; percentages are display-only."""
    data = metrics.copy()
    data["group"] = [
        _group_label(grouping, label)
        for grouping, label in zip(data.grouping, data.group, strict=True)
    ]
    data["model"] = data.model.map(labels)
    main = data[["group", "model", "days", "mae", "rmse"]].rename(
        columns={
            "group": "Period / flow",
            "model": "Model",
            "days": "Compared days",
            "mae": "Average daily error (MAE) [m³/s]",
            "rmse": "Large-error score (RMSE) [m³/s]",
        }
    )
    main[PERCENT_COLUMNS[0]] = 100 * data.mae_skill
    main[PERCENT_COLUMNS[1]] = 100 * data.original_mae_skill
    main.loc[metrics.model.eq("persistence"), PERCENT_COLUMNS[0]] = None
    main.loc[metrics.model.eq("trees"), PERCENT_COLUMNS[1]] = None
    technical = data[["group", "model", "bias", "nse", "precipitation_affected_days"]].rename(
        columns={
            "group": "Period / flow",
            "model": "Model",
            "bias": "Average over/underestimate (bias) [m³/s]",
            "nse": "NSE",
            "precipitation_affected_days": "Days with zero-assumed precipitation in inputs",
        }
    )
    descriptions = {
        "Average daily error (MAE) [m³/s]": (
            "Average distance between the estimate and observed flow. Lower is better."
        ),
        "Large-error score (RMSE) [m³/s]": (
            "Gives large misses extra weight. Lower is better; this is not the maximum error."
        ),
        PERCENT_COLUMNS[0]: "Positive means less average error than keeping yesterday's flow.",
        PERCENT_COLUMNS[
            1
        ]: "Positive means less average error than the original trees in this run.",
    }
    return html.Div(
        [
            _table(main, descriptions=descriptions, percent_columns=PERCENT_COLUMNS),
            html.Details(
                [
                    html.Summary("More about these scores"),
                    html.Dl(
                        [
                            html.Dt("Average daily error (MAE)"),
                            html.Dd(
                                "If this is 1.2 m³/s, the estimate missed observed flow by "
                                "1.2 m³/s on average. Individual misses can be much larger."
                            ),
                            html.Dt("Large-error score (RMSE)"),
                            html.Dd(
                                "Penalizes large misses more than MAE. Compare both: a model "
                                "can improve typical errors while worsening large errors."
                            ),
                            html.Dt("Average error reduction (%)"),
                            html.Dd(
                                "+20% means one fifth less average error than the named "
                                "reference; −20% means one fifth more error. Zero means equal. "
                                "A dash means a self-comparison or an undefined percentage "
                                "(for example, when the reference made no error). "
                                "These percentages are not the chance of a correct prediction."
                            ),
                            html.Dt("Average over/underestimate (bias)"),
                            html.Dd(
                                "Positive means estimates tend to be too high; negative means "
                                "too low. Opposite errors can cancel, so near-zero bias "
                                "does not guarantee accuracy."
                            ),
                            html.Dt("NSE"),
                            html.Dd(
                                "An additional fit score: 1 is perfect; 0 matches always using "
                                "the observed mean flow in the displayed group; negative "
                                "is worse. This is not a comparison with yesterday's flow. "
                                "A high NSE alone does not establish a useful improvement."
                            ),
                        ]
                    ),
                    _table(technical),
                ]
            ),
        ],
        className="discharge-score-tables",
    )


def _error_change(value, reference):
    if reference == 0:
        return (
            "unchanged at zero"
            if value == 0
            else f"higher by {value:.3f} m³/s (the reference made no error)"
        )
    change = 100 * (1 - value / reference)
    if abs(change) < 0.05:
        return "effectively unchanged at the displayed precision"
    return f"{abs(change):.1f}% {'lower' if change > 0 else 'higher'}"


def result_takeaway(payload):
    """Describe only the recorded run, never infer separate feature contributions."""
    if not payload:
        return html.P(
            "Choose extra inputs and Run evaluation to see whether they help.",
            className="notice",
        )
    metrics = _frame(payload, "metrics")
    overall = metrics.loc[metrics.grouping.eq("Overall")].set_index("model")
    metadata = payload["metadata"]
    focus = "trees_selected" if "trees_selected" in overall.index else "trees"
    reference = "trees" if focus == "trees_selected" else "persistence"
    labels = {
        **MODEL_NAMES,
        "trees_selected": metadata.get("selected_tree_label", MODEL_NAMES["trees_selected"]),
    }
    features = metadata.get("tree_features", {})
    inputs = []
    if features.get("discharge_history"):
        inputs.append("measured flow 2, 3 and 7 days ago")
    if features.get("remaining_snow"):
        inputs.append("yesterday's remaining snow (SWE)")
    folds = _frame(payload, "folds")
    current, baseline = overall.loc[focus], overall.loc[reference]
    points = [
        html.P(
            f"{metadata['evaluation_scope']} · {len(folds)} tested years · "
            f"{int(current.days):,} compared days · "
            f"{folds.test_start.min()} – {folds.test_end.max()}. "
            "This is the overall takeaway; the chart year and score breakdown below "
            "do not change it.",
            className="hint",
        ),
        html.P(
            f"Extra inputs tested: {'; '.join(inputs)}."
            if inputs
            else "No extra inputs selected: this run compares the original models."
        ),
        html.P(
            f"{labels[focus]}: average daily error is "
            f"{_error_change(current.mae, baseline.mae)} compared with {labels[reference]} "
            f"({current.mae:.3f} vs. {baseline.mae:.3f} m³/s). "
            f"Its large-error score (RMSE) is "
            f"{_error_change(current.rmse, baseline.rmse)} "
            f"({current.rmse:.3f} vs. {baseline.rmse:.3f} m³/s)."
        ),
    ]
    best_mae = overall.index[overall.mae.eq(overall.mae.min())].tolist()
    best_rmse = overall.index[overall.rmse.eq(overall.rmse.min())].tolist()
    points.append(
        html.P(
            "Lowest average error: "
            + ", ".join(labels[model] for model in best_mae)
            + ". Lowest large-error score: "
            + ", ".join(labels[model] for model in best_rmse)
            + (
                ". The two scores favor different models; there is no single winner on both."
                if not set(best_mae) & set(best_rmse)
                else "."
            )
        )
    )
    yearly = metrics.loc[metrics.grouping.eq("Year")].pivot(
        index="group", columns="model", values="mae"
    )
    paired = yearly[[focus, reference]].dropna()
    if not paired.empty:
        wins = int((paired[focus] < paired[reference]).sum())
        points.append(
            html.P(
                f"Lower average error than {labels[reference]} in "
                f"{wins} of {len(paired)} tested years."
            )
        )
    low = metrics.loc[metrics.grouping.eq("Flow") & metrics.group.eq("Low")].set_index("model")
    if focus in low.index and "persistence" in low.index:
        if low.loc["persistence", "mae"] < low.loc[focus, "mae"]:
            points.append(
                html.P(
                    "At low flow, simply using yesterday's flow still had lower average error "
                    f"({low.loc['persistence', 'mae']:.3f} vs. "
                    f"{low.loc[focus, 'mae']:.3f} m³/s).",
                    className="notice",
                )
            )
    if len(inputs) > 1:
        points.append(
            html.P(
                "This run tests both extras together. To learn which one helps, rerun with "
                "just one checkbox enabled; this result alone cannot separate their effects.",
                className="hint",
            )
        )
    if current.precipitation_affected_days:
        points.append(
            html.P(
                f"{int(current.precipitation_affected_days)} compared days depend on missing "
                "precipitation assumed zero in the recent inputs; interpret them with care.",
                className="notice",
            )
        )
    return html.Div(points, className="discharge-takeaway")


def layout(context: AppContext) -> html.Div:
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
                    html.H3("1. Compare on unseen years"),
                    html.P(
                        "Compare selected-feature trees with the original trees, yesterday's "
                        "flow, and the existing routing and flow-only benchmarks.",
                        className="hint",
                    ),
                    html.Label("Test years", htmlFor="discharge-scope"),
                    dcc.Dropdown(
                        id="discharge-scope",
                        options=[
                            {"label": "Latest 5 years", "value": "latest5"},
                            {"label": "All eligible years", "value": "all"},
                        ],
                        value="latest5",
                        clearable=False,
                    ),
                    html.Label("Extra tree inputs", htmlFor="discharge-features"),
                    dcc.Checklist(
                        id="discharge-features",
                        options=[
                            {"label": "Extra discharge history", "value": "history"},
                            {"label": "Remaining snow (SWE)", "value": "swe"},
                        ],
                        value=["history", "swe"],
                    ),
                    html.P(
                        "History adds measured flow 2, 3 and 7 days ago; SWE adds yesterday's "
                        "remaining catchment snow. Toggle either or both, then Run evaluation. "
                        "All models in a run use the same eligible days.",
                        className="hint",
                    ),
                    html.Button(
                        "Run evaluation", id="discharge-train", className="primary", n_clicks=0
                    ),
                    html.P(
                        "Uses the current saved catchment snowpack and raw discharge. "
                        "A day is eligible when all needed inputs are available. "
                        "At least 600 eligible earlier training days and a complete "
                        "August–July test year are needed. Training may take a little time.",
                        className="hint",
                    ),
                    html.P(
                        "Each test year uses all eligible earlier training days. "
                        "Evaluation results stay in browser memory until reload. "
                        "Evaluation never overwrites the saved final model.",
                        className="hint",
                    ),
                    html.Label("Test year to view", htmlFor="discharge-year"),
                    dcc.Dropdown(id="discharge-year", options=[], clearable=False),
                    html.Label("Score breakdown", htmlFor="discharge-grouping"),
                    dcc.Dropdown(
                        id="discharge-grouping",
                        options=["Overall", "Year", "Season", "Flow"],
                        value="Overall",
                        clearable=False,
                    ),
                    html.Div(id="discharge-message", role="status"),
                    html.Hr(),
                    html.H3("2. Train and save your choice"),
                    html.Label("Model to save", htmlFor="discharge-final-model"),
                    dcc.Dropdown(
                        id="discharge-final-model",
                        options=[
                            {"label": MODEL_NAMES[key], "value": key}
                            for key in ("routing", "trees", "trees_selected")
                        ],
                        value="trees_selected",
                        clearable=False,
                    ),
                    html.Button(
                        "Fit on all available years",
                        id="discharge-fit-final",
                        className="primary",
                        n_clicks=0,
                    ),
                    html.P(
                        "Evaluate first, then choose a model. 'Fit' means learn from examples. "
                        "This final fit uses every eligible day, "
                        "including former test years and partial years, and replaces the "
                        "saved final model in DuckDB. Selected-feature trees use the last "
                        "evaluation's settings, not pending checkbox edits. "
                        "No forecast is generated.",
                        className="hint",
                    ),
                    html.Div(id="discharge-final-message", role="status"),
                ],
            ),
            html.Div(
                className="output",
                children=[
                    html.H2("Discharge Model"),
                    model_guide(),
                    dcc.Store(id="discharge-result", storage_type="memory"),
                    dcc.Store(id="discharge-final-event", storage_type="memory"),
                    html.Div(id="discharge-provenance", role="status"),
                    html.H3("Did the extra inputs help?"),
                    html.Div(
                        id="discharge-takeaway",
                        children=result_takeaway(None),
                        role="status",
                    ),
                    html.H3("Compare daily errors"),
                    html.P(
                        "Average daily error (MAE) is the average size of a miss, ignoring "
                        "whether it was too high or too low. The large-error score (RMSE) "
                        "gives big misses extra weight. Lower is better for both. "
                        "Positive error-reduction percentages mean improvement; negative "
                        "percentages mean worse. All models in this run are compared "
                        "on the same days.",
                        className="hint",
                    ),
                    html.Div(id="discharge-scores"),
                    html.H3("Observed and estimated river flow"),
                    html.P(
                        "One-day estimates using observed weather, not live forecasts: each "
                        "day receives yesterday's measured flow and today's historical rain "
                        "and melt. These scores do not establish multi-day forecast accuracy.",
                        className="notice",
                    ),
                    dcc.Loading(dcc.Graph(id="discharge-graph")),
                    html.P(
                        "Red open markers indicate missing precipitation assumed zero in "
                        "today's or the preceding 29 days' forcing. This flag does not "
                        "capture longer-lasting effects on modeled snow storage. Discharge "
                        "gaps are never filled; days without complete lag inputs are omitted.",
                        className="hint",
                    ),
                    html.Details(
                        [
                            html.Summary("Routing response (technical)"),
                            html.P(
                                "This chart belongs to the routing formula, not the boosted "
                                "trees. It shows the fitted response to 1 mm of rain or melt "
                                "over the following days. It is an association, not proof "
                                "of a physical travel time or a measured runoff fraction."
                            ),
                            dcc.Graph(id="discharge-response", responsive=True),
                            html.P(
                                "Routing fits nonnegative rain/melt weights over 0–29 days, "
                                "a nonnegative baseline, and a yesterday-flow coefficient "
                                "between 0 and 1. Curves include its persistence tail "
                                "(shown to 89 days); daily estimates use observed flow.",
                                className="hint",
                            ),
                        ]
                    ),
                    html.Details(
                        [
                            html.Summary("How testing works and where to be careful"),
                            html.P(
                                "Training means learning from past examples. A held-out year "
                                "is not used to train the model estimating that year. For "
                                "each August–July test year, the model learns from all "
                                "eligible earlier days. Scores compare estimates with "
                                "measurements from the unseen year. Later test years can "
                                "learn from earlier test years once those have become history."
                            ),
                            html.P(
                                "These recent years have already been inspected. Repeated "
                                "comparisons are exploratory, not fresh independent tests. "
                                "Changing snow settings to improve these scores also makes "
                                "them less independent. Use All eligible years for a broader "
                                "check, not as a guarantee of future performance."
                            ),
                            html.P(
                                "The upstream temperature preparation can use later "
                                "observations, and snow settings are not refitted inside "
                                "each test. Validation is conditional on those saved inputs. "
                                "Missing discharge is never filled; incomplete input days "
                                "are excluded. Low/medium/high flow groups use thresholds "
                                "from earlier training-flow values, not the test-year values."
                            ),
                            html.H4("Training dates, coverage and recorded settings"),
                            html.Div(id="discharge-folds"),
                            html.Pre(id="discharge-details", className="log"),
                        ]
                    ),
                    html.Hr(),
                    html.H3("Saved final model"),
                    html.P(
                        "This separate all-data fit is saved for later use. Its training "
                        "performance is not an independent accuracy score. Held-out scores "
                        "above always come from the earlier-years evaluation models.",
                        className="hint",
                    ),
                    html.Div(id="discharge-final-status", role="status"),
                ],
            ),
        ],
    )


def train(context: AppContext, scope="latest5", feature_choices=None):
    """Return new results only after successful training; preserve prior results on error."""
    try:
        if scope not in ("latest5", "all"):
            raise ValueError("Select Latest 5 years or All eligible years.")
        choices = set(feature_choices or [])
        if choices - {"history", "swe"}:
            raise ValueError("Select only extra discharge history and/or remaining snow.")
        tree_features = TreeFeatures(
            discharge_history="history" in choices, remaining_snow="swe" in choices
        )
        result = train_discharge_model(
            context,
            test_years=5 if scope == "latest5" else None,
            tree_features=tree_features,
        )
    except ValueError as error:
        return html.Div(str(error), className="error"), no_update, no_update, no_update
    years = result.folds.winter_start_year.astype(int).tolist()
    options = [{"label": f"{year}–{year + 1}", "value": year} for year in years]
    fallback = (
        f" Only {len(years)} of {result.metadata['test_year_limit']} requested eligible "
        "years are available."
        if result.metadata["fewer_years_than_requested"]
        else ""
    )
    return (
        html.Div(
            f"{result.metadata['evaluation_scope']}: evaluated {len(years)} held-out years "
            f"({len(result.predictions)} paired days).{fallback} "
            f"Tree configuration: {result.metadata['selected_tree_label']}.",
            className="notice",
        ),
        _pack(result),
        options,
        years[-1],
    )


def fit_final(context: AppContext, model, evaluation):
    """Explicitly save the all-data fit, without replacing the held-out results."""
    try:
        if not evaluation:
            raise ValueError("Run evaluation first, then select and fit the final model.")
        tree_features = TreeFeatures()
        if model == "trees_selected":
            tree_features = TreeFeatures(**evaluation["metadata"].get("tree_features", {}))
            if not tree_features.columns:
                raise ValueError(
                    "Selected-feature trees were not evaluated. Enable an extra input "
                    "and run evaluation first."
                )
        saved = fit_final_discharge_model(
            context,
            model,
            expected_input_hash=evaluation["metadata"]["input_hash"],
            tree_features=tree_features,
        )
    except ValueError as error:
        return html.Div(str(error), className="error"), no_update
    return (
        html.Div(
            f"Saved {saved['model_label']} fitted on {saved['train_days']} eligible days "
            f"({saved['train_start']} – {saved['train_end']}). Held-out scores are unchanged.",
            className="notice",
        ),
        saved["fitted_at"],
    )


def update_results(payload, year, grouping="Overall"):
    """Browse cached held-out results without fitting or store reads."""
    if not payload:
        empty = pd.DataFrame()
        return (
            discharge_model_figure(empty, None),
            discharge_response_figure(empty, None),
            "Run evaluation to compare models.",
            "",
            "",
            result_takeaway(None),
        )
    metrics = _frame(payload, "metrics")
    metrics = metrics.loc[metrics.grouping.eq(grouping)]
    labels = {
        **MODEL_NAMES,
        "trees_selected": payload["metadata"].get(
            "selected_tree_label", MODEL_NAMES["trees_selected"]
        ),
    }
    return (
        discharge_model_figure(
            _frame(payload, "predictions"),
            year,
            selected_tree_label=labels["trees_selected"],
        ),
        discharge_response_figure(_frame(payload, "responses"), year),
        score_tables(metrics, labels),
        _table(_frame(payload, "folds")),
        json.dumps(payload["metadata"], indent=2),
        result_takeaway(payload),
    )


def result_status(context: AppContext, payload):
    if not payload:
        return html.Div("No evaluation run in this browser session.", className="notice")
    try:
        _, current = discharge_training_inputs(context)
    except ValueError as error:
        return html.Div(f"Results are stale: {error}", className="error")
    saved = payload["metadata"]
    if saved["input_hash"] != current["input_hash"]:
        return html.Div(
            "Inputs changed. Displayed results are stale; run evaluation again to update them.",
            className="error",
        )
    return html.Div(
        f"{saved['evaluation_scope']}: {len(saved['evaluated_years'])} held-out years "
        f"({len(saved['available_test_years'])} eligible) · evaluated {saved['trained_at']} · "
        f"{saved['start']} – {saved['end']} · "
        f"{saved['eligible_days']} eligible / {saved['input_days']} input days; "
        f"{saved['excluded_input_days']} excluded · {saved['selected_tree_label']}. "
        "Charts show held-out estimates only.",
        className="notice",
    )


def final_model_status(context: AppContext):
    info = discharge_model_summary(context)
    if info is None:
        return html.Div(
            "No final model saved. Evaluate, choose a model, then fit on all available years.",
            className="notice",
        )
    saved = info["metadata"]
    return html.Div(
        [
            html.P(
                f"{'Stale' if info['stale'] else 'Current'} · "
                f"{saved.get('model_label', MODEL_NAMES.get(saved['model'], saved['model']))} · "
                f"fitted {saved['fitted_at']} · "
                f"{saved['train_start']} – {saved['train_end']} · "
                f"{saved['train_days']} eligible days; {saved['excluded_input_days']} excluded."
            ),
            html.P(info["reason"]) if info["stale"] else None,
            html.Details(
                [html.Summary("Saved model provenance"), html.Pre(json.dumps(saved, indent=2))]
            ),
        ],
        className="error" if info["stale"] else "notice",
    )


def register(app: Dash, context: AppContext, jobs: DataJobs) -> None:
    @app.callback(
        Output("discharge-message", "children"),
        Output("discharge-result", "data"),
        Output("discharge-year", "options"),
        Output("discharge-year", "value"),
        Input("discharge-train", "n_clicks"),
        State("discharge-scope", "value"),
        State("discharge-features", "value"),
        prevent_initial_call=True,
        running=[(Output("discharge-train", "disabled"), True, False)],
    )
    def _train(_clicks, scope, feature_choices):
        with jobs.reserve("discharge", "Evaluate discharge models") as reserved:
            if not reserved:
                return (
                    html.Div("Another data job is running. Please wait.", className="notice"),
                    no_update,
                    no_update,
                    no_update,
                )
            return train(context, scope, feature_choices)

    @app.callback(
        Output("discharge-final-message", "children"),
        Output("discharge-final-event", "data"),
        Input("discharge-fit-final", "n_clicks"),
        State("discharge-final-model", "value"),
        State("discharge-result", "data"),
        prevent_initial_call=True,
        running=[(Output("discharge-fit-final", "disabled"), True, False)],
    )
    def _fit(_clicks, model, evaluation):
        with jobs.reserve("discharge", "Fit final discharge model") as reserved:
            if not reserved:
                return (
                    html.Div("Another data job is running. Please wait.", className="notice"),
                    no_update,
                )
            return fit_final(context, model, evaluation)

    @app.callback(
        Output("discharge-graph", "figure"),
        Output("discharge-response", "figure"),
        Output("discharge-scores", "children"),
        Output("discharge-folds", "children"),
        Output("discharge-details", "children"),
        Output("discharge-takeaway", "children"),
        Input("discharge-result", "data"),
        Input("discharge-year", "value"),
        Input("discharge-grouping", "value"),
    )
    def _results(payload, year, grouping):
        return update_results(payload, year, grouping)

    @app.callback(
        Output("discharge-provenance", "children"),
        Input("discharge-result", "data"),
        Input("data-refresh", "data"),
        Input("snow-run-status", "children"),
    )
    def _status(payload, _revision, _snow):
        return result_status(context, payload)

    @app.callback(
        Output("discharge-final-status", "children"),
        Input("discharge-final-event", "data"),
        Input("data-refresh", "data"),
        Input("snow-run-status", "children"),
    )
    def _final_status(_event, _revision, _snow):
        return final_model_status(context)
