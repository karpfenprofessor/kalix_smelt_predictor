"""Dash application factory. Pages only use services, analysis, and store reads."""

from __future__ import annotations

from dash import Dash, dcc, html

from kalix.app import (
    data_page,
    discharge_page,
    forecast_page,
    models_page,
    prep_page,
    refresh,
    snow_page,
    viewer,
)
from kalix.app.data_jobs import DataJobs
from kalix.context import AppContext

CSS = """
:root { --fg:#1d2330; --muted:#5b6475; --line:#dde2ea; --accent:#2a6fdb; --bg:#f6f8fb; }
body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--fg);
       background:var(--bg); }
header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
         gap:12px 24px; padding:14px 24px; background:#fff; border-bottom:1px solid var(--line); }
header h1 { font-size:20px; margin:0; }
header p { margin:2px 0 0; color:var(--muted); font-size:13px; }
.header-refresh { display:flex; align-items:center; gap:8px; max-width:100%; margin-left:auto; }
.header-refresh > button { flex:none; }
.header-refresh > button:disabled { opacity:.55; cursor:not-allowed; }
.header-refresh .step-tracker { gap:4px; min-width:0; }
.header-refresh .step-tracker li { flex:none; align-items:center; gap:4px; padding:4px 6px; }
.header-refresh .step-pending, .header-refresh .step-skipped { color:var(--muted); }
.visually-hidden { position:absolute; width:1px; height:1px; padding:0; margin:-1px;
                   overflow:hidden; clip-path:inset(50%); white-space:nowrap; border:0; }
.page { display:grid; grid-template-columns: 320px 1fr; gap:20px; padding:20px 24px; }
.page.single { display:block; }
.subtabs .tab { font-size:14px; }
.map-wrap { display:flex; flex-direction:column; }
.map-canvas { position:relative; display:flex; flex:1 0 380px; min-height:380px; min-width:0; }
.map-canvas .dash-graph { flex:1; min-height:380px; min-width:0; width:100%; }
.data-action-panel { max-width:860px; margin:16px auto 24px; padding:16px 20px;
                     background:#fff; border:1px solid var(--line); border-radius:12px;
                     text-align:center; }
.data-action-panel h3 { margin:0 0 12px; }
.data-action-fields { display:flex; flex-wrap:wrap; gap:8px; align-items:center;
                      justify-content:center; border:0; margin:0; padding:0; min-width:0; }
.data-action-fields button:disabled, .data-action-fields:disabled button {
    opacity:.55; cursor:not-allowed;
}
.step-heading { margin:16px 0 8px; font-size:14px; font-weight:600; }
.step-tracker { display:flex; flex-wrap:wrap; gap:8px; list-style:none; margin:0; padding:0; }
.step-tracker li { display:flex; flex:1 1 144px; align-items:flex-start; gap:8px;
                   padding:10px; text-align:left; border:1px solid var(--line);
                   border-radius:8px; background:var(--bg); font-size:13px; }
.step-text { display:grid; gap:3px; }
.step-text small { color:var(--muted); overflow-wrap:anywhere; }
.step-icon { flex:0 0 16px; height:16px; border:1px solid currentColor; border-radius:50%;
             color:var(--muted); line-height:16px; text-align:center; }
.step-tracker .step-running { border-color:var(--accent); background:#eff6ff; }
.step-running .step-icon { border:2px solid #b4d2ff; border-top-color:var(--accent);
                           box-sizing:border-box; animation:step-spin .8s linear infinite; }
.step-complete .step-icon { color:#147447; }
.step-warning .step-icon { color:#8a5700; }
.step-failed .step-icon { color:#b42318; }
.data-action-panel details { margin-top:10px; font-size:13px; }
.data-action-panel details pre { text-align:left; overflow-wrap:anywhere; }
@keyframes step-spin { to { transform:rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .step-running .step-icon { animation:none; } }
.controls { background:#fff; border:1px solid var(--line); border-radius:8px; padding:14px;
            display:flex; flex-direction:column; gap:6px; font-size:14px; align-self:start; }
.controls label { font-weight:600; margin-top:8px; }
.output { background:#fff; border:1px solid var(--line); border-radius:8px; padding:10px;
          min-width:0; }
.forecast-toolbar, .forecast-status { text-align:center; padding:4px 8px; }
.forecast-status:empty { display:none; }
.forecast-grid { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:16px; }
.row { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin:6px 0; }
.grow { flex:1; }
.num { width:80px; }
.hint { color:var(--muted); font-size:12px; }
.error { color:#b42318; } .notice { color:var(--muted); font-size:13px; }
.log { background:#fff; border:1px solid var(--line); border-radius:6px; padding:8px;
       font-size:12px; white-space:pre-wrap; min-height:1em; }
.discharge-guide { padding:0 6px 12px; }
.discharge-guide p { max-width:100ch; }
.discharge-guide dd, .discharge-score-tables dd { margin-bottom:10px; }
.discharge-takeaway { background:#eff6ff; border:1px solid #b4d2ff; border-radius:8px;
                      padding:4px 14px; margin-bottom:16px; }
.discharge-score-tables { margin-bottom:18px; }
.discharge-score-tables th { white-space:normal; min-width:90px; max-width:180px; }
.discharge-score-tables details, .discharge-guide details { margin-top:12px; }
.score-better { color:#147447; } .score-worse { color:#b42318; }
summary { cursor:pointer; }
button { padding:6px 12px; border:1px solid var(--line); background:#fff; border-radius:6px;
         cursor:pointer; }
button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
.table-wrap { overflow-x:auto; background:#fff; border:1px solid var(--line); border-radius:8px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { padding:5px 9px; border-bottom:1px solid var(--line); text-align:left;
         white-space:nowrap; }
th { background:#eef2f7; }
@media (max-width: 900px) { .page, .forecast-grid { grid-template-columns: 1fr; } }
.modal { position:fixed; inset:0; background:rgba(29,35,48,.55); z-index:1000; overflow:auto;
         display:flex; align-items:flex-start; justify-content:center; padding:30px 16px; }
.modal.hidden { display:none; }
.modal-box { background:#fff; border-radius:8px; padding:12px 18px; width:min(1100px,100%); }
"""

INDEX = (
    """<!DOCTYPE html>
<html><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}<style>"""
    + CSS
    + """</style></head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""
)


def create_app(context: AppContext) -> Dash:
    app = Dash(__name__, title="Kalix Smelt Analysis", suppress_callback_exceptions=True)
    app.index_string = INDEX
    jobs = DataJobs()

    def serve_layout() -> html.Div:
        """Built on every page load, so date pickers reflect the current preparation window."""
        state, revision = jobs.snapshot()
        return html.Div(
            [
                html.Header(
                    [
                        html.Div(
                            [
                                html.H1("Kalix Smelt Analysis"),
                                html.P(
                                    "Weather and discharge data (SMHI Open Data) · local analysis"
                                ),
                            ]
                        ),
                        refresh.layout(state),
                    ]
                ),
                dcc.Tabs(
                    value="data",
                    children=[
                        dcc.Tab(
                            label="Chart Viewer",
                            value="viewer",
                            children=dcc.Tabs(
                                id="viewer-subtabs",
                                className="subtabs",
                                value="source-data",
                                children=[
                                    dcc.Tab(
                                        label="Source Data",
                                        value="source-data",
                                        children=viewer.layout(context),
                                    ),
                                    dcc.Tab(
                                        label="Models",
                                        value="models",
                                        children=models_page.layout(context),
                                    ),
                                    dcc.Tab(
                                        label="Forecast",
                                        value="forecast",
                                        children=forecast_page.layout(context),
                                    ),
                                ],
                            ),
                        ),
                        dcc.Tab(
                            label="Catchment Snowpack",
                            value="snow",
                            children=snow_page.layout(context),
                        ),
                        dcc.Tab(
                            label="Discharge Model",
                            value="discharge",
                            children=discharge_page.layout(context),
                        ),
                        dcc.Tab(label="Data", value="data", children=data_page.layout(context)),
                    ],
                ),
                dcc.Interval(id="data-job-poll", interval=750),
                dcc.Store(id="data-job-state", data=state),
                # Shared across tabs so consumers can see completed Data jobs.
                dcc.Store(id="data-refresh", data=revision),
            ]
        )

    app.layout = serve_layout
    viewer.register(app, context)
    models_page.register(app, context)
    forecast_page.register(app, context, jobs)
    snow_page.register(app, context, jobs)
    discharge_page.register(app, context, jobs)
    jobs.register(app)
    refresh.register(app, context, jobs)
    prep_page.register(app, context, jobs)
    data_page.register(app, context, jobs)
    return app
