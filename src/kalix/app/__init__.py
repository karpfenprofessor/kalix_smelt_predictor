"""Dash application factory. Pages only use services, analysis, and store reads."""

from __future__ import annotations

from dash import Dash, dcc, html

from kalix.app import data_page, forecast_page, models_page, prep_page, snow_page, viewer
from kalix.context import AppContext

CSS = """
:root { --fg:#1d2330; --muted:#5b6475; --line:#dde2ea; --accent:#2a6fdb; --bg:#f6f8fb; }
body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--fg);
       background:var(--bg); }
header { padding:14px 24px; background:#fff; border-bottom:1px solid var(--line); }
header h1 { font-size:20px; margin:0; }
header p { margin:2px 0 0; color:var(--muted); font-size:13px; }
.page { display:grid; grid-template-columns: 320px 1fr; gap:20px; padding:20px 24px; }
.page.single { display:block; }
.subtabs { margin-top:12px; }
.subtabs .tab { font-size:14px; }
.map-wrap { display:flex; flex-direction:column; }
.map-canvas { position:relative; display:flex; flex:1 0 380px; min-height:380px; min-width:0; }
.map-canvas .dash-graph { flex:1; min-height:380px; min-width:0; width:100%; }
#data-catchment-output:empty { display:none; }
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

    def serve_layout() -> html.Div:
        """Built on every page load, so date pickers reflect the current preparation window."""
        return html.Div(
            [
                html.Header(
                    [
                        html.H1("Kalix Smelt Analysis"),
                        html.P("Weather and discharge data (SMHI Open Data) · local analysis"),
                    ]
                ),
                dcc.Tabs(
                    value="viewer",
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
                            label="Data preparation",
                            value="prep",
                            children=prep_page.layout(context),
                        ),
                        dcc.Tab(
                            label="Data & Sync", value="data", children=data_page.layout(context)
                        ),
                    ],
                ),
                # Shared across tabs so forecast callbacks can always read sync updates.
                dcc.Store(id="prep-refresh", data=0),
                dcc.Store(id="data-refresh", data=0),
            ]
        )

    app.layout = serve_layout
    viewer.register(app, context)
    models_page.register(app, context)
    forecast_page.register(app, context)
    snow_page.register(app, context)
    prep_page.register(app, context)
    data_page.register(app, context)
    return app
