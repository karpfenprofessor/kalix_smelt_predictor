"""Store/service boundaries and explicit Dash historical training."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from dash import Dash, no_update
from discharge_data import discharge_frame
from snowpack_data import band_frame

from kalix.analysis.discharge import TreeFeatures, discharge_features
from kalix.analysis.snow import SnowParameters
from kalix.app import create_app, discharge_page
from kalix.app.data_jobs import DataJobs
from kalix.context import open_context
from kalix.services import (
    discharge_model_summary,
    discharge_training_inputs,
    fit_final_discharge_model,
    load_discharge_model,
    recalculate_snowpack,
    train_discharge_model,
)
from kalix.storage import TimeSeriesStore

pytestmark = pytest.mark.integration


@pytest.fixture
def context(project, smhi):
    context = open_context(project, providers={"smhi": smhi})
    try:
        yield context
    finally:
        context.close()


@pytest.fixture
def prepared(context, monkeypatch):
    start, end = "2018-08-01", "2022-07-31"
    bands = band_frame(start, end)
    context.store.write_window(start, end)
    context.store.replace_band_temperatures([("smhi", "1456", bands, {"version": 1})])
    frame = discharge_frame(start, end)
    observations = pd.DataFrame(
        {
            "nikkaluokta_precipitation_mm": frame.rain_mm + frame.melt_mm,
            "kaalasjarvi_discharge_m3_s": frame.discharge_m3_s,
        },
        index=frame.index,
    )
    observations.loc["2021-06-01", "kaalasjarvi_discharge_m3_s"] = np.nan
    observations.loc["2021-05-01", "nikkaluokta_precipitation_mm"] = np.nan

    def read_frame(specs, start=None, end=None):
        return observations.loc[start:end, [spec.alias for spec in specs]].copy()

    monkeypatch.setattr(context.store, "read_frame", read_frame)
    recalculate_snowpack(context, SnowParameters())
    return context, observations


def test_training_reads_raw_gaps_and_flags_without_writing(prepared):
    context, observations = prepared
    snowpack = context.store.read_snowpack()
    run = context.store.snowpack_run()
    before = observations.copy(deep=True)
    frame, source = discharge_training_inputs(context)
    assert np.isnan(frame.loc["2021-06-01", "discharge_m3_s"])
    assert frame.loc["2021-05-01", "precipitation_missing"]
    pd.testing.assert_series_equal(
        frame.swe_mm,
        snowpack.set_index("label_date").swe_mm.rename_axis("date"),
        check_freq=False,
    )
    assert source["discharge_series"] == "smhi:1456:discharge_daily_mean"
    result = train_discharge_model(context)
    assert result.metadata["input_hash"] == source["input_hash"]
    assert result.metadata["libraries"]["scikit-learn"]
    assert "not end-to-end" in result.metadata["limitation"]
    assert pd.Timestamp("2021-06-01") not in result.predictions.index
    assert result.predictions.loc["2021-05-01", "precipitation_affected"]
    pd.testing.assert_frame_equal(observations, before)
    pd.testing.assert_frame_equal(context.store.read_snowpack(), snowpack)
    assert context.store.snowpack_run() == run
    assert context.store.discharge_model_metadata() is None


@pytest.mark.parametrize("change", ["window", "precipitation", "catchment", "precipitation_series"])
def test_training_blocks_stale_or_mismatched_snowpack(prepared, change):
    context, observations = prepared
    if change == "window":
        context.store.write_window("2020-08-01", "2022-07-31")
    elif change == "precipitation":
        observations.loc["2021-05-02", "nikkaluokta_precipitation_mm"] += 1
    else:
        run = context.store.snowpack_run()
        run[change] = "another-source"
        context.store.replace_snowpack(
            context.store.read_snowpack(per_band=True), context.store.read_snowpack(), run
        )
    with pytest.raises(ValueError, match="stale|different"):
        discharge_training_inputs(context)


def test_training_failure_preserves_previous_browser_results(context):
    message, payload, options, year = discharge_page.train(context)
    assert message.className == "error"
    assert payload is no_update and options is no_update and year is no_update


def test_page_training_browsing_serialization_and_staleness(prepared, monkeypatch):
    context, observations = prepared
    message, payload, options, year = discharge_page.train(context)
    assert message.className == "notice"
    assert year == 2021 and len(options) == 2
    assert "Only 2 of 5" in message.children
    json.dumps(payload, allow_nan=False)
    assert discharge_page.result_status(context, payload).className == "notice"
    observations.loc["2021-06-03", "kaalasjarvi_discharge_m3_s"] += 1
    assert discharge_page.result_status(context, payload).className == "error"

    def forbidden(*args, **kwargs):
        raise AssertionError("Browsing must not train models or read the store.")

    monkeypatch.setattr(discharge_page, "train_discharge_model", forbidden)
    monkeypatch.setattr(context.store, "read_snowpack", forbidden)
    figure, response, scores, folds, details, takeaway = discharge_page.update_results(
        payload, 2020, "Season"
    )
    assert "2020" in figure.layout.title.text
    assert len(response.data) == 2
    assert scores.children[0].children.children[1].children
    assert folds.children.children[1].children
    assert json.loads(details)["input_hash"] == payload["metadata"]["input_hash"]
    assert takeaway.className == "discharge-takeaway"
    assert discharge_page.update_results(None, None)[2].startswith("Run evaluation")


def test_dash_training_only_on_click(context):
    app = create_app(context)
    client = app.server.test_client()
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200 and b"Discharge Model" in layout.data
    assert b"What is this model doing?" in layout.data
    assert b"discharge-takeaway" in layout.data
    assert b"Routing response (technical)" in layout.data
    controls = discharge_page.layout(context).children[0]
    choices = next(
        child for child in controls.children if getattr(child, "id", None) == "discharge-features"
    )
    assert choices.value == ["history", "swe"]
    dependencies = client.get("/_dash-dependencies").get_json()
    callback = next(d for d in dependencies if "discharge-result.data" in d["output"])
    assert callback["inputs"] == [{"id": "discharge-train", "property": "n_clicks"}]
    assert callback["state"] == [
        {"id": "discharge-scope", "property": "value"},
        {"id": "discharge-features", "property": "value"},
    ]
    assert callback["prevent_initial_call"]
    assert callback["running"]["running"] == {"discharge-train.disabled": True}
    status_callback = app.callback_map["discharge-provenance.children"]
    assert {"id": "data-refresh", "property": "data"} in status_callback["inputs"]
    assert {"id": "snow-run-status", "property": "children"} in status_callback["inputs"]
    response = client.post(
        "/_dash-update-component",
        json={
            "output": callback["output"],
            "outputs": [
                {"id": "discharge-message", "property": "children"},
                {"id": "discharge-result", "property": "data"},
                {"id": "discharge-year", "property": "options"},
                {"id": "discharge-year", "property": "value"},
            ],
            "inputs": [{"id": "discharge-train", "property": "n_clicks", "value": 1}],
            "state": [
                {"id": "discharge-scope", "property": "value", "value": "latest5"},
                {"id": "discharge-features", "property": "value", "value": ["history", "swe"]},
            ],
            "changedPropIds": ["discharge-train.n_clicks"],
        },
    )
    assert response.status_code == 200
    assert "discharge-result" not in response.json["response"]
    message = response.json["response"]["discharge-message"]["children"]["props"]["children"]
    assert "Prepare catchment" in message
    assert context.store.snowpack_run() is None


def test_training_respects_shared_data_job_slot(context, monkeypatch):
    jobs = DataJobs()
    app = Dash(__name__)
    discharge_page.register(app, context, jobs)
    callback = next(
        callback["callback"].__wrapped__
        for key, callback in app.callback_map.items()
        if "discharge-result.data" in key
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Training must not start during another data job.")

    monkeypatch.setattr(discharge_page, "train_discharge_model", forbidden)
    with jobs.reserve("stations", "Sync") as reserved:
        assert reserved
        message, payload, options, year = callback(1, "latest5", ["history", "swe"])
        assert "Another data job" in message.children
        assert payload is no_update and options is no_update and year is no_update


@pytest.mark.parametrize("model", ["routing", "trees", "trees_selected"])
def test_final_model_persists_round_trips_and_evaluation_does_not_replace_it(prepared, model):
    context, observations = prepared
    before_observations = observations.copy(deep=True)
    before_snowpack = context.store.read_snowpack()
    options = (
        TreeFeatures(discharge_history=True, remaining_snow=True)
        if model == "trees_selected"
        else TreeFeatures()
    )
    saved = fit_final_discharge_model(context, model, tree_features=options)
    assert saved["model"] == model
    assert saved["train_end"] == "2022-07-31"
    assert saved["train_days"] > 1400
    assert not {"mae", "metrics", "rmse"} & saved.keys()
    frame, _ = discharge_training_inputs(context)
    features = discharge_features(frame, tree_features=options)
    features = features.loc[features.eligible]
    prediction = load_discharge_model(context).predict(features)
    with TimeSeriesStore(context.store.path) as reopened:
        restored = replace(context, store=reopened)
        assert reopened.discharge_model_metadata() == saved
        pd.testing.assert_series_equal(load_discharge_model(restored).predict(features), prediction)
    before_artifact = context.store.read_discharge_model()
    train_discharge_model(context, test_years=None)
    assert context.store.read_discharge_model() == before_artifact
    assert not discharge_model_summary(context)["stale"]
    pd.testing.assert_frame_equal(observations, before_observations)
    pd.testing.assert_frame_equal(context.store.read_snowpack(), before_snowpack)


def test_final_fit_failure_preserves_saved_artifact(prepared, monkeypatch):
    from kalix import services

    context, observations = prepared
    fit_final_discharge_model(context, "routing")
    original = context.store.read_discharge_model()

    def failed(*args, **kwargs):
        raise ValueError("Synthetic fitting failure")

    monkeypatch.setattr(services, "fit_discharge", failed)
    with pytest.raises(ValueError, match="Synthetic"):
        fit_final_discharge_model(context, "trees")
    assert context.store.read_discharge_model() == original
    with pytest.raises(ValueError):
        context.store.replace_discharge_model(b"bad", {"invalid": float("nan")})
    assert context.store.read_discharge_model() == original


def test_final_model_detects_changed_inputs_and_requires_fresh_evaluation(prepared):
    context, observations = prepared
    _, source = discharge_training_inputs(context)
    fit_final_discharge_model(context, "routing", expected_input_hash=source["input_hash"])
    original = context.store.read_discharge_model()
    observations.loc["2021-06-03", "kaalasjarvi_discharge_m3_s"] += 1
    assert discharge_model_summary(context)["stale"]
    assert discharge_page.final_model_status(context).className == "error"
    with pytest.raises(ValueError, match="Inputs changed since evaluation"):
        fit_final_discharge_model(context, "routing", expected_input_hash=source["input_hash"])
    assert context.store.read_discharge_model() == original


@pytest.mark.parametrize("change", ["version", "libraries", "artifact"])
def test_incompatible_or_damaged_model_is_not_deserialized(prepared, monkeypatch, change):
    from kalix import services

    context, _ = prepared
    fit_final_discharge_model(context, "routing")
    artifact, metadata = context.store.read_discharge_model()
    if change == "artifact":
        artifact = b"damaged"
    elif change == "version":
        metadata["version"] = -1
    else:
        metadata["libraries"] = {}
    context.store.replace_discharge_model(artifact, metadata)

    def forbidden(*args, **kwargs):
        raise AssertionError("Incompatible or damaged artifacts must not be deserialized.")

    monkeypatch.setattr(services.pickle, "loads", forbidden)
    with pytest.raises(ValueError, match="Refit"):
        load_discharge_model(context)


def test_final_fit_ui_requires_evaluation_and_keeps_scores_separate(prepared):
    context, _ = prepared
    message, signal = discharge_page.fit_final(context, "routing", None)
    assert message.className == "error" and signal is no_update
    assert context.store.discharge_model_metadata() is None
    _, payload, _, _ = discharge_page.train(context)
    scores_before = json.dumps(payload)
    message, signal = discharge_page.fit_final(context, "trees", payload)
    assert message.className == "notice" and signal is not no_update
    assert context.store.discharge_model_metadata()["model"] == "trees"
    assert json.dumps(payload) == scores_before
    assert discharge_page.final_model_status(context).className == "notice"
    # A fresh page can show the saved model even without browser-memory evaluation results.
    assert discharge_page.result_status(context, None).className == "notice"


def test_final_fit_callback_is_explicit_and_shares_job_slot(context):
    jobs = DataJobs()
    app = Dash(__name__)
    discharge_page.register(app, context, jobs)
    key = next(key for key in app.callback_map if "discharge-final-event.data" in key)
    info = app.callback_map[key]
    assert info["inputs"] == [{"id": "discharge-fit-final", "property": "n_clicks"}]
    assert info["state"] == [
        {"id": "discharge-final-model", "property": "value"},
        {"id": "discharge-result", "property": "data"},
    ]
    assert "discharge-result.data" not in key
    callback = info["callback"].__wrapped__
    with jobs.reserve("stations", "Sync") as reserved:
        assert reserved
        message, signal = callback(1, "routing", None)
        assert "Another data job" in message.children and signal is no_update
    assert context.store.discharge_model_metadata() is None


def test_selected_features_flow_from_evaluation_to_chart_and_saved_model(prepared):
    context, _ = prepared
    message, payload, _, year = discharge_page.train(context, "latest5", ["history"])
    assert message.className == "notice"
    assert payload["metadata"]["tree_features"] == {
        "discharge_history": True,
        "remaining_snow": False,
    }
    assert payload["metadata"]["selected_tree_label"] == "Trees: history"
    assert "trees_selected" in payload["predictions"]["columns"]
    figure, _, _, _, _, takeaway = discharge_page.update_results(payload, year)
    assert "Trees: history" in [trace.name for trace in figure.data]
    assert takeaway.className == "discharge-takeaway"
    before = json.dumps(payload)
    message, signal = discharge_page.fit_final(context, "trees_selected", payload)
    assert message.className == "notice" and signal is not no_update
    saved = context.store.discharge_model_metadata()
    assert saved["tree_features"] == payload["metadata"]["tree_features"]
    assert len(saved["features"]) == 16
    assert "previous_swe_mm" not in saved["features"]
    assert json.dumps(payload) == before


def test_selected_model_requires_evaluated_extra_inputs(context):
    message, signal = discharge_page.fit_final(
        context,
        "trees_selected",
        {"metadata": {"tree_features": {"discharge_history": False, "remaining_snow": False}}},
    )
    assert message.className == "error" and signal is no_update
    assert "not evaluated" in message.children
    assert context.store.discharge_model_metadata() is None
    message, payload, _, _ = discharge_page.train(context, "latest5", ["unknown"])
    assert message.className == "error" and payload is no_update
