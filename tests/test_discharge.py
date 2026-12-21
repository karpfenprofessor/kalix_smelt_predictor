"""Pure historical discharge features, models, scoring, and figures."""

import numpy as np
import pandas as pd
import pytest
from discharge_data import discharge_frame

from kalix.analysis.discharge import (
    BASE_FEATURES,
    MODEL_NAMES,
    WATER_FEATURES,
    TreeFeatures,
    discharge_features,
    evaluate_discharge,
    fit_discharge,
    score_predictions,
)
from kalix.app.figures import discharge_model_figure, discharge_response_figure

ORIGINAL_MODELS = [model for model in MODEL_NAMES if model != "trees_selected"]


@pytest.fixture(scope="module")
def result():
    return evaluate_discharge(discharge_frame())


def test_features_use_only_current_water_and_earlier_flow():
    frame = discharge_frame()
    before = discharge_features(frame)
    day = pd.Timestamp("2020-06-15")
    frame.loc[day:, ["rain_mm", "melt_mm"]] += 50
    frame.loc[day:, "discharge_m3_s"] += 500
    after = discharge_features(frame)
    pd.testing.assert_frame_equal(
        before.loc[: day - pd.Timedelta(days=1)],
        after.loc[: day - pd.Timedelta(days=1)],
    )
    assert before.loc[day, "previous_discharge"] == after.loc[day, "previous_discharge"]
    assert before.loc[day, "rain_0_0"] + 50 == after.loc[day, "rain_0_0"]
    assert "discharge_m3_s" not in BASE_FEATURES + WATER_FEATURES


def test_calendar_gaps_are_not_shifted_or_filled():
    frame = discharge_frame()
    day = pd.Timestamp("2020-06-15")
    frame = frame.drop(index=day)
    features = discharge_features(frame)
    assert not features.loc[day, "eligible"]
    assert np.isnan(features.loc[day + pd.Timedelta(days=1), "previous_discharge"])
    assert not features.loc[day : day + pd.Timedelta(days=29), "eligible"].any()
    assert features.loc[day + pd.Timedelta(days=30), "eligible"]
    assert len(frame) + 1 == len(features)


def test_precipitation_flag_includes_all_thirty_days():
    frame = discharge_frame()
    day = pd.Timestamp("2020-06-15")
    frame.loc[day, "precipitation_missing"] = True
    features = discharge_features(frame)
    assert features.loc[day : day + pd.Timedelta(days=29), "precipitation_affected"].all()
    assert not features.loc[day + pd.Timedelta(days=30), "precipitation_affected"]
    assert features.loc[day, "eligible"]  # existing modeled forcing retained, visibly flagged
    assert frame.loc[day, "precipitation_missing"]


@pytest.mark.parametrize("column", ["rain_mm", "melt_mm", "discharge_m3_s"])
@pytest.mark.parametrize("invalid", [-1.0, np.inf])
def test_invalid_values_rejected(column, invalid):
    frame = discharge_frame()
    frame.iloc[40, frame.columns.get_loc(column)] = invalid
    with pytest.raises(ValueError, match="nonnegative"):
        discharge_features(frame)


def test_validation_rejects_duplicate_or_nondaily_dates():
    frame = discharge_frame().iloc[:40]
    with pytest.raises(ValueError, match="unique"):
        discharge_features(pd.concat([frame, frame]))
    with pytest.raises(ValueError, match="daily dates"):
        discharge_features(frame.set_axis(frame.index + pd.Timedelta(hours=1)))


def test_rolling_years_paired_scores_and_known_routing(result):
    folds = result.folds
    assert folds.winter_start_year.tolist() == [2020, 2021]
    assert (folds.train_end < folds.test_start).all()
    assert folds.train_days.is_monotonic_increasing
    assert folds.test_days.tolist() == [365, 365]
    assert folds.excluded_test_days.eq(0).all()
    np.testing.assert_allclose(folds.flow_persistence, 0.8, atol=1e-4)
    assert (result.predictions[ORIGINAL_MODELS] >= 0).all().all()
    assert result.predictions[ORIGINAL_MODELS].notna().all().all()
    assert set(result.predictions.season) == {"DJF", "MAM", "JJA", "SON"}
    assert set(result.predictions.flow_class) == {"Low", "Medium", "High"}
    metrics = result.metrics.query("grouping == 'Overall'").set_index("model")
    assert metrics.days.eq(len(result.predictions)).all()
    assert metrics.loc["routing", "mae"] < 1e-3
    assert metrics.loc["routing", "mae_skill"] > 0.99
    assert set(result.metrics.grouping) == {"Overall", "Year", "Season", "Flow"}
    response = result.responses.query("winter_start_year == 2020 and source == 'rain'")
    np.testing.assert_allclose(response.response.iloc[:4], [0.7, 0.56, 0.448, 0.3584], atol=1e-4)


def test_later_data_cannot_change_earlier_fold(result):
    frame = discharge_frame()
    frame.loc["2021-08-01":, "discharge_m3_s"] += 80
    frame.loc["2021-08-01":, "rain_mm"] += 15
    changed = evaluate_discharge(frame)
    pd.testing.assert_frame_equal(
        result.predictions.loc[:"2021-07-31"], changed.predictions.loc[:"2021-07-31"]
    )
    pd.testing.assert_frame_equal(result.folds.iloc[:1], changed.folds.iloc[:1])


def test_missing_discharge_excludes_today_and_tomorrow_for_every_model():
    frame = discharge_frame()
    frame.loc["2021-06-01", "discharge_m3_s"] = np.nan
    result = evaluate_discharge(frame)
    assert pd.Timestamp("2021-06-01") not in result.predictions.index
    assert pd.Timestamp("2021-06-02") not in result.predictions.index
    assert result.folds.excluded_test_days.tolist() == [2, 0]
    assert result.predictions[ORIGINAL_MODELS].notna().all().all()


def test_short_or_partial_record_has_actionable_error():
    with pytest.raises(ValueError, match="No rolling test year"):
        evaluate_discharge(discharge_frame(end="2020-07-30"))
    with pytest.raises(ValueError, match="60"):
        evaluate_discharge(discharge_frame(), min_train_days=1)


def test_constant_flow_scores_do_not_produce_infinity(result):
    constant = result.predictions.iloc[:5].copy()
    constant["discharge_m3_s"] = 10
    for model in MODEL_NAMES:
        constant[model] = 10
    scores = score_predictions(constant)
    assert scores.nse.isna().all()
    assert scores.mae_skill.isna().all()
    assert scores.mae.eq(0).all()
    assert scores.rmse.eq(0).all()


def test_figures_show_calendar_gaps_units_and_fold_specific_response(result):
    predictions = result.predictions.drop(index=pd.Timestamp("2021-06-01"))
    figure = discharge_model_figure(predictions, 2020)
    assert len(figure.data[0].x) == 365
    gap = list(figure.data[0].x).index(pd.Timestamp("2021-06-01"))
    assert all(pd.isna(trace.y[gap]) for trace in figure.data[:7])
    assert figure.data[0].connectgaps is False
    assert figure.layout.yaxis.title.text == "Discharge [m³/s]"
    assert figure.layout.yaxis2.title.text == "Water [mm/day]"
    assert "2020" in figure.layout.title.text
    response = discharge_response_figure(result.responses, 2020)
    assert len(response.data) == 2
    assert list(response.data[0].x) == list(range(90))
    empty = discharge_model_figure(pd.DataFrame(), None)
    assert "Run evaluation" in empty.layout.annotations[0].text


def test_latest_five_selects_before_fitting_and_keeps_all_earlier_training():
    frame = discharge_frame(start="2012-08-01")
    latest = evaluate_discharge(frame)
    all_years = evaluate_discharge(frame, test_years=None)
    assert latest.folds.winter_start_year.tolist() == list(range(2017, 2022))
    assert all_years.folds.winter_start_year.tolist() == list(range(2014, 2022))
    assert latest.metadata["available_test_years"] == list(range(2014, 2022))
    assert latest.metadata["evaluated_years"] == list(range(2017, 2022))
    assert latest.metadata["test_year_limit"] == 5
    assert not latest.metadata["fewer_years_than_requested"]
    assert all_years.metadata["test_year_limit"] is None
    assert latest.folds.train_start.eq("2012-08-30").all()
    assert latest.folds.iloc[0].train_days > 1700
    pd.testing.assert_frame_equal(latest.predictions, all_years.predictions.loc["2017-08-01":])


def test_fewer_than_five_years_are_explicit(result):
    assert result.metadata["fewer_years_than_requested"]
    assert result.metadata["evaluated_years"] == [2020, 2021]
    assert result.metadata["available_test_years"] == [2020, 2021]


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_test_year_limit(limit):
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_discharge(discharge_frame(), test_years=limit)


@pytest.mark.parametrize("model", ["routing", "trees"])
def test_final_fit_includes_test_years_and_partial_year_without_scoring(model):
    frame = discharge_frame(end="2022-10-15")
    frame.loc["2021-06-01", "discharge_m3_s"] = np.nan
    fitted = fit_discharge(frame, model)
    features = discharge_features(frame)
    eligible = features.loc[features.eligible]
    assert fitted.metadata["train_start"] == "2018-08-30"
    assert fitted.metadata["train_end"] == "2022-10-15"
    assert fitted.metadata["train_days"] == len(eligible)
    assert fitted.metadata["train_days"] > 1400
    assert not {"mae", "rmse", "metrics"} & fitted.metadata.keys()
    prediction = fitted.predict(eligible.drop(columns="discharge_m3_s"))
    assert prediction.index.equals(eligible.index)
    assert prediction.ge(0).all()


@pytest.mark.parametrize("model", ["persistence", "trees_flow", None])
def test_final_fit_only_accepts_deployable_models(model):
    with pytest.raises(ValueError, match="Select"):
        fit_discharge(discharge_frame(), model)


def test_final_fit_requires_enough_data_but_not_a_test_year():
    with pytest.raises(ValueError, match="600"):
        fit_discharge(discharge_frame(end="2019-08-01"), "routing")
    fitted = fit_discharge(discharge_frame(end="2020-07-30"), "routing")
    assert fitted.metadata["train_end"] == "2020-07-30"


def test_extra_features_use_exact_calendar_lags_and_yesterdays_swe():
    frame = discharge_frame()
    options = TreeFeatures(discharge_history=True, remaining_snow=True)
    before = discharge_features(frame, tree_features=options)
    day = pd.Timestamp("2020-06-15")
    for lag in (2, 3, 7):
        assert (
            before.loc[day, f"discharge_lag_{lag}"]
            == frame.loc[day - pd.Timedelta(days=lag), "discharge_m3_s"]
        )
    assert before.loc[day, "previous_swe_mm"] == frame.loc[day - pd.Timedelta(days=1), "swe_mm"]
    frame.loc[day:, "swe_mm"] += 500
    after = discharge_features(frame, tree_features=options)
    pd.testing.assert_frame_equal(before.loc[:day], after.loc[:day])


def test_only_enabled_features_restrict_eligibility_and_no_values_are_filled():
    frame = discharge_frame()
    day = pd.Timestamp("2020-06-15")
    frame.loc[day, ["discharge_m3_s", "swe_mm"]] = np.nan
    original = discharge_features(frame)
    history = discharge_features(frame, tree_features=TreeFeatures(discharge_history=True))
    for lag in (0, 1, 2, 3, 7):
        assert not history.loc[day + pd.Timedelta(days=lag), "eligible"]
    assert history.loc[day + pd.Timedelta(days=4), "eligible"]
    assert original.loc[day + pd.Timedelta(days=2), "eligible"]
    frame.loc[day, "discharge_m3_s"] = 20
    snow = discharge_features(frame, tree_features=TreeFeatures(remaining_snow=True))
    assert not snow.loc[day + pd.Timedelta(days=1), "eligible"]
    assert snow.loc[day, "eligible"]
    assert snow.loc[day + pd.Timedelta(days=2), "eligible"]
    assert np.isnan(frame.loc[day, "swe_mm"])


def test_swe_only_required_and_validated_when_enabled():
    frame = discharge_frame().drop(columns="swe_mm")
    assert discharge_features(frame).eligible.any()
    with pytest.raises(ValueError, match="SWE is required"):
        discharge_features(frame, tree_features=TreeFeatures(remaining_snow=True))
    frame["swe_mm"] = -1
    assert discharge_features(frame).eligible.any()
    with pytest.raises(ValueError, match="SWE must be"):
        discharge_features(frame, tree_features=TreeFeatures(remaining_snow=True))


@pytest.mark.parametrize(
    ("options", "count", "label"),
    [
        (TreeFeatures(discharge_history=True), 16, "Trees: history"),
        (TreeFeatures(remaining_snow=True), 14, "Trees: SWE"),
        (TreeFeatures(discharge_history=True, remaining_snow=True), 17, "Trees: history + SWE"),
    ],
)
def test_selected_configuration_is_paired_labeled_and_reusable(options, count, label):
    frame = discharge_frame()
    frame.loc["2021-06-01", "discharge_m3_s"] = np.nan
    result = evaluate_discharge(frame, tree_features=options)
    assert result.metadata["selected_tree_label"] == label
    assert "trees_selected" in result.predictions
    assert result.predictions[list(MODEL_NAMES)].notna().all().all()
    assert result.metrics.query("grouping == 'Overall'").days.nunique() == 1
    assert result.metrics.query("grouping == 'Overall'").days.iloc[0] == len(result.predictions)
    expected_excluded = 5 if options.discharge_history else 2
    assert result.folds.excluded_test_days.tolist() == [expected_excluded, 0]
    original_scores = result.metrics.query("model == 'trees'")
    assert original_scores.original_mae_skill.eq(0).all()
    fitted = fit_discharge(frame, "trees_selected", tree_features=options)
    assert len(fitted.features) == count
    assert fitted.metadata["model_label"] == label
    features = discharge_features(frame, tree_features=options)
    assert fitted.predict(features.loc[features.eligible]).notna().all()
    figure = discharge_model_figure(
        result.predictions, 2020, selected_tree_label=result.metadata["selected_tree_label"]
    )
    assert label in [trace.name for trace in figure.data]


def test_extra_features_do_not_change_original_model_definition():
    frame = discharge_frame()
    fitted = fit_discharge(
        frame,
        "trees",
        tree_features=TreeFeatures(discharge_history=True, remaining_snow=True),
    )
    assert len(fitted.features) == 13
    assert fitted.metadata["tree_features"] == {
        "discharge_history": False,
        "remaining_snow": False,
    }
    assert "trees_selected" not in evaluate_discharge(frame).predictions
    with pytest.raises(ValueError, match="at least one"):
        fit_discharge(frame, "trees_selected")


def test_selected_features_cannot_learn_from_later_test_years():
    options = TreeFeatures(discharge_history=True, remaining_snow=True)
    frame = discharge_frame()
    before = evaluate_discharge(frame, tree_features=options)
    frame.loc["2021-08-01":, ["discharge_m3_s", "swe_mm"]] += 200
    after = evaluate_discharge(frame, tree_features=options)
    pd.testing.assert_frame_equal(
        before.predictions.loc[:"2021-07-31"], after.predictions.loc[:"2021-07-31"]
    )
