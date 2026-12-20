import json

import pytest

from kalix.app import snow_page
from kalix.services import (
    SnowRequest,
    default_snow_period,
    prepare_all,
    run_snow_model,
)

from .data import NIKKALUOKTA, TARFALA, _delete_days

pytestmark = pytest.mark.integration


def test_snow_model_runs_with_defaults_and_reports_gaps(synced):
    warmup, start, end = default_snow_period(synced)
    assert (warmup, start, end) == ("2024-05-01", "2024-09-01", "2025-08-31")
    figure, messages, stored = snow_page.update_snow(
        synced,
        start,
        end,
        warmup,
        [0.5, 0.5],
        3,
        -1,
        1,
        0,
        "2, 3, 5",
        "0.75/0.25; 0.5/0.5; 0.25/0.75",
    )
    assert stored is not None and "combined_swe_mm" in stored["csv"]
    assert (
        stored["metadata"]["series"]["tarfala_temperature_c"]
        == "smhi:178970:air_temperature_daily_mean"
    )
    assert any(trace.name == "Kaalasjärvi – Discharge" for trace in figure.data)
    assert "Convergence" in str(messages)
    json.dumps(stored["metadata"], default=str)

    outcome = run_snow_model(
        synced,
        SnowRequest("2024-04-01", "2024-09-01", "2025-08-31", {"nikkaluokta": 1, "tarfala": 1}),
    )
    assert outcome.result is None and "Missing forcing" in outcome.error
    assert "available from 2024-05-01" in outcome.error


def test_snow_weights_are_normalized_and_bad_input_reported(synced):
    outcome = run_snow_model(
        synced,
        SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", {"nikkaluokta": 2, "tarfala": 2}),
    )
    assert outcome.error is None and "normalized" in outcome.notices[0]
    _, messages, stored = snow_page.update_snow(
        synced, "2024-09-01", "2025-08-31", "2024-05-01", [0.5, 0.5], 3, -1, 1, 0, "zwei", "0.5/0.5"
    )
    assert stored is None and "Invalid" in str(messages)
    assert snow_page.parse_weight_sets("0.75/0.25; 0.5/0.5") == ((0.75, 0.25), (0.5, 0.5))


def test_snow_model_uses_prepared_temperatures_by_default(synced):
    # Both stations miss two days, so Tarfala can only be interpolated.
    _delete_days(synced, TARFALA, "2024-05-10", "2024-05-11")
    _delete_days(synced, NIKKALUOKTA, "2024-05-10", "2024-05-11")
    prepare_all(synced)
    weights = {"nikkaluokta": 0.5, "tarfala": 0.5}
    prepared = run_snow_model(
        synced, SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights)
    )
    assert prepared.error is None
    forcing = prepared.result.metadata["forcing"]
    assert forcing["temperature_source"] == "prepared"
    assert forcing["sources"][TARFALA]["interpolated"] == 2
    assert any("interpolated" in notice for notice in prepared.notices)

    raw = run_snow_model(
        synced,
        SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights, use_prepared=False),
    )
    assert raw.result is None and "Missing forcing" in raw.error
    assert "2024-05-10" in raw.error


def test_snow_page_source_switch_is_passed_to_the_model(synced):
    _delete_days(synced, TARFALA, "2024-05-10", "2024-05-11")
    _delete_days(synced, NIKKALUOKTA, "2024-05-10", "2024-05-11")
    prepare_all(synced)
    args = ("2024-09-01", "2025-08-31", "2024-05-01", [0.5, 0.5], 3, -1, 1, 0)
    scenarios = ("2, 3, 5", "0.75/0.25; 0.5/0.5; 0.25/0.75")
    _, _, stored = snow_page.update_snow(synced, *args, *scenarios, "prepared")
    assert stored is not None and stored["metadata"]["forcing"]["temperature_source"] == "prepared"
    _, messages, stored = snow_page.update_snow(synced, *args, *scenarios, "raw")
    assert stored is None and "Missing forcing" in str(messages)


def test_snow_model_rejects_dates_outside_the_window(synced):
    prepare_all(synced, "2024-05-01", "2025-08-31")
    weights = {"nikkaluokta": 0.5, "tarfala": 0.5}
    outcome = run_snow_model(synced, SnowRequest("2024-04-01", "2024-09-01", "2025-08-31", weights))
    assert outcome.result is None and "2024-05-01" in outcome.error
    outcome = run_snow_model(synced, SnowRequest("2024-05-01", "2024-09-01", "2025-09-30", weights))
    assert outcome.result is None and "2025-08-31" in outcome.error
    warmup, _, end = default_snow_period(synced)
    assert "2024-05-01" <= warmup and end <= "2025-08-31"
    assert (
        run_snow_model(synced, SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights)).error
        is None
    )
