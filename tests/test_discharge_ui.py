"""Pure explanatory UI rendering: no database, fitting, or live app needed."""

import json

import pandas as pd
import pytest

from kalix.analysis.discharge import MODEL_NAMES, DischargeResult
from kalix.app import discharge_page


def text(component):
    if isinstance(component, (list, tuple)):
        return " ".join(text(child) for child in component)
    if isinstance(component, (str, int, float)):
        return str(component)
    return text(getattr(component, "children", []))


def payload(*, original=1.4, selected=1.2, selected_rmse=2.7):
    rows = []
    model_values = {
        "persistence": (1.85, 4.43),
        "routing": (1.8, 3.6),
        "trees": (original, 3.2),
    }
    if selected is not None:
        model_values["trees_selected"] = (selected, selected_rmse)
    for grouping, group, days in [
        ("Overall", "All", 100),
        ("Year", "2021", 50),
        ("Year", "2022", 50),
        ("Flow", "Low", 20),
    ]:
        for model, (mae, rmse) in model_values.items():
            if grouping == "Flow":
                mae = 0.07 if model == "persistence" else 0.2
            rows.append(
                {
                    "grouping": grouping,
                    "group": group,
                    "model": model,
                    "days": days,
                    "mae": mae,
                    "rmse": rmse,
                    "bias": 0.02,
                    "nse": 0.99,
                    "mae_skill": 1 - mae / 1.85,
                    "original_mae_skill": 1 - mae / original if original else None,
                    "precipitation_affected_days": 0,
                }
            )
    return discharge_page._pack(
        DischargeResult(
            predictions=pd.DataFrame(),
            metrics=pd.DataFrame(rows),
            folds=pd.DataFrame(
                {
                    "test_start": ["2021-08-01", "2022-08-01"],
                    "test_end": ["2022-07-31", "2023-07-31"],
                }
            ),
            responses=pd.DataFrame(),
            metadata={
                "evaluation_scope": "Latest 5 years",
                "selected_tree_label": "Trees: history + SWE",
                "tree_features": {
                    "discharge_history": selected is not None,
                    "remaining_snow": selected is not None,
                },
            },
        )
    )


def test_model_guide_explains_inputs_and_every_model():
    guide = text(discharge_page.model_guide())
    assert "What is this model doing?" in guide
    assert "80 m³/s after rising from 50" in guide
    assert "after falling from 95" in guide
    assert "SWE, snow water equivalent" in guide
    assert "Melt is different" in guide
    assert "2, 3 and 7 days ago" in guide
    for explanation in discharge_page.MODEL_EXPLANATIONS.values():
        assert explanation in guide


def test_takeaway_uses_recorded_settings_coverage_and_real_improvement():
    result = payload()
    before = json.dumps(result)
    summary = text(discharge_page.result_takeaway(result))
    assert "100 compared days" in summary
    assert "2 tested years" in summary
    assert "2021-08-01 – 2023-07-31" in summary
    assert "14.3% lower" in summary
    assert "1.200 vs. 1.400" in summary
    assert "2 of 2 tested years" in summary
    assert "At low flow, simply using yesterday's flow" in summary
    assert "0.070 vs. 0.200" in summary
    assert "cannot separate their effects" in summary
    assert json.dumps(result) == before


def test_takeaway_reports_regression_and_disagreeing_metrics():
    summary = text(discharge_page.result_takeaway(payload(selected=1.6)))
    assert "14.3% higher" in summary
    assert "0 of 2 tested years" in summary
    assert "The two scores favor different models" in summary
    summary = text(discharge_page.result_takeaway(payload(selected=1.6, selected_rmse=3.5)))
    assert "The two scores favor different models" not in summary
    assert "Lowest average error: Trees: original" in summary


def test_takeaway_does_not_invent_a_disagreement_when_one_model_ties():
    summary = text(discharge_page.result_takeaway(payload(selected=1.4)))
    assert "effectively unchanged" in summary
    assert "The two scores favor different models" not in summary
    assert "Lowest average error: Trees: original, Trees: history + SWE" in summary


def test_no_extras_compares_original_with_yesterday_and_empty_state_is_helpful():
    summary = text(discharge_page.result_takeaway(payload(selected=None)))
    assert "No extra inputs selected" in summary
    assert "24.3% lower compared with Yesterday's flow" in summary
    assert "cannot separate their effects" not in summary
    assert "Run evaluation" in text(discharge_page.result_takeaway(None))


def test_zero_reference_error_does_not_produce_an_infinite_percentage():
    result = payload(original=0)
    summary = text(discharge_page.result_takeaway(result))
    assert "reference made no error" in summary
    assert "inf%" not in summary
    metrics = discharge_page._frame(result, "metrics")
    tables = discharge_page.score_tables(metrics.loc[metrics.grouping.eq("Overall")], MODEL_NAMES)
    main_table = tables.children[0].children
    rows = main_table.children[1].children
    assert all(row.children[-1].children == "—" for row in rows)


def test_table_converts_skill_to_percent_and_moves_nse_into_details():
    result = payload()
    metrics = discharge_page._frame(result, "metrics")
    overall = metrics.loc[metrics.grouping.eq("Overall")]
    tables = discharge_page.score_tables(overall, MODEL_NAMES)
    main, details = tables.children
    assert "Average error reduction vs. original (%)" in text(main)
    assert "+14.3%" in text(main)
    assert "NSE" not in text(main)
    assert details.children[0].children == "More about these scores"
    assert "NSE" in text(details)
    assert "not the chance of a correct prediction" in text(details)
    assert getattr(details, "open", False) is False
    header = main.children.children[0].children.children[3]
    assert text(header) == "Average daily error (MAE) [m³/s]"
    assert header.title


@pytest.mark.parametrize(
    ("grouping", "group", "expected"),
    [
        ("Year", "2021", "2021–2022"),
        ("Season", "DJF", "Winter (Dec–Feb)"),
        ("Season", "JJA", "Summer (Jun–Aug)"),
        ("Flow", "Low", "Low flow"),
        ("Overall", "All", "All compared days"),
    ],
)
def test_score_groups_use_plain_language(grouping, group, expected):
    assert discharge_page._group_label(grouping, group) == expected


def test_browsing_does_not_change_takeaway_or_recompute_scores():
    result = payload()
    before = json.dumps(result)
    overall = discharge_page.update_results(result, None)
    yearly = discharge_page.update_results(result, None, "Year")
    assert len(overall) == 6
    assert text(overall[-1]) == text(yearly[-1])
    assert json.dumps(result) == before
