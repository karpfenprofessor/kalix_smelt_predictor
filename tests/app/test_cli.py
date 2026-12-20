import pandas as pd
import pytest

from kalix.cli import main
from kalix.context import open_context

pytestmark = pytest.mark.integration


def test_cli_init_sync_status_export(project, smhi, served, monkeypatch, capsys):
    import kalix.cli

    monkeypatch.setattr(
        kalix.cli, "open_context", lambda root: open_context(root, providers={"smhi": smhi})
    )
    root = ["--root", str(project)]
    assert main([*root, "init"]) == 0
    assert main([*root, "sync"]) == 0
    output = capsys.readouterr().out
    assert "Forecast Nikkaluokta A" in output and "Forecast Tarfala A" in output
    assert "Prepared nikkaluokta_temperature_c" in output
    forecast_calls = sum("snow1g" in url for url in served.calls)
    assert forecast_calls == 2
    assert main([*root, "sync", "--series", "nikkaluokta_temperature_c"]) == 0
    assert sum("snow1g" in url for url in served.calls) == forecast_calls
    assert main([*root, "status"]) == 0
    target = project / "exports" / "kalix.csv"
    assert main([*root, "export", str(target), "--series", "tarfala_temperature_c"]) == 0
    exported = pd.read_csv(target, index_col="date")
    assert list(exported.columns) == [
        "tarfala_temperature_c",
        "tarfala_temperature_c_quality",
        "tarfala_temperature_c_missing",
    ]
    assert main([*root, "export", str(project / "x.txt")]) == 2
    assert main([*root, "sync", "--series", "unknown"]) == 1


def test_cli_forecast_failure_reports_error_without_losing_observations(
    project, smhi, served, monkeypatch, capsys
):
    import kalix.cli

    for url in list(served.responses):
        if "snow1g" in url:
            served[url] = 503
    monkeypatch.setattr(
        kalix.cli, "open_context", lambda root: open_context(root, providers={"smhi": smhi})
    )
    assert main(["--root", str(project), "sync"]) == 1
    output = capsys.readouterr().out
    assert "Forecast Nikkaluokta A (179960): FAILED" in output
    assert "Prepared nikkaluokta_temperature_c" in output
    context = open_context(project, providers={"smhi": smhi})
    try:
        assert not context.store.read_frame(context.catalog.series).empty
    finally:
        context.close()
