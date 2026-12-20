"""Command line: ``kalix init | sync | status | reparse | rebuild-catchments | export | app``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from kalix.context import AppContext, open_context
from kalix.providers import ProviderError
from kalix.services import prepare_all, sync_and_prepare
from kalix.storage import StoreLockedError


def _series_keys(value: str | None) -> list[str]:
    return [key.strip() for key in value.split(",") if key.strip()] if value else []


def cmd_init(context: AppContext, _args) -> int:
    print(f"Database: {context.config.db_path}")
    print(f"Registered {len(context.catalog.series)} series from config/catalog.toml:")
    for spec in context.catalog.series:
        print(f"  {spec.alias:32} {spec.series_id}")
    print("Next: kalix sync")
    return 0


def cmd_sync(context: AppContext, args) -> int:
    specs = context.catalog.select(_series_keys(args.series))
    reports, prepared = sync_and_prepare(
        context, specs, force_full=args.archive, include_forecasts=not args.series
    )
    for report in reports:
        print(report.summary())
    inserted = sum(report.inserted for report in reports)
    updated = sum(report.updated for report in reports)
    print(f"Total: {inserted} inserted, {updated} updated.")
    for item in prepared:
        print(f"Prepared {item.summary()}")
    return 0 if all(report.ok for report in reports) else 1


def cmd_prepare(context: AppContext, args) -> int:
    reports = prepare_all(context, args.start, args.end)
    if not reports:
        print("No preparation configured ([preparation] in config/catalog.toml).")
        return 0
    for item in reports:
        print(item.summary())
    return 0


def cmd_status(context: AppContext, _args) -> int:
    table = context.store.series_table()
    if table.empty:
        print("No series registered.")
        return 0
    view = table[
        ["alias", "first_date", "last_date", "rows", "values", "last_full_sync", "last_checked"]
    ].copy()
    for column in ("first_date", "last_date"):
        view[column] = view[column].dt.strftime("%Y-%m-%d")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(view.to_string(index=False))
        errors = table.loc[table["last_error"].notna(), ["alias", "last_error"]]
        if not errors.empty:
            print("\nLast errors:")
            print(errors.to_string(index=False))
        history = context.store.ingest_history(10)
        if not history.empty:
            print("\nRecent ingests:")
            print(
                history[
                    ["ingest_id", "series_id", "period", "status", "inserted", "updated"]
                ].to_string(index=False)
            )
    return 0


def cmd_reparse(context: AppContext, args) -> int:
    specs = context.catalog.select(_series_keys(args.series))
    reports = context.sync.reparse(specs)
    for report in reports:
        print(
            f"{report.period:18} {report.status:9} {report.inserted:6} inserted "
            f"{report.updated:6} updated {report.error or ''}"
        )
    return 0 if all(report.status != "failed" for report in reports) else 1


def cmd_rebuild_catchments(context: AppContext, _args) -> int:
    reports = context.sync.rebuild_catchments()
    if not reports:
        print("No saved catchments – use kalix sync --archive first.")
    for report in reports:
        print(report.summary())
    return 0 if all(report.error is None for report in reports) else 1


def cmd_export(context: AppContext, args) -> int:
    specs = context.catalog.select(_series_keys(args.series))
    frame = context.store.read_frame(specs, args.start, args.end)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".parquet":
        frame.to_parquet(output)
    elif output.suffix.lower() == ".csv":
        frame.to_csv(output, index_label="date", lineterminator="\n")
    else:
        print("Output must end in .csv or .parquet", file=sys.stderr)
        return 2
    print(f"Wrote {len(frame)} days × {len(specs)} series to {output}")
    return 0


def cmd_app(context: AppContext, args) -> int:
    from kalix.app import create_app

    app = create_app(context)
    print(f"Kalix app on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="kalix", description=__doc__)
    parser.add_argument("--root", type=Path, help="Project directory (default: search upward).")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("init", help="Create the database and register catalog series.")
    sync = commands.add_parser("sync", help="Fetch new data for configured series.")
    sync.add_argument("--series", help="Comma-separated aliases or series ids (default: all).")
    sync.add_argument(
        "--archive",
        action="store_true",
        help="Reload observation archives, catchment boundaries, and elevation data; keep records.",
    )
    commands.add_parser("status", help="Show coverage, sync state, and recent ingests.")
    prepare = commands.add_parser(
        "prepare", help="Rebuild gap-filled temperature series from the store."
    )
    prepare.add_argument(
        "--from", dest="start", help="First day kept (default: stored window, else all data)."
    )
    prepare.add_argument("--to", dest="end", help="Last day kept (default: stored window).")
    reparse = commands.add_parser("reparse", help="Re-apply archived raw payloads.")
    reparse.add_argument("--series", help="Comma-separated aliases or series ids.")
    commands.add_parser(
        "rebuild-catchments",
        help="Rebuild boundary, elevation chart and map bands offline from saved archives.",
    )
    export = commands.add_parser("export", help="Write a wide daily table (.csv or .parquet).")
    export.add_argument("output")
    export.add_argument("--series", help="Comma-separated aliases or series ids.")
    export.add_argument("--start")
    export.add_argument("--end")
    app = commands.add_parser("app", help="Start the Dash web application.")
    app.add_argument("--host", default="127.0.0.1")
    app.add_argument("--port", type=int, default=8050)
    app.add_argument("--debug", action="store_true")
    return parser


COMMANDS = {
    "init": cmd_init,
    "sync": cmd_sync,
    "status": cmd_status,
    "prepare": cmd_prepare,
    "reparse": cmd_reparse,
    "rebuild-catchments": cmd_rebuild_catchments,
    "export": cmd_export,
    "app": cmd_app,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        context = open_context(args.root)
    except (FileNotFoundError, StoreLockedError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    try:
        return COMMANDS[args.command](context, args)
    except (ProviderError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    finally:
        context.close()


if __name__ == "__main__":
    raise SystemExit(main())
