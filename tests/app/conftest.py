import shutil

import pytest
from conftest import Clock, Routes, copy_project_catalog, make_smhi_provider

from kalix.context import open_context
from kalix.core.config import load_config
from kalix.services import sync_and_prepare

from .data import serve_app_data


@pytest.fixture
def served(project, routes):
    serve_app_data(project, routes)
    return routes


@pytest.fixture
def context(project, smhi):
    context = open_context(project, providers={"smhi": smhi})
    try:
        yield context
    finally:
        context.close()


@pytest.fixture(scope="session")
def synced_snapshot(tmp_path_factory):
    project = copy_project_catalog(tmp_path_factory.mktemp("synced-app"))
    routes = Routes()
    serve_app_data(project, routes)
    provider = make_smhi_provider(routes, Clock())
    context = open_context(project, providers={"smhi": provider})
    try:
        reports, prepared = sync_and_prepare(context, context.catalog.series)
        assert all(report.ok for report in reports), [report.summary() for report in reports]
        assert prepared
    finally:
        # Close DuckDB before copying so committed changes are in the database file.
        context.close()
    return context.config.db_path


@pytest.fixture
def synced(project, smhi, synced_snapshot):
    config = load_config(project)
    # Each test owns its database. These tests read stored observations, so the raw archive
    # from the initial sync does not need to be copied.
    config.db_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(synced_snapshot, config.db_path)
    context = open_context(config=config, providers={"smhi": smhi})
    try:
        yield context
    finally:
        context.close()
