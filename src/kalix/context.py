"""Wiring of configuration, store, providers, and sync service for CLI and app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from kalix.core.config import AppConfig, Catalog, load_config
from kalix.providers import DataProvider, create_provider
from kalix.providers.copernicus import fetch_dem_window
from kalix.providers.smhi import SmhiProvider
from kalix.providers.smhi.forecast import SmhiForecastProvider
from kalix.storage import RawArchive, TimeSeriesStore
from kalix.sync import SyncService


@dataclass
class AppContext:
    config: AppConfig
    store: TimeSeriesStore
    sync: SyncService

    @property
    def catalog(self) -> Catalog:
        return self.config.catalog

    def close(self) -> None:
        self.store.close()


def open_context(
    root: str | Path | None = None,
    *,
    providers: dict[str, DataProvider] | None = None,
    config: AppConfig | None = None,
    dem_fetch=None,
    forecast_provider: SmhiForecastProvider | None = None,
) -> AppContext:
    config = config or load_config(root)
    store = TimeSeriesStore(config.db_path)
    if providers is None:
        dem_fetch = dem_fetch or fetch_dem_window  # injected providers imply an offline setup
        names = {spec.provider for spec in config.catalog.series}
        providers = {name: create_provider(name) for name in names}
    smhi = providers.get("smhi")
    if forecast_provider is None and isinstance(smhi, SmhiProvider):
        forecast_provider = SmhiForecastProvider(smhi.client)
    sync = SyncService(
        store,
        providers,
        RawArchive(config.raw_dir),
        archive_refresh_days=config.catalog.archive_refresh_days,
        dem_fetch=dem_fetch,
        forecast_provider=forecast_provider,
    )
    sync.register(config.catalog.series)
    return AppContext(config=config, store=store, sync=sync)
