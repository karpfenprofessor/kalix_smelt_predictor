"""Historical, one-day discharge estimates and chronological validation (no I/O).

Today's rain/melt are known retrospectively; yesterday's *observed* discharge
is supplied afresh each day. These are not recursive or weather forecasts.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.ensemble import HistGradientBoostingRegressor

MODEL_NAMES = {
    "persistence": "Yesterday's flow",
    "routing": "Rain/melt routing",
    "trees": "Trees: original",
    "trees_flow": "Trees: flow + season",
    "trees_selected": "Trees: selected features",
}
LAG_BINS = ((0, 0), (1, 2), (3, 6), (7, 13), (14, 29))
BASE_FEATURES = ["previous_discharge", "season_sin", "season_cos"]
WATER_FEATURES = [
    f"{source}_{first}_{last}" for source in ("rain", "melt") for first, last in LAG_BINS
]
ROUTING_FEATURES = ["previous_discharge", *WATER_FEATURES]
MODEL_VERSION = 3
TREE_SETTINGS = {
    "max_iter": 100,
    "max_leaf_nodes": 8,
    "max_depth": 3,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": False,
    "random_state": 0,
}


@dataclass(frozen=True)
class TreeFeatures:
    """Two optional feature groups; all existing inputs and tree settings stay fixed."""

    discharge_history: bool = False
    remaining_snow: bool = False

    @property
    def columns(self) -> list[str]:
        columns = (
            ["discharge_lag_2", "discharge_lag_3", "discharge_lag_7"]
            if self.discharge_history
            else []
        )
        return [*columns, "previous_swe_mm"] if self.remaining_snow else columns

    @property
    def label(self) -> str:
        groups = []
        if self.discharge_history:
            groups.append("history")
        if self.remaining_snow:
            groups.append("SWE")
        return f"Trees: {' + '.join(groups)}" if groups else MODEL_NAMES["trees"]


ORIGINAL_TREE_FEATURES = TreeFeatures()


@dataclass
class DischargeResult:
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    folds: pd.DataFrame
    responses: pd.DataFrame
    metadata: dict


@dataclass
class FittedDischargeModel:
    """Reusable fitted state; persistence format/versioning belongs to services."""

    model: str
    features: tuple[str, ...]
    estimator: np.ndarray | HistGradientBoostingRegressor
    metadata: dict

    def predict(self, features: pd.DataFrame) -> pd.Series:
        """Estimate from named features, without requiring today's target discharge."""
        x = features.loc[:, list(self.features)]
        if not np.isfinite(x.to_numpy(dtype=float)).all():
            raise ValueError("Prediction features must be complete and finite.")
        if self.model == "routing":
            predicted = self.estimator[0] + x.to_numpy() @ self.estimator[1:]
        else:
            predicted = self.estimator.predict(x)
        return pd.Series(np.maximum(0, predicted), index=x.index, name=self.model)


def _fit_model(
    train: pd.DataFrame, model: str, tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES
) -> FittedDischargeModel:
    if model == "routing":
        features = ROUTING_FEATURES
        estimator = _fit_routing(train)
    elif model in ("trees", "trees_flow", "trees_selected"):
        features = BASE_FEATURES if model == "trees_flow" else [*BASE_FEATURES, *WATER_FEATURES]
        if model == "trees_selected":
            features = [*features, *tree_features.columns]
        estimator = HistGradientBoostingRegressor(**TREE_SETTINGS)
        estimator.fit(train[features], train.discharge_m3_s)
    else:
        raise ValueError("Select rain/melt routing or boosted trees.")
    return FittedDischargeModel(model, tuple(features), estimator, {})


def fit_discharge(
    frame: pd.DataFrame,
    model: str,
    *,
    min_train_days: int = 600,
    tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES,
) -> FittedDischargeModel:
    """Fit the selected final model on every eligible day, including former test years.

    Partial years are included. No in-sample scores are produced or substituted
    for independent held-out evaluation.
    """
    if model not in ("routing", "trees", "trees_selected"):
        raise ValueError("Select rain/melt routing, original trees, or selected-feature trees.")
    if model != "trees_selected":
        tree_features = ORIGINAL_TREE_FEATURES
    elif not tree_features.columns:
        raise ValueError("Selected-feature trees require at least one extra feature group.")
    if min_train_days < 60:
        raise ValueError("At least 60 eligible training days are required.")
    data = discharge_features(frame, tree_features=tree_features)
    train = data.loc[data.eligible]
    if len(train) < min_train_days:
        raise ValueError(f"Final fitting needs at least {min_train_days} eligible training days.")
    fitted = _fit_model(train, model, tree_features)
    fitted.metadata = {
        "version": MODEL_VERSION,
        "model": model,
        "features": list(fitted.features),
        "tree_features": asdict(tree_features),
        "model_label": tree_features.label if model == "trees_selected" else MODEL_NAMES[model],
        "start": str(data.index.min().date()),
        "end": str(data.index.max().date()),
        "train_start": str(train.index.min().date()),
        "train_end": str(train.index.max().date()),
        "train_days": len(train),
        "input_days": len(data),
        "excluded_input_days": int((~data.eligible).sum()),
        "precipitation_affected_days": int(train.precipitation_affected.sum()),
        "min_train_days": min_train_days,
        "lag_bins": [list(bounds) for bounds in LAG_BINS],
        "tree_settings": TREE_SETTINGS.copy() if model.startswith("trees") else None,
        "purpose": "Final fit on all eligible days; no independent scores from this fit.",
    }
    return fitted


def discharge_features(
    frame: pd.DataFrame, *, tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES
) -> pd.DataFrame:
    """Reindex before shifting: a missing calendar day must never become yesterday.

    All models share the full model's eligibility mask. Missing discharge is never
    filled. Rain/melt means require every day in each lag bin.
    """
    required = ["discharge_m3_s", "rain_mm", "melt_mm", "precipitation_missing"]
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError(
            "Saved rain, melt, observed discharge and precipitation flags are required."
        )
    if tree_features.remaining_snow and "swe_mm" not in frame.columns:
        raise ValueError("Saved catchment SWE is required when remaining snow is enabled.")
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.has_duplicates:
        raise ValueError("Discharge inputs need a unique daily DatetimeIndex.")
    if frame.index.tz is not None or not frame.index.equals(frame.index.normalize()):
        raise ValueError("Discharge inputs must use timezone-free daily dates.")
    data = frame.sort_index().reindex(pd.date_range(frame.index.min(), frame.index.max()))
    values = data[required[:3]].astype(float)
    if np.isinf(values.to_numpy()).any() or (values < 0).any().any():
        raise ValueError("Discharge, rain and melt must be finite nonnegative values or missing.")
    output = values.copy()
    output["previous_discharge"] = values.discharge_m3_s.shift(1)
    for lag in (2, 3, 7):
        output[f"discharge_lag_{lag}"] = values.discharge_m3_s.shift(lag)
    if "swe_mm" in data.columns:
        swe = data.swe_mm.astype(float)
        if tree_features.remaining_snow and (np.isinf(swe.to_numpy()).any() or (swe < 0).any()):
            raise ValueError("SWE must be finite nonnegative values or missing.")
        output["previous_swe_mm"] = swe.shift(1)
    phase = 2 * np.pi * (data.index.day_of_year - 1) / 365.2425
    output["season_sin"] = np.sin(phase)
    output["season_cos"] = np.cos(phase)
    for source in ("rain", "melt"):
        for first, last in LAG_BINS:
            output[f"{source}_{first}_{last}"] = (
                values[f"{source}_mm"].shift(first).rolling(last - first + 1).mean()
            )
    output["precipitation_missing"] = data.precipitation_missing.fillna(True).astype(bool)
    output["precipitation_affected"] = (
        output.precipitation_missing.rolling(30, min_periods=1).max().astype(bool)
    )
    output["winter_start_year"] = data.index.year - (data.index.month < 8).astype(int)
    output["eligible"] = (
        output[["discharge_m3_s", *BASE_FEATURES, *WATER_FEATURES, *tree_features.columns]]
        .notna()
        .all(axis=1)
    )
    return output.rename_axis("date")


def _fit_routing(train: pd.DataFrame) -> np.ndarray:
    """Nonnegative distributed-lag regression with bounded flow persistence.

    Q[t] = intercept + a*observed_Q[t-1] + sum(b_j*mean(water in lag bin j)).
    A small number of lag bins avoids fitting thirty independent daily weights.
    Column scaling improves the bounded least-squares conditioning.
    """
    x = np.column_stack([np.ones(len(train)), train[ROUTING_FEATURES].to_numpy()])
    scale = np.maximum(np.sqrt(np.mean(x**2, axis=0)), 1.0)
    upper = np.full(x.shape[1], np.inf)
    upper[1] = scale[1]  # 0 <= a <= 1 in the unscaled model
    fit = lsq_linear(x / scale, train.discharge_m3_s.to_numpy(), bounds=(0, upper))
    if not fit.success:
        raise ValueError(f"Routing fit failed: {fit.message}")
    return fit.x / scale


def _routing_response(coefficients: np.ndarray, year: int) -> list[dict]:
    """Response to 1 mm, including the fitted autoregressive tail (90 days).

    An empirical association, not a causal attribution or a water-balance model.
    Each fold's response is fitted using only that fold's earlier training data.
    """
    rows = []
    for source_index, source in enumerate(("rain", "melt")):
        direct = np.zeros(90)
        offset = 2 + source_index * len(LAG_BINS)
        for i, (first, last) in enumerate(LAG_BINS):
            direct[first : last + 1] = coefficients[offset + i] / (last - first + 1)
        response = 0.0
        for lag, value in enumerate(direct):
            response = coefficients[1] * response + value
            rows.append(
                {"winter_start_year": year, "source": source, "lag": lag, "response": response}
            )
    return rows


def score_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Paired scores overall, by held-out year, season, and training-defined flow class."""
    groups = [("Overall", "All", predictions)]
    for column, title in (
        ("winter_start_year", "Year"),
        ("season", "Season"),
        ("flow_class", "Flow"),
    ):
        groups.extend((title, str(label), group) for label, group in predictions.groupby(column))
    rows = []
    for grouping, group_name, group in groups:
        observed = group.discharge_m3_s.to_numpy()
        baseline_mae = np.mean(np.abs(group.persistence.to_numpy() - observed))
        original_mae = np.mean(np.abs(group.trees.to_numpy() - observed))
        denominator = np.sum((observed - observed.mean()) ** 2)
        for model in MODEL_NAMES:
            if model not in group.columns:
                continue
            error = group[model].to_numpy() - observed
            mae = float(np.mean(np.abs(error)))
            rows.append(
                {
                    "grouping": grouping,
                    "group": group_name,
                    "model": model,
                    "days": len(group),
                    "precipitation_affected_days": int(group.precipitation_affected.sum()),
                    "mae": mae,
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "bias": float(error.mean()),
                    "nse": float(1 - np.sum(error**2) / denominator) if denominator > 0 else None,
                    "mae_skill": float(1 - mae / baseline_mae) if baseline_mae > 0 else None,
                    "original_mae_skill": (
                        float(1 - mae / original_mae) if original_mae > 0 else None
                    ),
                }
            )
    return pd.DataFrame(rows)


def evaluate_discharge(
    frame: pd.DataFrame,
    *,
    min_train_days: int = 600,
    test_years: int | None = 5,
    tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES,
) -> DischargeResult:
    """Expanding training window, held-out complete August–July calendar years.

    No tuning or random validation split: tree complexity is fixed in advance.
    Flow classes use each fold's training target tertiles, not held-out targets.
    """
    if min_train_days < 60:
        raise ValueError("At least 60 eligible training days are required.")
    if test_years is not None and (
        not isinstance(test_years, int) or isinstance(test_years, bool) or test_years < 1
    ):
        raise ValueError("Test years must be a positive integer or None for all eligible years.")
    data = discharge_features(frame, tree_features=tree_features)
    eligible = data.loc[data.eligible]
    candidates = []
    for year in sorted(data.winter_start_year.unique()):
        start, end = pd.Timestamp(year, 8, 1), pd.Timestamp(year + 1, 7, 31)
        if start < data.index.min() or end > data.index.max():
            continue
        train = eligible.loc[eligible.index < start]
        test = eligible.loc[start:end]
        if len(train) < min_train_days or test.empty:
            continue
        candidates.append((int(year), start, end))
    selected = candidates[-test_years:] if test_years is not None else candidates
    predictions, folds, responses = [], [], []
    for year, start, end in selected:
        train = eligible.loc[eligible.index < start]
        test = eligible.loc[start:end]
        predicted = test[
            [
                "discharge_m3_s",
                "rain_mm",
                "melt_mm",
                "winter_start_year",
                "precipitation_missing",
                "precipitation_affected",
            ]
        ].copy()
        predicted["persistence"] = test.previous_discharge
        routing = _fit_model(train, "routing")
        coefficients = routing.estimator
        predicted["routing"] = routing.predict(test)
        for model in ("trees", "trees_flow"):
            predicted[model] = _fit_model(train, model).predict(test)
        if tree_features.columns:
            predicted["trees_selected"] = _fit_model(
                train, "trees_selected", tree_features
            ).predict(test)
        predicted["season"] = [
            ("DJF", "MAM", "JJA", "SON")[(month % 12) // 3] for month in test.index.month
        ]
        low, high = train.discharge_m3_s.quantile([1 / 3, 2 / 3])
        predicted["flow_class"] = np.where(
            test.discharge_m3_s <= low,
            "Low",
            np.where(test.discharge_m3_s <= high, "Medium", "High"),
        )
        predictions.append(predicted)
        folds.append(
            {
                "winter_start_year": int(year),
                "train_start": str(train.index.min().date()),
                "train_end": str(train.index.max().date()),
                "train_days": len(train),
                "test_start": str(start.date()),
                "test_end": str(end.date()),
                "test_days": len(test),
                "excluded_test_days": (end - start).days + 1 - len(test),
                "precipitation_affected_days": int(test.precipitation_affected.sum()),
                "flow_persistence": float(coefficients[1]),
                "routing_intercept": float(coefficients[0]),
                "low_flow_threshold": float(low),
                "high_flow_threshold": float(high),
            }
        )
        responses.extend(_routing_response(coefficients, int(year)))
    if not predictions:
        raise ValueError(
            f"No rolling test year available. Need {min_train_days} eligible earlier training "
            "days plus a complete August–July calendar year with eligible test days. "
            "Every estimate needs observed discharge today and yesterday and 30 days of rain/melt."
        )
    held_out = pd.concat(predictions).sort_index()
    return DischargeResult(
        predictions=held_out,
        metrics=score_predictions(held_out),
        folds=pd.DataFrame(folds),
        responses=pd.DataFrame(responses),
        metadata={
            "version": MODEL_VERSION,
            "start": str(data.index.min().date()),
            "end": str(data.index.max().date()),
            "input_days": len(data),
            "eligible_days": int(data.eligible.sum()),
            "excluded_input_days": int((~data.eligible).sum()),
            "held_out_days": len(held_out),
            "min_train_days": min_train_days,
            "test_year_limit": test_years,
            "evaluation_scope": (
                f"Latest {test_years} years" if test_years is not None else "All eligible years"
            ),
            "available_test_years": [year for year, _, _ in candidates],
            "evaluated_years": [year for year, _, _ in selected],
            "fewer_years_than_requested": test_years is not None and len(selected) < test_years,
            "lag_days": 30,
            "tree_features": asdict(tree_features),
            "selected_tree_label": tree_features.label,
            "tree_max_iter": 100,
            "tree_max_depth": 3,
            "tree_max_leaf_nodes": 8,
            "tree_min_samples_leaf": 20,
            "tree_l2_regularization": 1.0,
            "seed": 0,
        },
    )
