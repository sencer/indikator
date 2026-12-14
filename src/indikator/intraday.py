"""Intraday aggregation utilities.

This module provides functions for computing time-of-day based aggregations,
useful for indicators that need to account for intraday seasonality patterns.
"""

from collections.abc import Callable
from typing import Any, Literal, cast

from datawarden import (
  Datetime,
  Index,
  NotEmpty,
  Validated,
  validate,
)
import pandas as pd

from indikator._constants import DEFAULT_MIN_SAMPLES
from indikator._results import IndicatorResult, IntradayStatsResult
from indikator.utils import to_numpy

# Optimized aggregation functions (use these for best performance)
AggFunc = Literal["mean", "std", "median", "min", "max"]

__all__ = ["intraday_aggregate", "intraday_stats"]


def _prepare_time_slots(data: pd.Series) -> pd.DataFrame:
  """Prepare a DataFrame with time-of-day slot column."""
  dt_index = cast("pd.DatetimeIndex", data.index)
  df = data.to_frame(name="__indikator_value__")
  df["__indikator_time_slot__"] = dt_index.time
  return df


_AGG_METHOD_BY_FUNC: dict[object, str] = {
  "mean": "mean",
  pd.Series.mean: "mean",
  "std": "std",
  pd.Series.std: "std",
  "median": "median",
  pd.Series.median: "median",
  "max": "max",
  pd.Series.max: "max",
  "min": "min",
  pd.Series.min: "min",
}


def _apply_agg(
  win: Any,  # noqa: ANN401
  agg_func: AggFunc | Callable[[pd.Series], float],
) -> pd.Series:
  method_name = _AGG_METHOD_BY_FUNC.get(agg_func)
  if method_name is not None:
    return cast("pd.Series", getattr(win, method_name)())
  return cast("pd.Series", win.apply(agg_func, raw=False))


@validate
def intraday_aggregate(
  data: Validated[pd.Series[float], Index(Datetime), NotEmpty],
  agg_func: AggFunc | Callable[[pd.Series], float],
  lookback_days: int | None = None,
  min_samples: int = DEFAULT_MIN_SAMPLES,
) -> IndicatorResult:
  """Generic intraday aggregation by time-of-day.

  For each bar, aggregates historical values for that specific time of day
  using a custom aggregation function (mean, std, median, etc.).

  Args:
    data: Series with DatetimeIndex
    agg_func: Aggregation function name ("mean", "std") or callable
    lookback_days: Days to look back (None = all history)
    min_samples: Minimum observations required before calculating aggregate (NaN until met)

  Returns:
    Series with aggregated values for each bar's time slot
  """
  lookback_data = _prepare_time_slots(data)
  window = pd.Timedelta(days=lookback_days) if lookback_days is not None else None

  def _apply_window(group: pd.Series) -> pd.Series:
    if window is not None:
      return _apply_agg(
        group.rolling(window, min_periods=min_samples, closed="left"), agg_func
      )
    return _apply_agg(group.expanding(min_periods=min_samples), agg_func).shift(1)

  agg_values = lookback_data.groupby(  # pyright: ignore[reportUnknownMemberType]
    "__indikator_time_slot__", group_keys=False
  )["__indikator_value__"].transform(_apply_window)

  return IndicatorResult(
    data_index=data.index,
    value=to_numpy(agg_values),
    name="intraday_aggregate",
  )


@validate
def intraday_stats(
  data: Validated[pd.Series[float], Index(Datetime), NotEmpty],
  lookback_days: int | None = None,
  min_samples: int = DEFAULT_MIN_SAMPLES,
) -> IntradayStatsResult:
  """Compute both mean and std by time-of-day in a single pass.

  More efficient than calling intraday_aggregate twice when both
  statistics are needed (e.g., for z-score calculation).

  Args:
    data: Series with DatetimeIndex
    lookback_days: Days to look back (None = all history)
    min_samples: Minimum observations required before calculating aggregate (NaN until met)

  Returns:
    Tuple of (mean_series, std_series)
  """
  lookback_data = _prepare_time_slots(data)

  grouped = lookback_data.groupby(  # pyright: ignore[reportUnknownMemberType]
    "__indikator_time_slot__", group_keys=False
  )["__indikator_value__"]

  if lookback_days is not None:
    window = pd.Timedelta(days=lookback_days)
    mean_values = grouped.transform(  # pyright: ignore[reportUnknownMemberType]
      lambda g: g.rolling(window, min_periods=min_samples, closed="left").mean()
    )
    std_values = grouped.transform(  # pyright: ignore[reportUnknownMemberType]
      lambda g: g.rolling(window, min_periods=min_samples, closed="left").std()
    )
  else:
    mean_values = grouped.transform(  # pyright: ignore[reportUnknownMemberType]
      lambda g: g.expanding(min_periods=min_samples).mean().shift(1)
    )
    std_values = grouped.transform(  # pyright: ignore[reportUnknownMemberType]
      lambda g: g.expanding(min_periods=min_samples).std().shift(1)
    )

  return IntradayStatsResult(
    data_index=data.index,
    mean=to_numpy(mean_values),
    std=to_numpy(std_values),
  )
