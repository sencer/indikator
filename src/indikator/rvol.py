"""Relative Volume (RVOL) indicator module.

This module calculates relative volume, which measures current trading volume
relative to the average volume over a lookback period.
"""

from typing import cast

from datawarden import (
  Datetime,
  Finite,
  Index,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import Ge, Gt, Hyper, Le, LogScale, Powers, Suggested, configurable
import numpy as np
import pandas as pd

from indikator._constants import DEFAULT_EPSILON, DEFAULT_MIN_SAMPLES
from indikator._results import IndicatorResult
from indikator.numba.intraday import (
  compute_intraday_mean_numba,
  compute_intraday_mean_rolling_numba,
  time_to_key,
  timestamps_to_ns,
)
from indikator.numba.sma import compute_sma_numba
from indikator.utils import to_numpy

__all__ = ["rvol", "rvol_intraday"]


@configurable
@validate
def rvol(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  window: Hyper[int, Ge[2], Suggested[Le[160]]] = 14,
  epsilon: Hyper[float, Gt[0.0], Suggested[LogScale, Powers[10, -12, -6]]] = (
    DEFAULT_EPSILON
  ),
) -> IndicatorResult:
  """Calculate Relative Volume (RVOL) using simple moving average.

  Measures current volume relative to average volume over a rolling window.

  Formula:
  RVOL = Volume / SMA(Volume, window)

  Interpretation:
  - RVOL > 1.0: Above-average volume
  - RVOL > 2.0: High volume spike
  - RVOL < 1.0: Below-average volume

  Args:
    data: Volume Series
    window: Rolling window size (default: 14)
    epsilon: Small value to prevent division by zero

  Returns:
    IndicatorResult(index, rvol)
  """
  vol_arr = to_numpy(data)
  sma_arr = compute_sma_numba(vol_arr, window)

  rvol_values = np.ones_like(vol_arr)  # Default to 1.0

  # Valid mask where SMA > epsilon
  # (and handle NaNs in SMA due to window)
  valid_sma = (sma_arr > epsilon) & ~np.isnan(sma_arr) & ~np.isnan(vol_arr)

  rvol_values[valid_sma] = vol_arr[valid_sma] / sma_arr[valid_sma]

  return IndicatorResult(data_index=data.index, value=rvol_values, name="rvol")


@configurable
@validate
def rvol_intraday(
  data: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
  lookback_days: Hyper[int | None, Suggested[Ge[1], Le[252]]] = None,
  min_samples: Hyper[int, Ge[1], Suggested[Le[160]]] = DEFAULT_MIN_SAMPLES,
  epsilon: Hyper[float, Gt[0.0], Suggested[LogScale, Powers[10, -12, -6]]] = (
    DEFAULT_EPSILON
  ),
) -> IndicatorResult:
  """Calculate intraday RVOL based on time-of-day historical averages.

  Compares current volume to the historical average volume for that specific
  time of day (e.g., 10:30 AM today vs. all previous 10:30 AM bars).

  Formula:
  RVOL = Volume / AvgVolume(TimeOfDay)

  Features:
  - Accounts for natural intraday volume patterns
  - Configurable lookback period

  Args:
    data: Series (e.g., volume) with DatetimeIndex
    lookback_days: Number of days to look back
    min_samples: Minimum observations required
    epsilon: Small value to prevent division by zero

  Returns:
    IndicatorResult(index, rvol)
  """

  vol_arr = to_numpy(data)
  dt_index = cast("pd.DatetimeIndex", data.index)
  time_keys = time_to_key(dt_index)

  # Compute intraday mean using Numba kernel
  if lookback_days is not None:
    lookback_ns = int(pd.Timedelta(days=lookback_days).value)
    avg_arr = compute_intraday_mean_rolling_numba(
      vol_arr, time_keys, timestamps_to_ns(dt_index), lookback_ns, min_samples
    )
  else:
    avg_arr = compute_intraday_mean_numba(vol_arr, time_keys, min_samples)

  # Calculate RVOL with division by zero protection
  rvol_values = np.ones_like(vol_arr)
  valid_avg = (avg_arr > epsilon) & ~np.isnan(avg_arr) & ~np.isnan(vol_arr)
  rvol_values[valid_avg] = vol_arr[valid_avg] / avg_arr[valid_avg]

  return IndicatorResult(data_index=data.index, value=rvol_values, name="rvol")
