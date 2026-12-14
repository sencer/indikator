"""Raw NumPy indicator entry points.

These functions intentionally skip validation, Pandas index handling, and result
wrapping. They are for trusted hot paths where callers already have contiguous
``float64`` arrays and want the kernel outputs directly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from indikator._constants import DEFAULT_EPSILON, DEFAULT_MIN_SAMPLES
from indikator.numba.atr import compute_atr_numba
from indikator.numba.bollinger import compute_bollinger_basic_numba
from indikator.numba.ibs import compute_ibs_numba
from indikator.numba.intraday import (
  compute_intraday_mean_numba,
  compute_intraday_mean_std_numba,
)
from indikator.numba.momentum import compute_mfi_numba
from indikator.numba.rolling import compute_midprice_numba, compute_minmax_numba
from indikator.numba.rsi import compute_rsi_numba
from indikator.numba.sma import compute_sma_numba
from indikator.numba.stats import compute_stddev_numba, compute_var_numba
from indikator.numba.stoch import compute_stoch_numba
from indikator.numba.vwap import compute_vwap_parallel_numba
from indikator.numba.wma import compute_wma_numba
from indikator.numba.zscore import compute_zscore_numba

if TYPE_CHECKING:
  from numpy.typing import NDArray

__all__ = [
  "atr_raw",
  "bollinger_bands_raw",
  "ibs_raw",
  "mfi_raw",
  "midprice_raw",
  "minmax_raw",
  "rsi_raw",
  "rvol_intraday_raw",
  "rvol_raw",
  "sma_raw",
  "stddev_raw",
  "stoch_raw",
  "var_raw",
  "vwap_raw",
  "wma_raw",
  "zscore_intraday_raw",
  "zscore_raw",
]


def sma_raw(data: NDArray[np.float64], period: int = 20) -> NDArray[np.float64]:
  """Calculate SMA from a trusted NumPy array."""
  return compute_sma_numba(data, period)


def rsi_raw(
  data: NDArray[np.float64],
  window: int = 14,
  epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
  """Calculate RSI from a trusted NumPy array."""
  return compute_rsi_numba(data, window, epsilon)


def ibs_raw(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
) -> NDArray[np.float64]:
  """Calculate IBS from trusted NumPy arrays."""
  return compute_ibs_numba(high, low, close)


def atr_raw(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  period: int = 14,
) -> NDArray[np.float64]:
  """Calculate ATR from trusted NumPy arrays."""
  return compute_atr_numba(high, low, close, period)


def wma_raw(data: NDArray[np.float64], period: int = 20) -> NDArray[np.float64]:
  """Calculate WMA from a trusted NumPy array."""
  return compute_wma_numba(data, period)


def stoch_raw(  # noqa: PLR0913, PLR0917
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  k_period: int = 14,
  k_slowing: int = 3,
  d_period: int = 3,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
  """Calculate Stochastic Oscillator from trusted NumPy arrays."""
  return compute_stoch_numba(high, low, close, k_period, k_slowing, d_period)


def minmax_raw(
  data: NDArray[np.float64], period: int = 30
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
  """Calculate rolling min and max from a trusted NumPy array."""
  return compute_minmax_numba(data, period)


def midprice_raw(
  high: NDArray[np.float64], low: NDArray[np.float64], period: int = 30
) -> NDArray[np.float64]:
  """Calculate MIDPRICE from trusted NumPy arrays."""
  return compute_midprice_numba(high, low, period)


def mfi_raw(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  volume: NDArray[np.float64],
  period: int = 14,
) -> NDArray[np.float64]:
  """Calculate Money Flow Index from trusted NumPy arrays."""
  return compute_mfi_numba(high, low, close, volume, period)


def vwap_raw(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  volume: NDArray[np.float64],
  reset_indices: NDArray[np.int64] | None = None,
) -> NDArray[np.float64]:
  """Calculate VWAP from trusted NumPy arrays.

  Args:
    reset_indices: Session start indices. ``None`` means one continuous session.
  """
  if reset_indices is None:
    reset_indices = np.array([0], dtype=np.int64)
  return compute_vwap_parallel_numba(high, low, close, volume, reset_indices)


def bollinger_bands_raw(
  data: NDArray[np.float64], window: int = 20, num_std: float = 2.0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
  """Calculate Bollinger Bands from a trusted NumPy array.

  Returns ``(upper, middle, lower)`` to match the public result object fields.
  """
  middle, upper, lower = compute_bollinger_basic_numba(data, window, num_std)
  return upper, middle, lower


def stddev_raw(
  data: NDArray[np.float64], period: int = 5, nbdev: float = 1.0
) -> NDArray[np.float64]:
  """Calculate rolling standard deviation from a trusted NumPy array."""
  return compute_stddev_numba(data, period, nbdev)


def var_raw(
  data: NDArray[np.float64], period: int = 5, nbdev: float = 1.0
) -> NDArray[np.float64]:
  """Calculate rolling variance from a trusted NumPy array."""
  return compute_var_numba(data, period, nbdev)


def zscore_raw(data: NDArray[np.float64], period: int = 20) -> NDArray[np.float64]:
  """Calculate rolling z-score from a trusted NumPy array."""
  return compute_zscore_numba(data, period)


def rvol_raw(
  volume: NDArray[np.float64],
  window: int = 14,
  epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
  """Calculate RVOL from a trusted NumPy array."""
  sma_volume = compute_sma_numba(volume, window)
  out = np.ones_like(volume)
  valid = (sma_volume > epsilon) & ~np.isnan(sma_volume) & ~np.isnan(volume)
  out[valid] = volume[valid] / sma_volume[valid]
  return out


def rvol_intraday_raw(
  volume: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  min_samples: int = DEFAULT_MIN_SAMPLES,
  epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
  """Calculate time-of-day RVOL from trusted arrays.

  ``time_keys`` must be seconds since midnight, typically produced by
  ``indikator.numba.intraday.time_to_key``.
  """
  avg = compute_intraday_mean_numba(volume, time_keys, min_samples)
  out = np.ones_like(volume)
  valid = (avg > epsilon) & ~np.isnan(avg) & ~np.isnan(volume)
  out[valid] = volume[valid] / avg[valid]
  return out


def zscore_intraday_raw(
  data: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  min_samples: int = DEFAULT_MIN_SAMPLES,
  epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
  """Calculate time-of-day z-score from trusted arrays."""
  mean, std = compute_intraday_mean_std_numba(data, time_keys, min_samples)
  out = np.zeros(len(data), dtype=np.float64)
  valid = std > epsilon
  out[valid] = (data[valid] - mean[valid]) / std[valid]
  return out
