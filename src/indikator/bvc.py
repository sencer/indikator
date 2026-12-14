"""BVC (Bulk Volume Classification) indicator module.

This module provides BVC calculation, an order flow approximation that
classifies volume into buy/sell components based on bar structure.
"""

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import configurable
import pandas as pd

from indikator._results import BVCResult
from indikator.numba.bvc import compute_bvc_numba
from indikator.utils import ensure_same_index, to_numpy


@configurable
@validate
def bvc(
  high: Validated[pd.Series[float], Finite, NotEmpty],
  low: Validated[pd.Series[float], Finite, NotEmpty],
  close: Validated[pd.Series[float], Finite, NotEmpty],
  volume: Validated[pd.Series[float], Finite, NotEmpty],
) -> BVCResult:
  """Calculate Bulk Volume Classification (BVC) metrics.

  BVC classifies each bar's volume into buy and sell components using the
  bar's close position within its range (linear interpolation).

  Formula:
  Z = (close - low) / (high - low)
  buy_volume  = volume * Z
  sell_volume = volume * (1 - Z)
  bar_delta   = buy_volume - sell_volume
  cumulative_delta = sum(bar_delta)

  Zero-range bars (high == low) get Z = 0.5.

  Interpretation:
  - Z near 1.0: Aggressive buying (closed at high)
  - Z near 0.0: Aggressive selling (closed at low)
  - bar_delta: Net order flow imbalance for the bar
  - cumulative_delta: Long-term order flow trend. Divergence from price
    often signals reversal (e.g. price new low, delta not => seller exhaustion).

  Features:
  - Numba-optimized for performance
  - O(n) single-pass calculation
  - Integrated cumulative delta tracking

  Args:
    high: Bar high prices.
    low: Bar low prices.
    close: Bar close prices.
    volume: Bar volume.

  Returns:
    BVCResult(index, bvc_z, buy_volume, sell_volume, bar_delta, cumulative_delta)

  Example:
    >>> result = bvc(df['high'], df['low'], df['close'], df['volume']).to_pandas()
  """
  ensure_same_index(high, low, close, volume)

  # Convert to numpy for Numba
  hi = to_numpy(high)
  lo = to_numpy(low)
  cl = to_numpy(close)
  vo = to_numpy(volume)

  # Calculate BVC using Numba-optimized function
  z, buy, sell, delta, cum_delta = compute_bvc_numba(hi, lo, cl, vo)

  return BVCResult(
    data_index=close.index,
    bvc_z=z,
    buy_volume=buy,
    sell_volume=sell,
    bar_delta=delta,
    cumulative_delta=cum_delta,
  )
