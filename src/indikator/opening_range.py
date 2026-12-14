"""Opening Range Breakout indicator module.

This module provides opening range calculation, a popular day trading
strategy that identifies the high/low range of the first N minutes.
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
from nonfig import Ge, Hyper, Le, MultipleOf, Suggested, configurable
import numpy as np
import pandas as pd

from indikator._results import OpeningRangeResult
from indikator.numba.intraday import compute_opening_range_numba
from indikator.utils import ensure_same_index, to_numpy


@configurable
@validate
def opening_range(
  high: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
  low: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
  close: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
  period_minutes: Hyper[int, Ge[1], Suggested[Le[390], MultipleOf[5]]] = 30,
) -> OpeningRangeResult:
  """Calculate Opening Range Breakout (ORB) levels.

  Identifies the high and low of the first N minutes of the trading session.

  Outputs:
  - or_high: High of the opening range (held constant for the day)
  - or_low: Low of the opening range
  - or_mid: Midpoint of the range
  - or_range: Size of the range (High - Low)
  - or_breakout: Signal (1=Breakout Up, -1=Breakout Down, 0=None)

  Args:
    high: High prices with DatetimeIndex
    low: Low prices with DatetimeIndex
    close: Close prices with DatetimeIndex
    period_minutes: Opening range duration in minutes (default: 30)

  Returns:
    OpeningRangeResult(index, or_high, or_low, or_mid, or_range, or_breakout)
  """
  ensure_same_index(high, low, close)

  idx = cast("pd.DatetimeIndex", high.index)
  local_idx = idx.tz_localize(None) if idx.tz is not None else idx
  local_nanos = local_idx.to_numpy(dtype="datetime64[ns]", copy=False).view(np.int64)  # pyright: ignore[reportUnknownMemberType]
  period_ns = period_minutes * 60 * 10**9

  h_arr, l_arr, mid_arr, range_arr, breakout = compute_opening_range_numba(
    to_numpy(high),
    to_numpy(low),
    to_numpy(close),
    local_nanos,
    period_ns,
  )

  return OpeningRangeResult(
    data_index=high.index,
    or_high=h_arr,
    or_low=l_arr,
    or_mid=mid_arr,
    or_range=range_arr,
    or_breakout=breakout,
  )
