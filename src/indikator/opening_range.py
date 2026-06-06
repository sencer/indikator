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
from indikator.utils import ensure_same_index, to_numpy


@configurable
@validate
def opening_range(  # noqa: PLR0914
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
  session_date = idx.normalize()

  df = pd.DataFrame({"high": high, "low": low, "close": close, "date": session_date})

  start_times = idx.to_series(index=idx).groupby(session_date).transform("min")  # pyright: ignore[reportUnknownMemberType]
  elapsed = idx - pd.DatetimeIndex(start_times)
  is_or = elapsed < pd.Timedelta(minutes=period_minutes)

  or_rows = df[is_or]
  or_stats = or_rows.groupby("date").agg({"high": "max", "low": "min"})  # pyright: ignore[reportUnknownMemberType]

  or_high = df["date"].map(or_stats["high"])
  or_low = df["date"].map(or_stats["low"])

  or_mid = (or_high + or_low) / 2
  or_range = or_high - or_low

  breakout = np.zeros(len(close), dtype=np.int8)

  # Use numpy for comparisons
  c_arr = to_numpy(close)
  h_arr = to_numpy(or_high)
  l_arr = to_numpy(or_low)

  # Handle NaNs
  valid = ~np.isnan(h_arr) & ~np.isnan(l_arr)

  breakout[valid & (c_arr > h_arr)] = 1
  breakout[valid & (c_arr < l_arr)] = -1

  return OpeningRangeResult(
    data_index=high.index,
    or_high=h_arr,
    or_low=l_arr,
    or_mid=or_mid.to_numpy(dtype=np.float64, copy=False),  # pyright: ignore[reportUnknownMemberType]
    or_range=or_range.to_numpy(dtype=np.float64, copy=False),  # pyright: ignore[reportUnknownMemberType]
    or_breakout=breakout,
  )
