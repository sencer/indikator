"""IBS (Internal Bar Strength) indicator module.

Calculates the position of the close relative to the high-low range.
"""

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import configurable
import pandas as pd

from indikator._results import IndicatorResult
from indikator.numba.ibs import compute_ibs_numba
from indikator.utils import ensure_same_index, to_numpy


@configurable
@validate
def ibs(
  high: Validated[pd.Series[float], Finite, NotEmpty],
  low: Validated[pd.Series[float], Finite, NotEmpty],
  close: Validated[pd.Series[float], Finite, NotEmpty],
) -> IndicatorResult:
  """Calculate Internal Bar Strength (IBS).

  IBS is a simple oscillator that measures the position of the close
  relative to the daily high-low range.

  Formula:
  IBS = (Close - Low) / (High - Low)

  Zero-range bars (High == Low) return 0.5.

  Interpretation:
  - Near 1.0: Extremely overbought (closed near high)
  - Near 0.0: Extremely oversold (closed near low)
  - Often used as a mean-reversion filter for short-term strategies.

  Features:
  - Single pass O(N) calculation
  - Maximum cache efficiency (single array output)

  Args:
    high: Bar high prices.
    low: Bar low prices.
    close: Bar close prices.

  Returns:
    IndicatorResult(data_index, value, name="ibs")

  Example:
    >>> result = ibs(df['high'], df['low'], df['close'])
  """
  ensure_same_index(high, low, close)
  hi = to_numpy(high)
  lo = to_numpy(low)
  cl = to_numpy(close)

  ibs_values = compute_ibs_numba(hi, lo, cl)

  return IndicatorResult(data_index=close.index, value=ibs_values, name="ibs")
