"""Kaufman Adaptive Moving Average (KAMA) indicator module.

KAMA adapts its responsiveness based on market efficiency.
"""

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import Ge, Hyper, Le, Suggested, configurable
import pandas as pd

from indikator._results import IndicatorResult
from indikator.numba.kama import compute_kama_numba
from indikator.utils import to_numpy


@configurable
@validate
def kama(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  period: Hyper[int, Ge[2], Suggested[Le[160]]] = 10,
  fast_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 2,
  slow_period: Hyper[int, Ge[2], Suggested[Le[365]]] = 30,
) -> IndicatorResult:
  """Calculate Kaufman Adaptive Moving Average (KAMA).

  KAMA adjusts its smoothing constant based on market efficiency:
  - In trending markets (high efficiency): responds quickly
  - In choppy markets (low efficiency): smooths more

  Formula:
  ER = |Price - Price_n_ago| / sum(|daily changes|)
  SC = (ER * (fast_sc - slow_sc) + slow_sc)^2
  KAMA = KAMA_prev + SC * (Price - KAMA_prev)

  Interpretation:
  - KAMA slope indicates trend direction
  - Flat KAMA suggests ranging market
  - Price crossing KAMA can signal trend changes

  Features:
  - O(1) rolling volatility calculation
  - Adaptive smoothing responds to market conditions

  Args:
    data: Input price Series (typically close prices)
    period: Efficiency ratio lookback (default: 10)
    fast_period: Fast smoothing period (default: 2)
    slow_period: Slow smoothing period (default: 30)

  Returns:
    IndicatorResult with adaptive moving average values

  Example:
    >>> prices = pd.Series([100, 102, 101, 103, 105, 104, 106, 108])
    >>> result = kama(prices, period=10)
  """
  values = to_numpy(data)

  kama_values = compute_kama_numba(values, period, fast_period, slow_period)

  return IndicatorResult(data_index=data.index, value=kama_values, name="kama")
