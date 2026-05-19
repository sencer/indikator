"""Relative Strength Index (RSI) indicator module.

This module provides RSI calculation, a momentum oscillator that measures
the speed and magnitude of price changes. One of the most popular technical
indicators.
"""

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import Ge, Gt, Hyper, Le, LogScale, Powers, Suggested, configurable
import pandas as pd

from indikator._constants import DEFAULT_EPSILON
from indikator._results import IndicatorResult
from indikator.numba.rsi import compute_rsi_numba
from indikator.utils import to_numpy


@configurable
@validate
def rsi(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  window: Hyper[int, Ge[2], Suggested[Le[160]]] = 14,
  epsilon: Hyper[float, Gt[0.0], Suggested[LogScale, Powers[10, -12, -6]]] = (
    DEFAULT_EPSILON
  ),
) -> IndicatorResult:
  """Calculate Relative Strength Index (RSI).

    RSI is a momentum oscillator that measures the speed and magnitude of
    price changes. It oscillates between 0 and 100, with readings above 70
    typically considered overbought and below 30 considered oversold.

    Formula:
    RSI = 100 - (100 / (1 + RS))
    where RS = Average Gain / Average Loss over N periods

    Uses Wilder's smoothing method for averaging:
    - First average: simple average of gains/losses over 'window' periods
    - Subsequent averages: (previous avg * (window-1) + current value) / window

    Interpretation:
    - RSI > 70: Overbought (potential reversal down)
    - RSI < 30: Oversold (potential reversal up)
    - RSI = 50: Neutral (no clear momentum)
    - RSI crossing 50: Momentum shift (bullish if crossing up, bearish if down)
    - Divergence: RSI making higher lows while price makes lower lows = bullish

    Common strategies:
    - Mean reversion: Sell when RSI > 70, buy when RSI < 30
    - Trend following: Buy when RSI crosses above 50 in uptrend
    - Divergence trading: Look for price/RSI divergences

    Features:
    - Numba-optimized for performance
    - Wilder's smoothing (original method)
    - Handles edge cases (no losses, no gains)
    - Works with any numeric column

    Args:
      data: Input Series.
      window: Lookback period (default: 14, Wilder's original)
      epsilon: Small value to prevent division by zero

    Returns:
      Series with RSI values (0-100 range)

    Raises:
      ValueError: If data contains NaN/Inf

    Example:
      >>> import pandas as pd
  from indikator.utils import to_numpy
      >>> prices = pd.Series([100, 102, 101, 103, 105, 104, 106, 108, 107, 109])
      >>> result = rsi(prices, window=5)
      >>> # Returns RSI values (typically 30-70 range)
  """
  # Convert to numpy for Numba
  values = to_numpy(data)

  # Calculate RSI using Numba-optimized function
  rsi_values = compute_rsi_numba(values, window, epsilon)

  return IndicatorResult(data_index=data.index, value=rsi_values, name="rsi")
