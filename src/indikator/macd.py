"""MACD (Moving Average Convergence Divergence) indicator module."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from collections.abc import Callable

  from numpy.typing import NDArray

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import Ge, Hyper, Le, Suggested, configurable
import numpy as np
import pandas as pd

from indikator._results import MACDResult
from indikator.numba.macd import compute_macd_numba, compute_macdfix_numba
from indikator.utils import to_numpy


def _get_ma_func(
  matype: int,
) -> "Callable[[pd.Series, int], NDArray[np.float64]]":
  from indikator.dema import dema  # noqa: PLC0415
  from indikator.ema import ema  # noqa: PLC0415
  from indikator.kama import kama  # noqa: PLC0415
  from indikator.mesa import mama  # noqa: PLC0415
  from indikator.sma import sma  # noqa: PLC0415
  from indikator.t3 import t3  # noqa: PLC0415
  from indikator.tema import tema  # noqa: PLC0415
  from indikator.trima import trima  # noqa: PLC0415
  from indikator.wma import wma  # noqa: PLC0415

  mapping = {  # pyright: ignore[reportUnknownVariableType]
    0: lambda d, p: sma(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    1: lambda d, p: ema(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    2: lambda d, p: wma(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    3: lambda d, p: dema(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    4: lambda d, p: tema(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    5: lambda d, p: trima(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    6: lambda d, p: kama(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
    7: lambda d, _: mama(  # pyright: ignore[reportUnknownLambdaType]
      d  # pyright: ignore[reportUnknownArgumentType]
    ).mama,  # Period ignored for MAMA
    8: lambda d, p: t3(d, p).value,  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]
  }
  return mapping.get(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    matype, mapping[1]
  )  # Default EMA


@configurable
@validate
def macd(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  fast_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 12,
  slow_period: Hyper[int, Ge[2], Suggested[Le[365]]] = 26,
  signal_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 9,
) -> MACDResult:
  """Calculate Moving Average Convergence Divergence (MACD).

  MACD is a trend-following momentum indicator that shows the relationship
  between two moving averages of a security's price.

  Formula:
  MACD Line = EMA(fast_period) - EMA(slow_period)
  Signal Line = EMA(MACD Line, signal_period)
  Histogram = MACD Line - Signal Line

  Interpretation:
  - MACD crossing above Signal: Bullish
  - MACD crossing below Signal: Bearish
  - MACD > 0: Fast MA > Slow MA (Uptrend)
  - MACD < 0: Fast MA < Slow MA (Downtrend)
  - Histogram widening: Trend strengthening
  - Histogram narrowing: Trend weakening

  Args:
    data: Input Series.
    fast_period: Fast EMA period (default: 12)
    slow_period: Slow EMA period (default: 26)
    signal_period: Signal line EMA period (default: 9)

  Returns:
    DataFrame with 'macd', 'macd_signal', 'macd_histogram' columns

  Raises:
    ValueError: If fast_period >= slow_period

  Example:
    >>> import pandas as pd
    >>> prices = pd.Series([100, 102, 101, 103, 105, 104, 106, 108, 107, 109])
    >>> result = macd(prices)
    >>> # Returns DataFrame with MACD components
  """
  # Validate parameters
  if fast_period >= slow_period:
    raise ValueError(
      f"fast_period ({fast_period}) must be < slow_period ({slow_period})"
    )

  # Convert to numpy for Numba
  values = to_numpy(data)

  # Calculate MACD using Numba-optimized function
  macd_line, signal_line, histogram = compute_macd_numba(
    values, fast_period, slow_period, signal_period
  )

  return MACDResult(
    data_index=data.index, macd=macd_line, signal=signal_line, histogram=histogram
  )


@configurable
@validate
def macdext(  # noqa: PLR0913, PLR0917
  data: Validated[pd.Series[float], Finite, NotEmpty],
  fast_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 12,
  fast_matype: Hyper[int, Ge[0], Suggested[Le[8]]] = 0,
  slow_period: Hyper[int, Ge[2], Suggested[Le[365]]] = 26,
  slow_matype: Hyper[int, Ge[0], Suggested[Le[8]]] = 0,
  signal_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 9,
  signal_matype: Hyper[int, Ge[0], Suggested[Le[8]]] = 0,
) -> MACDResult:
  """Calculate MACD with full control over MA types.

  Args:
    data: Input Series.
    fast_period: Fast period (default: 12)
    fast_matype: Fast MA type (default: 0 - SMA)
    slow_period: Slow period (default: 26)
    slow_matype: Slow MA type (default: 0 - SMA)
    signal_period: Signal period (default: 9)
    signal_matype: Signal MA type (default: 0 - SMA)

  Returns:
    MACDResult(index, macd, signal, histogram)
  """
  fast_func = _get_ma_func(fast_matype)
  slow_func = _get_ma_func(slow_matype)
  signal_func = _get_ma_func(signal_matype)

  f_ma = fast_func(data, fast_period)
  s_ma = slow_func(data, slow_period)

  macd_line = f_ma - s_ma

  # Compute signal line over the finite suffix of macd_line so warmup NaNs
  # do not fail downstream Finite validation on the signal MA.
  signal_line = np.full(len(macd_line), np.nan, dtype=np.float64)
  valid_mask = np.isfinite(macd_line)
  if np.any(valid_mask):
    first_valid = int(np.argmax(valid_mask))
    macd_valid = pd.Series(macd_line[first_valid:], index=data.index[first_valid:])
    signal_line[first_valid:] = signal_func(macd_valid, signal_period)

  # Synchronize NaNs? No, TA-Lib returns valid macd even if signal is nan.

  histogram = macd_line - signal_line

  return MACDResult(
    data_index=data.index, macd=macd_line, signal=signal_line, histogram=histogram
  )


@configurable
@validate
def macdfix(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  signal_period: Hyper[int, Ge[2], Suggested[Le[160]]] = 9,
) -> MACDResult:
  """Calculate MACD with fixed multipliers (0.15, 0.075)."""
  values = to_numpy(data)
  macd_l, signal_l, hist = compute_macdfix_numba(values, signal_period)
  return MACDResult(data_index=data.index, macd=macd_l, signal=signal_l, histogram=hist)
