"""Sector Correlation indicator module.

This module calculates the rolling correlation between a stock and a sector/index.
"""

from datawarden import (
  Finite,
  NotEmpty,
  Validated,
  validate,
)
from nonfig import Ge, Hyper, Le, Suggested, configurable
import numpy as np
import pandas as pd

from indikator._results import IndicatorResult
from indikator.numba.correlation import compute_correl_numba
from indikator.utils import to_numpy


@configurable
@validate
def sector_correlation(
  stock_data: Validated[pd.Series[float], Finite, NotEmpty],
  sector_data: Validated[pd.Series[float], Finite, NotEmpty],
  period: Hyper[int, Ge[2], Suggested[Le[365]]] = 20,
) -> IndicatorResult:
  """Calculate rolling correlation between a stock and its sector/index.

  Formula:
  Corr = RollingCorr(Stock, Sector, period)

  Interpretation:
  - High Corr (> 0.8): Moving with sector (Systematic risk dominates)
  - Low Corr (< 0.5): Independent movement (Idiosyncratic risk)
  - Negative Corr: Inverse movement (Hedge/Contra)

  Args:
    stock_data: Stock price Series.
    sector_data: Sector/Index price Series.
    period: Rolling correlation window (default: 20)

  Returns:
    IndicatorResult(index, correlation)
  """
  stock_index = stock_data.index
  sector_index = sector_data.index
  if len(stock_index) == len(sector_index) and np.array_equal(
    stock_index.to_numpy(copy=False), sector_index.to_numpy(copy=False)
  ):
    stock_arr = to_numpy(stock_data)
    sector_arr = to_numpy(sector_data)
    corr_arr = compute_correl_numba(stock_arr, sector_arr, period)
    return IndicatorResult(data_index=stock_index, value=corr_arr, name="correlation")

  # Keep Pandas' index alignment behavior for sparse or mismatched sector data.
  corr_series = stock_data.rolling(window=period).corr(sector_data)
  corr_arr = to_numpy(corr_series)

  return IndicatorResult(
    data_index=corr_series.index, value=corr_arr, name="correlation"
  )
