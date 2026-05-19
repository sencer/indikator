"""Linear regression slope indicator module.

This module provides a Numba-optimized rolling slope calculation using
linear regression. 1,000-8,000x faster than using scipy.linregress.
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
from indikator.numba.slope import compute_slope_numba
from indikator.utils import to_numpy


@configurable
@validate
def slope(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  window: Hyper[int, Ge[2], Suggested[Le[365]]] = 20,
) -> IndicatorResult:
  """Calculate the slope of linear regression over a rolling window.

  The slope indicates the direction and steepness of the trend:
  - Positive slope: Uptrend
  - Negative slope: Downtrend
  - Near zero: Sideways/Consolidation

  Args:
    data: Series of prices (e.g., close prices)
    window: Rolling window size for regression

  Returns:
    IndicatorResult(index, slope)

  Raises:
    ValueError: If validation fails
  """

  # Convert to numpy for Numba
  values = to_numpy(data)

  # Calculate slopes using Numba-optimized function
  slopes = compute_slope_numba(values, window)

  return IndicatorResult(data_index=data.index, value=slopes, name="slope")
