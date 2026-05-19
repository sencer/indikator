"""STDDEV - Standard Deviation over period."""

from datawarden import Finite, NotEmpty, Validated, validate
from nonfig import Ge, Hyper, Le, MultipleOf, Suggested, configurable
import pandas as pd

from indikator._results import IndicatorResult
from indikator.numba.stats import compute_stddev_numba
from indikator.utils import to_numpy


@configurable
@validate
def stddev(
  data: Validated[pd.Series[float], Finite, NotEmpty],
  period: Hyper[int, Ge[2], Suggested[Le[160]]] = 5,
  nbdev: Hyper[float, Ge[0.0], Suggested[Le[5.0], MultipleOf[0.25]]] = 1.0,
) -> IndicatorResult:
  """Calculate Standard Deviation over period.

  Args:
    data: Input prices
    period: Lookback period (default 5)
    nbdev: Number of deviations (multiplier, default 1.0)

  Returns:
    IndicatorResult
  """
  values = to_numpy(data)
  result = compute_stddev_numba(values, period, nbdev)
  return IndicatorResult(data_index=data.index, value=result, name="stddev")
