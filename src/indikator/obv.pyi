"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, Self, TypedDict

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _obv_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _obv_Bound
  Config = _obv_Config
  ConfigDict = _obv_ConfigDict
  def __new__(
    cls,
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  def __call__(
    self,
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _obv_ConfigDict(TypedDict, total=False):
  pass

class _obv_Config(_NCMakeableModel[_obv_Bound]):
  """Configuration class for obv.

  Calculate On Balance Volume (OBV).

  OBV measures buying and selling pressure as a cumulative indicator that
  adds volume on up days and subtracts volume on down days.

  Formula:
  If Close > Close_prev: OBV = OBV_prev + Volume
  If Close < Close_prev: OBV = OBV_prev - Volume
  If Close = Close_prev: OBV = OBV_prev

  Interpretation:
  - Volume accumulation: Rising OBV during consolidation = breakout coming

  Features:
  - Numba-optimized for performance
  - Cumulative calculation (no window parameter)
  - Handles flat price days (no volume change)
  - Simple and effective

  Args:
    close: Close prices Series.
    volume: Volume Series.

  Returns:
    IndicatorResult(index, obv)

  Raises:
    ValueError: If required columns missing or data contains NaN/Inf

  Example:
    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     'close': [100, 102, 101, 103, 105],
    ...     ...
    ... })
    >>> result = obv(data['close'], data['volume'])
    >>> # OBV = [1000, 2200, 1300, 2800, 3900]
  """

  pass

class obv:
  Type = _obv_Bound
  Config = _obv_Config
  ConfigDict = _obv_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  def __new__(
    cls,
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
