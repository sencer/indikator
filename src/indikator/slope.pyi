"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _slope_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _slope_Bound
  Config = _slope_Config
  ConfigDict = _slope_ConfigDict
  def __new__(
    cls, data: Validated[pd.Series[float], Finite, NotEmpty], window: int = ...
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def window(self) -> int: ...
  def __call__(
    self, data: Validated[pd.Series[float], Finite, NotEmpty]
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _slope_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for slope.

  Configuration:
      window (int)
  """

  window: int

class _slope_Config(_NCMakeableModel[_slope_Bound]):
  """Configuration class for slope.

  Calculate the slope of linear regression over a rolling window.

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

  Configuration:
      window (int)
  """

  window: int
  def __init__(self, *, window: int = ...) -> None: ...
  """Initialize configuration for slope.

    Configuration:
        window (int)
    """

  @override
  def make(self) -> _slope_Bound: ...

class slope:
  Type = _slope_Bound
  Config = _slope_Config
  ConfigDict = _slope_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  window: ClassVar[int]
  def __new__(
    cls, data: Validated[pd.Series[float], Finite, NotEmpty], window: int = ...
  ) -> IndicatorResult: ...
