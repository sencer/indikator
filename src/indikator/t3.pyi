"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _t3_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _t3_Bound
  Config = _t3_Config
  ConfigDict = _t3_ConfigDict
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
    vfactor: float = ...,
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def period(self) -> int: ...
  @property
  def vfactor(self) -> float: ...
  def __call__(
    self, data: Validated[pd.Series[float], Finite, NotEmpty]
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _t3_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for t3.

  Configuration:
      period (int)
      vfactor (float)
  """

  period: int
  vfactor: float

class _t3_Config(_NCMakeableModel[_t3_Bound]):
  """Configuration class for t3.

  Calculate T3 Moving Average.

  T3 is a smooth, low-lag moving average developed by Tim Tilson.
  It uses a "volume factor" (vfactor) to control responsiveness.
  Default vfactor is 0.7.

  Args:
    data: Input price Series.
    period: EMA period (default 5).
    vfactor: Volume factor (default 0.7).

  Returns:
    IndicatorResult

  Configuration:
      period (int)
      vfactor (float)
  """

  period: int
  vfactor: float
  def __init__(self, *, period: int = ..., vfactor: float = ...) -> None: ...
  """Initialize configuration for t3.

    Configuration:
        period (int)
        vfactor (float)
    """

  @override
  def make(self) -> _t3_Bound: ...

class t3:
  Type = _t3_Bound
  Config = _t3_Config
  ConfigDict = _t3_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  period: ClassVar[int]
  vfactor: ClassVar[float]
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
    vfactor: float = ...,
  ) -> IndicatorResult: ...
