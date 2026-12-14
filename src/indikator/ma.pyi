"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Self, TypedDict, override

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

if TYPE_CHECKING:
  from indikator._results import MAResult

MAType: ...

class _ma_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _ma_Bound
  Config = _ma_Config
  ConfigDict = _ma_ConfigDict
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
    matype: int = ...,
  ) -> MAResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def period(self) -> int: ...
  @property
  def matype(self) -> int: ...
  def __call__(
    self, data: Validated[pd.Series[float], Finite, NotEmpty]
  ) -> MAResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _ma_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for ma.

  Configuration:
      period (int)
      matype (int)
  """

  period: int
  matype: int

class _ma_Config(_NCMakeableModel[_ma_Bound]):
  """Configuration class for ma.

  Universal Moving Average wrapper.

  Args:
    data: Input Series.
    period: Lookback period (default: 30)
    matype: Moving Average type (0=SMA, 1=EMA, 2=WMA, 3=DEMA, 4=TEMA, 5=TRIMA, 6=KAMA, 7=MAMA, 8=T3)

  Returns:
    IndicatorResult: Result object (IndicatorResult, etc.)

  Configuration:
      period (int)
      matype (int)
  """

  period: int
  matype: int
  def __init__(self, *, period: int = ..., matype: int = ...) -> None: ...
  """Initialize configuration for ma.

    Configuration:
        period (int)
        matype (int)
    """

  @override
  def make(self) -> _ma_Bound: ...

class ma:
  Type = _ma_Bound
  Config = _ma_Config
  ConfigDict = _ma_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  period: ClassVar[int]
  matype: ClassVar[int]
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
    matype: int = ...,
  ) -> MAResult: ...
