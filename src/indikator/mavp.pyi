"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

class _mavp_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _mavp_Bound
  Config = _mavp_Config
  ConfigDict = _mavp_ConfigDict
  def __new__(
    cls,
    data: Validated[pd.Series[float], NotEmpty],
    periods: Validated[pd.Series[float], NotEmpty],
    minperiod: int = ...,
    maxperiod: int = ...,
    matype: int = ...,
  ) -> pd.Series: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def minperiod(self) -> int: ...
  @property
  def maxperiod(self) -> int: ...
  @property
  def matype(self) -> int: ...
  def __call__(
    self,
    data: Validated[pd.Series[float], NotEmpty],
    periods: Validated[pd.Series[float], NotEmpty],
  ) -> pd.Series: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _mavp_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for mavp.

  Configuration:
      minperiod (int)
      maxperiod (int)
      matype (int)
  """

  minperiod: int
  maxperiod: int
  matype: int

class _mavp_Config(_NCMakeableModel[_mavp_Bound]):
  """Configuration class for mavp.

  Moving Average with Variable Period.

  Calculates a moving average where the period varies per element.
  Currently supports SMA (Simple Moving Average) logic (matype=0).

  Args:
    data: Input price series.
    periods: Series containing the period to use for each element.
             Values are clamped between minperiod and maxperiod.
    minperiod: Minimum period allowed (default: 2).
    maxperiod: Maximum period allowed (default: 30).
    matype: Moving Average Type (0=SMA, 1=EMA, 2=WMA, 3=DEMA, 4=TEMA, 5=TRIMA, 6=KAMA).

  Returns:
    pd.Series: MAVP values.

  Configuration:
      minperiod (int)
      maxperiod (int)
      matype (int)
  """

  minperiod: int
  maxperiod: int
  matype: int
  def __init__(
    self, *, minperiod: int = ..., maxperiod: int = ..., matype: int = ...
  ) -> None: ...
  """Initialize configuration for mavp.

    Configuration:
        minperiod (int)
        maxperiod (int)
        matype (int)
    """

  @override
  def make(self) -> _mavp_Bound: ...

class mavp:
  Type = _mavp_Bound
  Config = _mavp_Config
  ConfigDict = _mavp_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  minperiod: ClassVar[int]
  maxperiod: ClassVar[int]
  matype: ClassVar[int]
  def __new__(
    cls,
    data: Validated[pd.Series[float], NotEmpty],
    periods: Validated[pd.Series[float], NotEmpty],
    minperiod: int = ...,
    maxperiod: int = ...,
    matype: int = ...,
  ) -> pd.Series: ...
