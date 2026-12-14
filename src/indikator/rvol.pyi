"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import Datetime, Finite, Index, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _rvol_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _rvol_Bound
  Config = _rvol_Config
  ConfigDict = _rvol_ConfigDict
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    window: int = ...,
    epsilon: float = ...,
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def window(self) -> int: ...
  @property
  def epsilon(self) -> float: ...
  def __call__(
    self, data: Validated[pd.Series[float], Finite, NotEmpty]
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _rvol_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for rvol.

  Configuration:
      window (int)
      epsilon (float)
  """

  window: int
  epsilon: float

class _rvol_Config(_NCMakeableModel[_rvol_Bound]):
  """Configuration class for rvol.

  Calculate Relative Volume (RVOL) using simple moving average.

  Measures current volume relative to average volume over a rolling window.

  Formula:
  RVOL = Volume / SMA(Volume, window)

  Interpretation:
  - RVOL > 1.0: Above-average volume
  - RVOL > 2.0: High volume spike
  - RVOL < 1.0: Below-average volume

  Args:
    data: Volume Series
    window: Rolling window size (default: 14)
    epsilon: Small value to prevent division by zero

  Returns:
    IndicatorResult(index, rvol)

  Configuration:
      window (int)
      epsilon (float)
  """

  window: int
  epsilon: float
  def __init__(self, *, window: int = ..., epsilon: float = ...) -> None: ...
  """Initialize configuration for rvol.

    Configuration:
        window (int)
        epsilon (float)
    """

  @override
  def make(self) -> _rvol_Bound: ...

class rvol:
  Type = _rvol_Bound
  Config = _rvol_Config
  ConfigDict = _rvol_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  window: ClassVar[int]
  epsilon: ClassVar[float]
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, NotEmpty],
    window: int = ...,
    epsilon: float = ...,
  ) -> IndicatorResult: ...

class _rvol_intraday_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _rvol_intraday_Bound
  Config = _rvol_intraday_Config
  ConfigDict = _rvol_intraday_ConfigDict
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
    lookback_days: int | None = ...,
    min_samples: int = ...,
    epsilon: float = ...,
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def lookback_days(self) -> int | None: ...
  @property
  def min_samples(self) -> int: ...
  @property
  def epsilon(self) -> float: ...
  def __call__(
    self, data: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty]
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _rvol_intraday_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for rvol_intraday.

  Configuration:
      lookback_days (int | None)
      min_samples (int)
      epsilon (float)
  """

  lookback_days: int | None
  min_samples: int
  epsilon: float

class _rvol_intraday_Config(_NCMakeableModel[_rvol_intraday_Bound]):
  """Configuration class for rvol_intraday.

  Calculate intraday RVOL based on time-of-day historical averages.

  Compares current volume to the historical average volume for that specific
  time of day (e.g., 10:30 AM today vs. all previous 10:30 AM bars).

  Formula:
  RVOL = Volume / AvgVolume(TimeOfDay)

  Features:
  - Accounts for natural intraday volume patterns
  - Configurable lookback period

  Args:
    data: Series (e.g., volume) with DatetimeIndex
    lookback_days: Number of days to look back
    min_samples: Minimum observations required
    epsilon: Small value to prevent division by zero

  Returns:
    IndicatorResult(index, rvol)

  Configuration:
      lookback_days (int | None)
      min_samples (int)
      epsilon (float)
  """

  lookback_days: int | None
  min_samples: int
  epsilon: float
  def __init__(
    self,
    *,
    lookback_days: int | None = ...,
    min_samples: int = ...,
    epsilon: float = ...,
  ) -> None: ...
  """Initialize configuration for rvol_intraday.

    Configuration:
        lookback_days (int | None)
        min_samples (int)
        epsilon (float)
    """

  @override
  def make(self) -> _rvol_intraday_Bound: ...

class rvol_intraday:
  Type = _rvol_intraday_Bound
  Config = _rvol_intraday_Config
  ConfigDict = _rvol_intraday_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  lookback_days: ClassVar[int | None]
  min_samples: ClassVar[int]
  epsilon: ClassVar[float]
  def __new__(
    cls,
    data: Validated[pd.Series[float], Finite, Index(Datetime), NotEmpty],
    lookback_days: int | None = ...,
    min_samples: int = ...,
    epsilon: float = ...,
  ) -> IndicatorResult: ...
