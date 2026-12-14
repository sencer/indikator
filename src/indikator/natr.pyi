"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _natr_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _natr_Bound
  Config = _natr_Config
  ConfigDict = _natr_ConfigDict
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def period(self) -> int: ...
  def __call__(
    self,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _natr_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for natr.

  Configuration:
      period (int)
  """

  period: int

class _natr_Config(_NCMakeableModel[_natr_Bound]):
  """Configuration class for natr.

  Calculate Normalized Average True Range (NATR).

  NATR normalizes ATR as a percentage of the closing price, allowing
  volatility comparison across different price levels and instruments.

  Formula:
  NATR = (ATR / Close) * 100

  Interpretation:
  - Higher NATR: More volatile relative to price
  - Lower NATR: Less volatile relative to price
  - Useful for position sizing across different instruments
  - Allows volatility comparison between $10 and $1000 stocks

  Features:
  - Fused Numba kernel: computes TR, ATR, and normalization in single loop
  - No intermediate arrays

  Args:
    high: High prices
    low: Low prices
    close: Close prices
    period: ATR lookback period (default: 14)

  Returns:
    IndicatorResult with normalized ATR values (percentage)

  Example:
    >>> result = natr(high, low, close, period=14)

  Configuration:
      period (int)
  """

  period: int
  def __init__(self, *, period: int = ...) -> None: ...
  """Initialize configuration for natr.

    Configuration:
        period (int)
    """

  @override
  def make(self) -> _natr_Bound: ...

class natr:
  Type = _natr_Bound
  Config = _natr_Config
  ConfigDict = _natr_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  period: ClassVar[int]
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
  ) -> IndicatorResult: ...
