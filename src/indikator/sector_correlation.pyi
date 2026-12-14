"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, ClassVar, Self, TypedDict, override

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _sector_correlation_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _sector_correlation_Bound
  Config = _sector_correlation_Config
  ConfigDict = _sector_correlation_ConfigDict
  def __new__(
    cls,
    stock_data: Validated[pd.Series[float], Finite, NotEmpty],
    sector_data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  @property
  def period(self) -> int: ...
  def __call__(
    self,
    stock_data: Validated[pd.Series[float], Finite, NotEmpty],
    sector_data: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _sector_correlation_ConfigDict(TypedDict, total=False):
  """Configuration dictionary for sector_correlation.

  Configuration:
      period (int)
  """

  period: int

class _sector_correlation_Config(_NCMakeableModel[_sector_correlation_Bound]):
  """Configuration class for sector_correlation.

  Calculate rolling correlation between a stock and its sector/index.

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

  Configuration:
      period (int)
  """

  period: int
  def __init__(self, *, period: int = ...) -> None: ...
  """Initialize configuration for sector_correlation.

    Configuration:
        period (int)
    """

  @override
  def make(self) -> _sector_correlation_Bound: ...

class sector_correlation:
  Type = _sector_correlation_Bound
  Config = _sector_correlation_Config
  ConfigDict = _sector_correlation_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  period: ClassVar[int]
  def __new__(
    cls,
    stock_data: Validated[pd.Series[float], Finite, NotEmpty],
    sector_data: Validated[pd.Series[float], Finite, NotEmpty],
    period: int = ...,
  ) -> IndicatorResult: ...
