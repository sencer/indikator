"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, Self, TypedDict

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _avgprice_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _avgprice_Bound
  Config = _avgprice_Config
  ConfigDict = _avgprice_ConfigDict
  def __new__(
    cls,
    open: Validated[pd.Series[float], Finite, NotEmpty],
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  def __call__(
    self,
    open: Validated[pd.Series[float], Finite, NotEmpty],
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _avgprice_ConfigDict(TypedDict, total=False):
  pass

class _avgprice_Config(_NCMakeableModel[_avgprice_Bound]):
  """Configuration class for avgprice.

  Calculate Average Price.

  AVGPRICE = (Open + High + Low + Close) / 4

  Args:
    open: Open prices
    high: High prices
    low: Low prices
    close: Close prices

  Returns:
    IndicatorResult
  """

  pass

class avgprice:
  Type = _avgprice_Bound
  Config = _avgprice_Config
  ConfigDict = _avgprice_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  def __new__(
    cls,
    open: Validated[pd.Series[float], Finite, NotEmpty],
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
