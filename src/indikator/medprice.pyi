"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, Self, TypedDict

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _medprice_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _medprice_Bound
  Config = _medprice_Config
  ConfigDict = _medprice_ConfigDict
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  def __call__(
    self,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _medprice_ConfigDict(TypedDict, total=False):
  pass

class _medprice_Config(_NCMakeableModel[_medprice_Bound]):
  """Configuration class for medprice.

  Calculate Median Price.

  MEDPRICE = (High + Low) / 2

  Args:
    high: High prices
    low: Low prices

  Returns:
    IndicatorResult
  """

  pass

class medprice:
  Type = _medprice_Bound
  Config = _medprice_Config
  ConfigDict = _medprice_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
