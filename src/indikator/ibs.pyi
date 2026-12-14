"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, Self, TypedDict

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import IndicatorResult

class _ibs_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _ibs_Bound
  Config = _ibs_Config
  ConfigDict = _ibs_ConfigDict
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  def __call__(
    self,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _ibs_ConfigDict(TypedDict, total=False):
  pass

class _ibs_Config(_NCMakeableModel[_ibs_Bound]):
  """Configuration class for ibs.

  Calculate Internal Bar Strength (IBS).

  IBS is a simple oscillator that measures the position of the close
  relative to the daily high-low range.

  Formula:
  IBS = (Close - Low) / (High - Low)

  Zero-range bars (High == Low) return 0.5.

  Interpretation:
  - Near 1.0: Extremely overbought (closed near high)
  - Near 0.0: Extremely oversold (closed near low)
  - Often used as a mean-reversion filter for short-term strategies.

  Features:
  - Single pass O(N) calculation
  - Maximum cache efficiency (single array output)

  Args:
    high: Bar high prices.
    low: Bar low prices.
    close: Bar close prices.

  Returns:
    IndicatorResult(data_index, value, name="ibs")

  Example:
    >>> result = ibs(df['high'], df['low'], df['close'])
  """

  pass

class ibs:
  Type = _ibs_Bound
  Config = _ibs_Config
  ConfigDict = _ibs_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> IndicatorResult: ...
