"""Auto-generated type stubs for @configurable decorators.

Do not edit manually - regenerate with: nonfig-stubgen <path>
"""

from collections.abc import Mapping
from typing import Any, Self, TypedDict

from datawarden import Finite, NotEmpty, Validated
from nonfig import MakeableModel as _NCMakeableModel
import pandas as pd

from indikator._results import BVCResult

class _bvc_Bound:
  """Bound function with hyperparameters as attributes."""

  Type = _bvc_Bound
  Config = _bvc_Config
  ConfigDict = _bvc_ConfigDict
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> BVCResult: ...
  @property
  def keywords(self) -> Mapping[str, Any]: ...
  def __call__(
    self,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> BVCResult: ...
  @classmethod
  def __class_getitem__(cls, item: Any) -> type[Self]: ...

class _bvc_ConfigDict(TypedDict, total=False):
  pass

class _bvc_Config(_NCMakeableModel[_bvc_Bound]):
  """Configuration class for bvc.

  Calculate Bulk Volume Classification (BVC) metrics.

  BVC classifies each bar's volume into buy and sell components using the
  bar's close position within its range (linear interpolation).

  Formula:
  Z = (close - low) / (high - low)
  buy_volume  = volume * Z
  sell_volume = volume * (1 - Z)
  bar_delta   = buy_volume - sell_volume
  cumulative_delta = sum(bar_delta)

  Zero-range bars (high == low) get Z = 0.5.

  Interpretation:
  - Z near 1.0: Aggressive buying (closed at high)
  - Z near 0.0: Aggressive selling (closed at low)
  - bar_delta: Net order flow imbalance for the bar
  - cumulative_delta: Long-term order flow trend. Divergence from price
    often signals reversal (e.g. price new low, delta not => seller exhaustion).

  Features:
  - Numba-optimized for performance
  - O(n) single-pass calculation
  - Integrated cumulative delta tracking

  Args:
    high: Bar high prices.
    low: Bar low prices.
    close: Bar close prices.
    volume: Bar volume.

  Returns:
    BVCResult(index, bvc_z, buy_volume, sell_volume, bar_delta, cumulative_delta)

  Example:
    >>> result = bvc(df['high'], df['low'], df['close'], df['volume']).to_pandas()
  """

  pass

class bvc:
  Type = _bvc_Bound
  Config = _bvc_Config
  ConfigDict = _bvc_ConfigDict
  @classmethod
  def __class_getitem__(cls, item: Any) -> Any: ...
  def __new__(
    cls,
    high: Validated[pd.Series[float], Finite, NotEmpty],
    low: Validated[pd.Series[float], Finite, NotEmpty],
    close: Validated[pd.Series[float], Finite, NotEmpty],
    volume: Validated[pd.Series[float], Finite, NotEmpty],
  ) -> BVCResult: ...
