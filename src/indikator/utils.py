"""Utility specialized for Indikator results and Pandas integration."""

from __future__ import annotations

from typing import TypeVar

from datawarden import config
import numpy as np
from numpy.typing import NDArray
import pandas as pd

T = TypeVar("T", pd.Series, pd.DataFrame)


def to_numpy(data: pd.Series[float]) -> NDArray[np.float64]:
  """Convert Series to numpy array with float64 type."""
  return data.to_numpy(dtype=np.float64, copy=False)  # pyright: ignore[reportUnknownMemberType]


def ensure_same_index(first: pd.Series[float], *rest: pd.Series[float]) -> None:
  """Validate that Series inputs share the same positional index.

  Public wrappers use this during normal validation to prevent silent positional
  calculations on misaligned market data. Trusted raw paths can skip it through
  datawarden's ``skip_validation`` override.
  """
  if config.get_config().skip_validation or not rest:
    return

  first_index = first.index
  first_len = len(first)
  for position, other in enumerate(rest, start=2):
    other_index = other.index
    if len(other) == first_len and (
      other_index is first_index or first_index.equals(other_index)  # pyright: ignore[reportUnknownMemberType]
    ):
      continue

    raise ValueError(
      f"All input Series must have the same index; argument {position} differs from argument 1"
    )


def trim_nans[T: (pd.Series, pd.DataFrame)](data: T) -> T:
  """Remove leading NaNs from the dataset.

  Common for indicators with lookback periods.
  """
  if isinstance(data, pd.DataFrame):
    # Drop rows where any column is NaN
    return data.dropna()  # pyright: ignore[reportUnknownMemberType]
  return data.dropna()


def clean_extreme[T: (pd.Series, pd.DataFrame)](data: T, sigma: float = 3.0) -> T:
  """Clamp data within N-sigma bounds."""
  if isinstance(data, pd.DataFrame):
    res = data.copy()
    for col in res.columns:
      m = res[col].mean()
      s = res[col].std()
      res[col] = res[col].clip(m - sigma * s, m + sigma * s)
    return res
  m = data.mean()
  s = data.std()
  return data.clip(m - sigma * s, m + sigma * s)
