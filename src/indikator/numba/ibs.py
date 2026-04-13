"""Numba-optimized IBS (Internal Bar Strength) calculation.

IBS = (Close - Low) / (High - Low)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numba import jit, prange
import numpy as np

if TYPE_CHECKING:
  from numpy.typing import NDArray

EPSILON = 1e-10


@jit(nopython=True, inline="always")
def ibs_scalar(h: float, l: float, c: float) -> float:
  """Inlined scalar IBS calculation for kernel fusion."""
  hl = h - l
  if hl > EPSILON:
    val = (c - l) / hl
    if val < 0.0:
      val = 0.0
    elif val > 1.0:
      val = 1.0
    return val
  return 0.5


@jit(nopython=True, cache=True, nogil=True, fastmath=True, parallel=True)
def compute_ibs_numba(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
) -> NDArray[np.float64]:  # pragma: no cover
  """Numba JIT-compiled IBS calculation.

  Parallelized for large datasets (stateless).
  """
  n = len(close)
  ibs = np.empty(n, dtype=np.float64)

  for i in prange(n):
    ibs[i] = ibs_scalar(high[i], low[i], close[i])

  return ibs
