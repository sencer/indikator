"""Numba-optimized BVC (Bulk Volume Classification) calculation.

This module contains JIT-compiled functions for BVC calculation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from numba import jit
import numpy as np

from indikator.numba.ibs import ibs_scalar

if TYPE_CHECKING:
  from numpy.typing import NDArray


@jit(nopython=True, cache=True, nogil=True, fastmath=True)
def compute_bvc_numba(  # pragma: no cover
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  volume: NDArray[np.float64],
) -> tuple[
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
]:
  """Numba JIT-compiled BVC calculation.

  Returns (z, buy_volume, sell_volume, bar_delta, cumulative_delta).
  """
  n = len(close)
  z = np.empty(n, dtype=np.float64)
  buy_vol = np.empty(n, dtype=np.float64)
  sell_vol = np.empty(n, dtype=np.float64)
  delta = np.empty(n, dtype=np.float64)
  cum_delta = np.empty(n, dtype=np.float64)

  current_cum_delta = 0.0

  for i in range(n):
    zi = ibs_scalar(high[i], low[i], close[i])
    v = volume[i]

    buy = v * zi
    sell = v - buy
    d = buy - sell

    z[i] = zi
    buy_vol[i] = buy
    sell_vol[i] = sell
    delta[i] = d

    current_cum_delta += d
    cum_delta[i] = current_cum_delta

  return z, buy_vol, sell_vol, delta, cum_delta
