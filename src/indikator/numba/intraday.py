"""Numba-optimized intraday aggregation kernels.

These kernels provide fast time-of-day based aggregations using fixed-size
arrays indexed by time slot for O(1) lookups.
"""

from typing import Any

from numba import jit
import numpy as np
from numpy.typing import NDArray
import pandas as pd

# Max time slots per day = 86400 seconds. We'll use a fixed array.
MAX_TIME_SLOTS = 86400


@jit(nopython=True, cache=True, nogil=True)
def compute_intraday_mean_numba(
  values: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  min_samples: int,
) -> NDArray[np.float64]:
  """Compute expanding mean by time-of-day with shift(1).

  For each row, returns the mean of all previous observations with the same
  time-of-day (not including the current observation).

  Args:
    values: Data values to aggregate
    time_keys: Integer time keys (seconds since midnight, 0-86399)
    min_samples: Minimum samples required before returning non-NaN

  Returns:
    Array of expanding means (shifted by 1)
  """
  n = len(values)
  out = np.empty(n, dtype=np.float64)
  out[:] = np.nan

  # Fixed-size arrays: index by time_key (seconds since midnight)
  sums = np.zeros(MAX_TIME_SLOTS, dtype=np.float64)
  counts = np.zeros(MAX_TIME_SLOTS, dtype=np.int64)

  for i in range(n):
    t = time_keys[i]
    v = values[i]

    # Get current state for this time slot (before adding this value)
    cnt = counts[t]
    if cnt >= min_samples:
      out[i] = sums[t] / cnt
    # else: out[i] stays NaN

    # Update state with current value (for future lookups)
    if not np.isnan(v):
      sums[t] += v
      counts[t] += 1

  return out


@jit(nopython=True, cache=True, nogil=True)
def compute_intraday_mean_std_numba(
  values: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  min_samples: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
  """Compute expanding mean and std by time-of-day with shift(1).

  Uses Welford's online algorithm for numerically stable variance.

  Args:
    values: Data values to aggregate
    time_keys: Integer time keys (seconds since midnight, 0-86399)
    min_samples: Minimum samples required before returning non-NaN

  Returns:
    Tuple of (means, stds) arrays
  """
  n = len(values)
  means_out = np.empty(n, dtype=np.float64)
  means_out[:] = np.nan
  stds_out = np.empty(n, dtype=np.float64)
  stds_out[:] = np.nan

  # Welford's algorithm state: count, mean, M2 (sum of squared differences)
  welf_count = np.zeros(MAX_TIME_SLOTS, dtype=np.int64)
  welf_mean = np.zeros(MAX_TIME_SLOTS, dtype=np.float64)
  welf_m2 = np.zeros(MAX_TIME_SLOTS, dtype=np.float64)

  for i in range(n):
    t = time_keys[i]
    v = values[i]

    # Return state BEFORE adding current value (shift by 1)
    cnt = welf_count[t]
    if cnt >= min_samples:
      means_out[i] = welf_mean[t]
      if cnt > 1:
        stds_out[i] = np.sqrt(welf_m2[t] / (cnt - 1))
      else:
        stds_out[i] = 0.0

    # Update Welford state with current value
    if not np.isnan(v):
      cnt = welf_count[t] + 1
      delta = v - welf_mean[t]
      new_mean = welf_mean[t] + delta / cnt
      delta2 = v - new_mean
      new_m2 = welf_m2[t] + delta * delta2

      welf_count[t] = cnt
      welf_mean[t] = new_mean
      welf_m2[t] = new_m2

  return means_out, stds_out


@jit(nopython=True, cache=True, nogil=True)
def compute_intraday_mean_rolling_numba(
  values: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  timestamps_ns: NDArray[np.int64],
  lookback_ns: int,
  min_samples: int,
) -> NDArray[np.float64]:
  """Compute causal rolling mean by time-of-day over [t - lookback_ns, t)."""
  n = len(values)
  out = np.full(n, np.nan, dtype=np.float64)

  slot_counts = np.zeros(MAX_TIME_SLOTS, dtype=np.int64)
  for i in range(n):
    slot_counts[time_keys[i]] += 1

  slot_offsets = np.empty(MAX_TIME_SLOTS + 1, dtype=np.int64)
  total = 0
  for s in range(MAX_TIME_SLOTS):
    slot_offsets[s] = total
    total += slot_counts[s]
  slot_offsets[MAX_TIME_SLOTS] = total

  cursor = slot_offsets[:-1].copy()
  slot_indices = np.empty(n, dtype=np.int64)
  for i in range(n):
    t = time_keys[i]
    slot_indices[cursor[t]] = i
    cursor[t] += 1

  for s in range(MAX_TIME_SLOTS):
    start = slot_offsets[s]
    end = slot_offsets[s + 1]
    if end - start <= min_samples:
      continue

    left = start
    running_sum = 0.0
    cnt = 0
    for right in range(start, end):
      idx = slot_indices[right]
      ts = timestamps_ns[idx]
      while left < right and ts - timestamps_ns[slot_indices[left]] > lookback_ns:
        old_v = values[slot_indices[left]]
        if not np.isnan(old_v):
          running_sum -= old_v
          cnt -= 1
        left += 1

      if cnt >= min_samples:
        out[idx] = running_sum / cnt

      v = values[idx]
      if not np.isnan(v):
        running_sum += v
        cnt += 1

  return out


@jit(nopython=True, cache=True, nogil=True)
def compute_intraday_mean_std_rolling_numba(
  values: NDArray[np.float64],
  time_keys: NDArray[np.int64],
  timestamps_ns: NDArray[np.int64],
  lookback_ns: int,
  min_samples: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
  """Compute causal rolling mean and std by time-of-day over [t - lookback_ns, t)."""
  n = len(values)
  means_out = np.full(n, np.nan, dtype=np.float64)
  stds_out = np.full(n, np.nan, dtype=np.float64)

  slot_counts = np.zeros(MAX_TIME_SLOTS, dtype=np.int64)
  for i in range(n):
    slot_counts[time_keys[i]] += 1

  slot_offsets = np.empty(MAX_TIME_SLOTS + 1, dtype=np.int64)
  total = 0
  for s in range(MAX_TIME_SLOTS):
    slot_offsets[s] = total
    total += slot_counts[s]
  slot_offsets[MAX_TIME_SLOTS] = total

  cursor = slot_offsets[:-1].copy()
  slot_indices = np.empty(n, dtype=np.int64)
  for i in range(n):
    t = time_keys[i]
    slot_indices[cursor[t]] = i
    cursor[t] += 1

  for s in range(MAX_TIME_SLOTS):
    start = slot_offsets[s]
    end = slot_offsets[s + 1]
    if end - start <= min_samples:
      continue

    left = start
    has_shift = False
    shift = 0.0
    running_sum = 0.0
    running_sq = 0.0
    cnt = 0
    for right in range(start, end):
      idx = slot_indices[right]
      ts = timestamps_ns[idx]
      while left < right and ts - timestamps_ns[slot_indices[left]] > lookback_ns:
        old_v = values[slot_indices[left]]
        if not np.isnan(old_v):
          d = old_v - shift
          running_sum -= d
          running_sq -= d * d
          cnt -= 1
        left += 1

      if cnt >= min_samples:
        mean_shifted = running_sum / cnt
        means_out[idx] = shift + mean_shifted
        if cnt > 1:
          var = (running_sq - running_sum * mean_shifted) / (cnt - 1)
          stds_out[idx] = np.sqrt(var) if var > 0.0 else 0.0
        else:
          stds_out[idx] = 0.0

      v = values[idx]
      if not np.isnan(v):
        if not has_shift:
          shift = v
          has_shift = True
        d = v - shift
        running_sum += d
        running_sq += d * d
        cnt += 1

  return means_out, stds_out


def timestamps_to_ns(dt_index: pd.DatetimeIndex) -> NDArray[np.int64]:
  """Convert DatetimeIndex to int64 UTC nanoseconds regardless of pandas unit."""
  utc_index = (
    dt_index.tz_convert("UTC").tz_localize(None)
    if dt_index.tz is not None
    else dt_index
  )
  return utc_index.to_numpy(dtype="datetime64[ns]", copy=False).view(np.int64)


@jit(nopython=True, cache=True, nogil=True)
def compute_opening_range_numba(
  high: NDArray[np.float64],
  low: NDArray[np.float64],
  close: NDArray[np.float64],
  local_nanos: NDArray[np.int64],
  period_ns: int,
) -> tuple[
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.float64],
  NDArray[np.int8],
]:
  """Compute causal opening range levels and breakout signals in a single pass."""
  n = len(high)
  or_high = np.empty(n, dtype=np.float64)
  or_low = np.empty(n, dtype=np.float64)
  or_mid = np.empty(n, dtype=np.float64)
  or_range = np.empty(n, dtype=np.float64)
  breakout = np.zeros(n, dtype=np.int8)

  if n == 0:
    return or_high, or_low, or_mid, or_range, breakout

  ns_per_day = 86400 * 10**9
  cur_day = local_nanos[0] // ns_per_day
  day_start = local_nanos[0]
  cur_high = high[0]
  cur_low = low[0]

  or_high[0] = cur_high
  or_low[0] = cur_low
  or_mid[0] = 0.5 * (cur_high + cur_low)
  or_range[0] = cur_high - cur_low

  for i in range(1, n):
    ts = local_nanos[i]
    day = ts // ns_per_day
    if day != cur_day:
      cur_day = day
      day_start = ts
      cur_high = high[i]
      cur_low = low[i]
      in_or = True
    else:
      in_or = (ts - day_start) < period_ns
      if in_or:
        if high[i] > cur_high:
          cur_high = high[i]
        if low[i] < cur_low:
          cur_low = low[i]

    or_high[i] = cur_high
    or_low[i] = cur_low
    or_mid[i] = 0.5 * (cur_high + cur_low)
    or_range[i] = cur_high - cur_low

    if not in_or:
      c = close[i]
      if c > cur_high:
        breakout[i] = 1
      elif c < cur_low:
        breakout[i] = -1

  return or_high, or_low, or_mid, or_range, breakout


def time_to_key(dt_index: pd.DatetimeIndex | NDArray[Any]) -> NDArray[np.int64]:
  """Convert DatetimeIndex to integer time keys (seconds since midnight).

  This is a helper that runs in Python (not Numba) to prepare the time keys.
  Uses fast numpy view + modulo instead of property access for speed.
  """

  if isinstance(dt_index, pd.DatetimeIndex):
    # Fast path: use local wall-clock nanoseconds and modulo. For tz-aware
    # indexes, the raw int64 values are UTC instants and would group the same
    # exchange time into different slots across timezone/DST offsets.
    # Normalize explicitly to datetime64[ns] so pandas 3 / us / s indexes work.
    local_index = dt_index.tz_localize(None) if dt_index.tz is not None else dt_index
    nanos = local_index.to_numpy(dtype="datetime64[ns]", copy=False).view(np.int64)
    ns_per_day = 86400 * 10**9  # nanoseconds per day
    tod_nanos = nanos % ns_per_day
    return (tod_nanos // 10**9).astype(np.int64)
  # Assume numpy datetime64
  dt_index = np.asarray(dt_index, dtype="datetime64[s]")
  dates = dt_index.astype("datetime64[D]")
  return ((dt_index - dates) / np.timedelta64(1, "s")).astype(np.int64)
