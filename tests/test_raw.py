import numpy as np
import pandas as pd

from indikator import (
  atr,
  atr_raw,
  bollinger_bands,
  bollinger_bands_raw,
  ibs,
  ibs_raw,
  mfi,
  mfi_raw,
  rvol,
  rvol_intraday,
  rvol_intraday_raw,
  rvol_raw,
  sma,
  sma_raw,
  stoch,
  stoch_raw,
  vwap,
  vwap_raw,
  zscore,
  zscore_intraday,
  zscore_intraday_raw,
  zscore_raw,
)
from indikator.numba.intraday import time_to_key


def _market_data(n: int = 240):
  rng = np.random.default_rng(42)
  close_arr = (100 * np.exp(np.cumsum(rng.normal(0.0, 0.001, n)))).astype(np.float64)
  high_arr = np.maximum(
    close_arr * (1 + np.abs(rng.normal(0.0, 0.002, n))), close_arr
  ).astype(np.float64)
  low_arr = np.minimum(
    close_arr * (1 - np.abs(rng.normal(0.0, 0.002, n))), close_arr
  ).astype(np.float64)
  volume_arr = np.abs(rng.normal(10_000.0, 1_000.0, n)).astype(np.float64)
  index = pd.date_range("2024-01-01 09:30", periods=n, freq="1min")
  return (
    pd.Series(high_arr, index=index),
    pd.Series(low_arr, index=index),
    pd.Series(close_arr, index=index),
    pd.Series(volume_arr, index=index),
  )


def test_raw_single_output_matches_public_wrapper():
  _, _, close, volume = _market_data()
  close_arr = close.to_numpy(dtype=np.float64, copy=False)
  volume_arr = volume.to_numpy(dtype=np.float64, copy=False)

  np.testing.assert_allclose(
    sma_raw(close_arr, 20), sma(close, 20).value, equal_nan=True
  )
  np.testing.assert_allclose(
    zscore_raw(close_arr, 20), zscore(close, 20).value, equal_nan=True
  )
  np.testing.assert_allclose(
    rvol_raw(volume_arr, 14), rvol(volume, 14).value, equal_nan=True
  )


def test_raw_multi_output_matches_public_wrapper():
  high, low, close, _ = _market_data()
  high_arr = high.to_numpy(dtype=np.float64, copy=False)
  low_arr = low.to_numpy(dtype=np.float64, copy=False)
  close_arr = close.to_numpy(dtype=np.float64, copy=False)

  np.testing.assert_allclose(
    ibs_raw(high_arr, low_arr, close_arr),
    ibs(high, low, close).value,
    equal_nan=True,
  )
  np.testing.assert_allclose(
    atr_raw(high_arr, low_arr, close_arr, 14),
    atr(high, low, close, 14).value,
    equal_nan=True,
  )

  stoch_k, stoch_d = stoch_raw(high_arr, low_arr, close_arr, 14, 3, 3)
  stoch_result = stoch(high, low, close, 14, 3, 3)
  np.testing.assert_allclose(stoch_k, stoch_result.stoch_k, equal_nan=True)
  np.testing.assert_allclose(stoch_d, stoch_result.stoch_d, equal_nan=True)


def test_raw_volume_multi_output_matches_public_wrapper():
  high, low, close, volume = _market_data()
  high_arr = high.to_numpy(dtype=np.float64, copy=False)
  low_arr = low.to_numpy(dtype=np.float64, copy=False)
  close_arr = close.to_numpy(dtype=np.float64, copy=False)
  volume_arr = volume.to_numpy(dtype=np.float64, copy=False)

  mfi_result = mfi(high, low, close, volume, 14)
  np.testing.assert_allclose(
    mfi_raw(high_arr, low_arr, close_arr, volume_arr, 14),
    mfi_result.value,
    equal_nan=True,
  )


def test_raw_bollinger_matches_public_wrapper():
  _, _, close, _ = _market_data()
  close_arr = close.to_numpy(dtype=np.float64, copy=False)

  upper, middle, lower = bollinger_bands_raw(close_arr, 20, 2.0)
  bb_result = bollinger_bands(close, 20, 2.0)
  np.testing.assert_allclose(upper, bb_result.bb_upper, equal_nan=True)
  np.testing.assert_allclose(middle, bb_result.bb_middle, equal_nan=True)
  np.testing.assert_allclose(lower, bb_result.bb_lower, equal_nan=True)


def test_raw_intraday_matches_public_wrapper():
  _, _, close, volume = _market_data(1_000)
  close_arr = close.to_numpy(dtype=np.float64, copy=False)
  volume_arr = volume.to_numpy(dtype=np.float64, copy=False)
  time_keys = time_to_key(close.index)

  np.testing.assert_allclose(
    rvol_intraday_raw(volume_arr, time_keys, min_samples=2),
    rvol_intraday(volume, min_samples=2).value,
    equal_nan=True,
  )
  np.testing.assert_allclose(
    zscore_intraday_raw(close_arr, time_keys, min_samples=2),
    zscore_intraday(close, min_samples=2).value,
    equal_nan=True,
  )


def test_time_to_key_uses_local_time_for_timezone_aware_indexes():
  idx = pd.DatetimeIndex([
    pd.Timestamp("2024-01-02 09:30", tz="America/New_York"),
    pd.Timestamp("2024-06-03 09:30", tz="America/New_York"),
  ])

  expected_key = 9 * 3600 + 30 * 60
  np.testing.assert_array_equal(
    time_to_key(idx), np.array([expected_key, expected_key], dtype=np.int64)
  )


def test_raw_vwap_matches_public_wrapper_for_supplied_resets():
  high, low, close, volume = _market_data(1_000)
  high_arr = high.to_numpy(dtype=np.float64, copy=False)
  low_arr = low.to_numpy(dtype=np.float64, copy=False)
  close_arr = close.to_numpy(dtype=np.float64, copy=False)
  volume_arr = volume.to_numpy(dtype=np.float64, copy=False)
  reset_indices = np.arange(0, len(high), 390, dtype=np.int64)

  np.testing.assert_allclose(
    vwap_raw(high_arr, low_arr, close_arr, volume_arr, reset_indices),
    vwap(high, low, close, volume, anchor=390).value,
    equal_nan=True,
  )
