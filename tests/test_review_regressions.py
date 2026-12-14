"""Regression tests for review findings and sister-repo 0.2.0 compatibility."""

from concurrent.futures import ThreadPoolExecutor

from datawarden import config
from nonfig import default_search_space
import numpy as np
import pandas as pd
import pytest

from indikator import (
  adx,
  atr_intraday,
  bvc,
  cdl_doji,
  ibs,
  ma,
  macdext,
  macdfix,
  mavp,
  obv,
  opening_range,
  rsi,
  rsi_raw,
  rvol_intraday,
  sma,
  stoch,
  vwap,
  vwap_anchored,
  zscore_intraday,
)
from indikator.intraday import intraday_aggregate, intraday_stats
from indikator.numba.bollinger import compute_bollinger_numba
from indikator.numba.intraday import (
  compute_intraday_mean_numba,
  compute_intraday_mean_std_numba,
  time_to_key,
)
from indikator.numba.mavp import compute_mavp_general_numba
from indikator.utils import clean_extreme, ensure_same_index, trim_nans


def test_ensure_same_index_respects_cross_thread_config_set():
  """datawarden.config.set(skip_validation=True) must apply in worker threads."""
  s1 = pd.Series([1.0, 2.0, 3.0], index=[0, 1, 2])
  s2 = pd.Series([1.0, 2.0, 3.0], index=[10, 11, 12])

  with pytest.raises(ValueError, match="same index"):
    ensure_same_index(s1, s2)

  try:
    config.set(skip_validation=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
      pool.submit(ensure_same_index, s1, s2).result()
  finally:
    config.reset()


def test_nonfig_preset_works_on_indicator_type():
  """nonfig 0.2.0 preset syntax works via fn.Type[...]."""
  prices = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
  sma3 = sma.Type["period":3]
  res = sma3.Config().make()(prices).to_pandas()
  expected = sma(prices, period=3).to_pandas()
  pd.testing.assert_series_equal(res, expected)


def test_optional_hyper_fields_extracted_in_config_and_search_space():
  """Hyper[T | None, ...] fields must appear in .Config and default_search_space."""
  assert "anchor_index" in vwap_anchored.Config.model_fields
  assert "anchor_datetime" in vwap_anchored.Config.model_fields
  assert vwap_anchored.Config(anchor_index=3).anchor_index == 3

  for fn in (rvol_intraday, zscore_intraday, atr_intraday):
    assert "lookback_days" in fn.Config.model_fields
    assert "lookback_days" in default_search_space(fn.Config)
    assert fn.Config(lookback_days=20).lookback_days == 20


def test_numba_kernels_preserve_nan_guards():
  """Kernels that branch on np.isnan must not elide NaN checks."""
  vals = np.array([1.0, np.nan, 3.0, 5.0], dtype=np.float64)
  keys = np.array([0, 0, 0, 0], dtype=np.int64)

  means = compute_intraday_mean_numba(vals, keys, 1)
  assert np.isnan(means[0])
  assert means[1] == 1.0
  assert means[2] == 1.0
  assert means[3] == 2.0

  m2, s2 = compute_intraday_mean_std_numba(vals, keys, 2)
  assert np.isnan(m2[0])
  assert np.isnan(m2[1])
  assert np.isnan(m2[2])
  assert m2[3] == 2.0
  assert np.isclose(s2[3], np.sqrt(2.0))

  bb_vals = np.array([1.0, np.nan, 3.0, 4.0, 5.0], dtype=np.float64)
  mid, _, _, _, _ = compute_bollinger_numba(bb_vals, 3, 2.0)
  assert np.isclose(mid[4], 4.0)

  p_arr = np.array([2.0, np.nan, 2.0, 2.0], dtype=np.float64)
  d_arr = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
  out = compute_mavp_general_numba(d_arr, p_arr, 2, 10, 1)
  assert np.isnan(out[1])


def test_time_to_key_handles_non_ns_datetime_units():
  """time_to_key must handle us and s DatetimeIndex units (pandas 3 default)."""
  expected = np.array([34200, 37800, 41400], dtype=np.int64)
  for unit in ("ns", "us", "s"):
    idx = pd.date_range("2024-01-01 09:30", periods=3, freq="1h", unit=unit)
    np.testing.assert_array_equal(time_to_key(idx), expected)

  tz_us = pd.date_range(
    "2024-01-01 09:30", periods=3, freq="1h", tz="America/New_York", unit="us"
  )
  np.testing.assert_array_equal(time_to_key(tz_us), expected)


def test_intraday_lookback_days_is_causal_and_rolling():
  """Appending future days must not change past intraday lookback outputs."""
  dates = pd.date_range("2024-01-01 10:00", periods=6, freq="1D")
  vol = pd.Series([100.0, 100.0, 200.0, 400.0, 800.0, 1600.0], index=dates)

  short_rvol = rvol_intraday(vol.iloc[:4], lookback_days=2, min_samples=2).to_pandas()
  full_rvol = rvol_intraday(vol, lookback_days=2, min_samples=2).to_pandas()
  pd.testing.assert_series_equal(short_rvol, full_rvol.iloc[:4])
  # Day 3: prior 2 days are [100, 100] -> avg=100 -> rvol=2.0
  assert np.isclose(full_rvol.iloc[2], 2.0)
  # Day 4: prior 2 days are [100, 200] -> avg=150 -> rvol=400/150
  assert np.isclose(full_rvol.iloc[3], 400.0 / 150.0)

  short_z = zscore_intraday(vol.iloc[:4], lookback_days=2, min_samples=2).to_pandas()
  full_z = zscore_intraday(vol, lookback_days=2, min_samples=2).to_pandas()
  pd.testing.assert_series_equal(short_z, full_z.iloc[:4])

  short_agg = intraday_aggregate(
    vol.iloc[:4], "mean", lookback_days=2, min_samples=1
  ).to_pandas()
  full_agg = intraday_aggregate(vol, "mean", lookback_days=2, min_samples=1).to_pandas()
  pd.testing.assert_series_equal(short_agg, full_agg.iloc[:4])

  short_stats = intraday_stats(vol.iloc[:4], lookback_days=2, min_samples=2).to_pandas()
  full_stats = intraday_stats(vol, lookback_days=2, min_samples=2).to_pandas()
  pd.testing.assert_frame_equal(short_stats, full_stats.iloc[:4])


def test_opening_range_has_no_lookahead_inside_window():
  """Bars inside the opening range must not see future opening-range highs/lows."""
  dates = pd.date_range("2024-01-01 09:30", periods=5, freq="10min")
  high = pd.Series([100.0, 120.0, 105.0, 125.0, 110.0], index=dates)
  low = pd.Series([99.0, 95.0, 98.0, 100.0, 102.0], index=dates)
  close = pd.Series([99.5, 119.0, 104.0, 124.0, 105.0], index=dates)

  res = opening_range(high, low, close, period_minutes=20).to_pandas()
  # At 09:30 (bar 0), bar 1's high of 120 has not occurred yet
  assert res["or_high"].iloc[0] == 100.0
  assert res["or_low"].iloc[0] == 99.0
  assert res["or_breakout"].iloc[0] == 0
  assert res["or_breakout"].iloc[1] == 0
  # After 09:50 (bar 2+), OR is fixed at [95, 120]
  assert res["or_high"].iloc[2] == 120.0
  assert res["or_low"].iloc[2] == 95.0
  assert res["or_breakout"].iloc[3] == 1


def test_vwap_invalid_int_anchor_and_tz_aware_no_warning():
  """vwap rejects non-positive/bool integer anchors and handles tz-aware indexes cleanly."""
  dates = pd.date_range("2024-01-01 09:30", periods=6, freq="1h", tz="America/New_York")
  high = pd.Series([102.0] * 6, index=dates)
  low = pd.Series([98.0] * 6, index=dates)
  close = pd.Series([100.0] * 6, index=dates)
  vol = pd.Series([1000.0] * 6, index=dates)

  for bad_anchor in (0, -1, True, False):
    with pytest.raises(ValueError, match="positive int"):
      vwap(high, low, close, vol, anchor=bad_anchor)

  # Should not emit UserWarning under pytest -W error
  res_d = vwap(high, low, close, vol, anchor="D").to_pandas()
  res_w = vwap(high, low, close, vol, anchor="W").to_pandas()
  assert np.allclose(res_d, 100.0)
  assert np.allclose(res_w, 100.0)


def test_mavp_validates_matype_minperiod_and_index():
  """mavp rejects unsupported matypes, inverted bounds, and misaligned indexes."""
  idx = pd.RangeIndex(5)
  data = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=idx)
  periods = pd.Series([2.0, 2.0, 3.0, 3.0, 2.0], index=idx)

  for bad_matype in (-1, 7, 8):
    with pytest.raises(ValueError, match="Unsupported matype"):
      mavp(data, periods, matype=bad_matype)

  with pytest.raises(ValueError, match="minperiod"):
    mavp(data, periods, minperiod=10, maxperiod=5)

  misaligned = pd.Series([2.0, 2.0, 3.0, 3.0, 2.0], index=pd.RangeIndex(1, 6))
  with pytest.raises(ValueError, match="same index"):
    mavp(data, misaligned)


def test_multi_series_indicators_reject_misaligned_indexes():
  """Multi-Series indicators consistently reject mismatched indexes."""
  idx1 = pd.date_range("2024-01-01", periods=10, freq="1D")
  idx2 = pd.date_range("2024-01-02", periods=10, freq="1D")
  o = pd.Series(np.linspace(100, 109, 10), index=idx1)
  h = pd.Series(np.linspace(102, 111, 10), index=idx1)
  low_bad = pd.Series(np.linspace(98, 107, 10), index=idx2)
  c = pd.Series(np.linspace(101, 110, 10), index=idx1)
  v = pd.Series(np.full(10, 1000.0), index=idx1)

  with pytest.raises(ValueError, match="same index"):
    ibs(h, low_bad, c)
  with pytest.raises(ValueError, match="same index"):
    bvc(h, low_bad, c, v)
  with pytest.raises(ValueError, match="same index"):
    adx(h, low_bad, c)
  with pytest.raises(ValueError, match="same index"):
    stoch(h, low_bad, c)
  with pytest.raises(ValueError, match="same index"):
    obv(c, pd.Series(np.full(10, 1000.0), index=idx2))
  with pytest.raises(ValueError, match="same index"):
    cdl_doji(o, h, low_bad, c)


def test_rsi_raw_matches_rsi():
  """rsi_raw matches public rsi output bit-for-bit."""
  rng = np.random.default_rng(42)
  prices = pd.Series(100.0 + np.cumsum(rng.normal(0, 1, 200)))
  expected = rsi(prices, window=14).value
  actual = rsi_raw(prices.to_numpy(dtype=np.float64, copy=False), window=14)
  np.testing.assert_array_equal(actual, expected)


def test_previously_untested_public_helpers():
  """Cover ma, atr_intraday, macdext, macdfix, trim_nans, and clean_extreme."""
  prices = pd.Series(np.linspace(100.0, 150.0, 60))

  for matype in range(9):
    res = ma(prices, period=5, matype=matype)
    assert hasattr(res, "to_pandas")
  with pytest.raises(ValueError, match="Invalid matype"):
    ma(prices, period=5, matype=99)

  ext = macdext(prices, fast_period=5, fast_matype=0, slow_period=10, slow_matype=1)
  assert len(ext.macd) == len(prices)
  fix = macdfix(prices, signal_period=5)
  assert len(fix.macd) == len(prices)

  dates = pd.date_range("2024-01-01 09:30", periods=5, freq="1D")
  ohlc = pd.DataFrame(
    {
      "high": [102.0, 104.0, 106.0, 108.0, 110.0],
      "low": [100.0, 100.0, 100.0, 100.0, 100.0],
      "close": [101.0, 102.0, 103.0, 104.0, 105.0],
    },
    index=dates,
  )
  ai = atr_intraday(ohlc, lookback_days=3, min_samples=2).to_pandas()
  assert len(ai) == 5
  assert np.isnan(ai.iloc[0])
  assert np.isfinite(ai.iloc[4])

  s_nan = pd.Series([np.nan, 1.0, 2.0, 100.0])
  assert len(trim_nans(s_nan)) == 3
  df_nan = pd.DataFrame({"a": [np.nan, 1.0, 2.0, 100.0]})
  assert len(trim_nans(df_nan)) == 3
  assert clean_extreme(pd.Series([1.0, 1.0, 1.0, 1.0, 100.0]), sigma=1.0).max() < 100.0
  assert (
    clean_extreme(pd.DataFrame({"a": [1.0, 1.0, 1.0, 1.0, 100.0]}), sigma=1.0)[
      "a"
    ].max()
    < 100.0
  )
