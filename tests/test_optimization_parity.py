"""Strict TA-Lib and reference parity tests for performance-optimized kernels."""

import numpy as np
import pandas as pd
import pytest

import indikator as ind

talib = pytest.importorskip("talib")


@pytest.fixture(scope="module")
def ohlc_data():
  """Generate a 10,000-bar OHLC dataset with realistic volatility for parity checks."""
  rng = np.random.default_rng(12345)
  n = 10_000
  close = 100.0 + np.cumsum(rng.normal(0.0, 1.0, n))
  open_ = close + rng.normal(0.0, 0.5, n)
  high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.8, n))
  low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.8, n))
  idx = pd.date_range("2020-01-01", periods=n, freq="1h")
  return (
    pd.Series(open_, index=idx),
    pd.Series(high, index=idx),
    pd.Series(low, index=idx),
    pd.Series(close, index=idx),
    open_,
    high,
    low,
    close,
  )


def test_cycle_ht_parity_with_talib(ohlc_data):
  """HT_DCPHASE, HT_SINE, and HT_TRENDMODE must match TA-Lib closely."""
  _, _, _, s_c, _, _, _, close = ohlc_data

  got_phase = ind.ht_dcphase(s_c).value
  exp_phase = talib.HT_DCPHASE(close)
  np.testing.assert_array_equal(np.isnan(got_phase), np.isnan(exp_phase))
  valid = ~np.isnan(exp_phase)
  np.testing.assert_allclose(got_phase[valid], exp_phase[valid], atol=1e-7, rtol=1e-9)

  sine_res = ind.ht_sine(s_c)
  exp_sine, exp_lead = talib.HT_SINE(close)
  np.testing.assert_array_equal(np.isnan(sine_res.sine), np.isnan(exp_sine))
  valid_s = ~np.isnan(exp_sine)
  np.testing.assert_allclose(sine_res.sine[valid_s], exp_sine[valid_s], atol=1e-9)
  np.testing.assert_allclose(sine_res.leadsine[valid_s], exp_lead[valid_s], atol=1e-9)

  got_mode = ind.ht_trendmode(s_c).value
  exp_mode = talib.HT_TRENDMODE(close)
  valid_m = ~np.isnan(got_mode)
  np.testing.assert_array_equal(got_mode[valid_m], exp_mode[valid_m])


@pytest.mark.parametrize(("period", "vfactor"), [(2, 0.5), (5, 0.7), (14, 0.8)])
def test_t3_parity_with_talib(ohlc_data, period, vfactor):
  """T3 must match TA-Lib across periods and volume factors."""
  _, _, _, s_c, _, _, _, close = ohlc_data
  got = ind.t3(s_c, period=period, vfactor=vfactor).value
  exp = talib.T3(close, timeperiod=period, vfactor=vfactor)
  np.testing.assert_array_equal(np.isnan(got), np.isnan(exp))
  valid = ~np.isnan(exp)
  np.testing.assert_allclose(got[valid], exp[valid], atol=1e-10, rtol=1e-12)


@pytest.mark.parametrize("period", [1, 10, 50])
def test_mom_parity_with_talib(ohlc_data, period):
  """MOM must match TA-Lib bit-for-bit."""
  _, _, _, s_c, _, _, _, close = ohlc_data
  got = ind.mom(s_c, period=period).value
  exp = talib.MOM(close, timeperiod=period)
  np.testing.assert_array_equal(np.isnan(got), np.isnan(exp))
  valid = ~np.isnan(exp)
  np.testing.assert_array_equal(got[valid], exp[valid])


@pytest.mark.parametrize(
  ("ind_fn", "talib_fn"),
  [
    (ind.cdl_long_line, talib.CDLLONGLINE),
    (ind.cdl_hikkake, talib.CDLHIKKAKE),
    (ind.cdl_hikkake_mod, talib.CDLHIKKAKEMOD),
    (ind.cdl_xsidegap3methods, talib.CDLXSIDEGAP3METHODS),
    (ind.cdl_doji, talib.CDLDOJI),
    (ind.cdl_conceal_baby_swallow, talib.CDLCONCEALBABYSWALL),
    (ind.cdl_spinning_top, talib.CDLSPINNINGTOP),
    (ind.cdl_engulfing, talib.CDLENGULFING),
    (ind.cdl_evening_doji_star, talib.CDLEVENINGDOJISTAR),
    (ind.cdl_3line_strike, talib.CDL3LINESTRIKE),
  ],
)
def test_cdl_parity_with_talib(ohlc_data, ind_fn, talib_fn):
  """CDL patterns must match TA-Lib exactly across 10,000 bars."""
  s_o, s_h, s_l, s_c, open_, high, low, close = ohlc_data
  got = ind_fn(s_o, s_h, s_l, s_c).to_numpy()
  exp = talib_fn(open_, high, low, close)
  np.testing.assert_array_equal(got, exp)


def test_opening_range_parity_with_pandas_reference():  # noqa: PLR0914
  """opening_range must match causal Pandas reference across multi-day & tz data."""
  rng = np.random.default_rng(7)
  day1 = pd.date_range("2024-01-02 09:30", periods=60, freq="1min")
  day2 = pd.date_range("2024-01-03 10:00", periods=45, freq="1min")
  day3 = pd.date_range("2024-01-04 09:30", periods=10, freq="1min")
  idx = day1.append(day2).append(day3)

  close = pd.Series(100.0 + np.cumsum(rng.normal(0, 0.2, len(idx))), index=idx)
  high = close + np.abs(rng.normal(0, 0.3, len(idx)))
  low = close - np.abs(rng.normal(0, 0.3, len(idx)))

  # Reference causal Pandas implementation
  session_date = idx.normalize()
  df = pd.DataFrame({"high": high, "low": low, "close": close, "date": session_date})
  start_times = idx.to_series(index=idx).groupby(session_date).transform("min")
  is_or = (idx - pd.DatetimeIndex(start_times)) < pd.Timedelta(minutes=30)
  or_high_ref = (
    df["high"]
    .where(is_or)
    .groupby(session_date)
    .transform(lambda s: s.cummax().ffill())
  )
  or_low_ref = (
    df["low"].where(is_or).groupby(session_date).transform(lambda s: s.cummin().ffill())
  )
  or_mid_ref = (or_high_ref + or_low_ref) / 2.0
  or_range_ref = or_high_ref - or_low_ref
  breakout_ref = np.zeros(len(idx), dtype=np.int8)
  after_or = ~np.asarray(is_or, dtype=np.bool_)
  breakout_ref[after_or & (close.to_numpy() > or_high_ref.to_numpy())] = 1
  breakout_ref[after_or & (close.to_numpy() < or_low_ref.to_numpy())] = -1

  got = ind.opening_range(high, low, close, period_minutes=30).to_pandas()
  np.testing.assert_allclose(got["or_high"].to_numpy(), or_high_ref.to_numpy())
  np.testing.assert_allclose(got["or_low"].to_numpy(), or_low_ref.to_numpy())
  np.testing.assert_allclose(got["or_mid"].to_numpy(), or_mid_ref.to_numpy())
  np.testing.assert_allclose(got["or_range"].to_numpy(), or_range_ref.to_numpy())
  np.testing.assert_array_equal(got["or_breakout"].to_numpy(), breakout_ref)
