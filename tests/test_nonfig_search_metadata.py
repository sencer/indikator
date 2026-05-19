from nonfig import LogScale, PowersSpec, default_search_space, flatten_config

from indikator.adosc import adosc
from indikator.adx import adx, plus_di
from indikator.apo import apo
from indikator.aroon import aroon
from indikator.atr import atr
from indikator.beta import beta
from indikator.bollinger import bollinger_bands
from indikator.cci import cci
from indikator.churn_factor import churn_factor
from indikator.cmo import cmo
from indikator.correl import correl
from indikator.dema import dema
from indikator.ema import ema
from indikator.kama import kama
from indikator.legs import legs
from indikator.linearreg import linearreg
from indikator.ma import ma
from indikator.macd import macd
from indikator.mavp import mavp
from indikator.mfi import mfi
from indikator.midpoint import midpoint
from indikator.midprice import midprice
from indikator.natr import natr
from indikator.opening_range import opening_range
from indikator.pivots import pivots
from indikator.ppo import ppo
from indikator.roc import roc
from indikator.rsi import rsi
from indikator.rvol import rvol
from indikator.sar import sar
from indikator.sector_correlation import sector_correlation
from indikator.slope import slope
from indikator.sma import sma
from indikator.stddev import stddev
from indikator.stoch import stoch
from indikator.stochrsi import stochrsi
from indikator.t3 import t3
from indikator.trima import trima
from indikator.ultosc import ultosc
from indikator.vwap import vwap
from indikator.willr import willr
from indikator.wma import wma
from indikator.zscore import zscore


def _has_bound(metadata: tuple[object, ...], name: str, value: object) -> bool:
  return any(getattr(item, name, None) == value for item in metadata)


def _has_type(metadata: tuple[object, ...], cls: type[object]) -> bool:
  return any(isinstance(item, cls) for item in metadata)


def test_default_search_space_extracts_core_indicator_suggestions():
  rsi_space = default_search_space(rsi.Config)
  macd_space = default_search_space(macd.Config)
  bollinger_space = default_search_space(bollinger_bands.Config)
  ema_space = default_search_space(ema.Config)
  sar_space = default_search_space(sar.Config)
  sma_space = default_search_space(sma.Config)
  stoch_space = default_search_space(stoch.Config)
  roc_space = default_search_space(roc.Config)
  mfi_space = default_search_space(mfi.Config)
  cci_space = default_search_space(cci.Config)
  willr_space = default_search_space(willr.Config)
  adosc_space = default_search_space(adosc.Config)

  assert rsi_space["window"].default == 14
  assert _has_bound(rsi_space["window"].metadata, "ge", 2)
  assert _has_bound(rsi_space["window"].suggested, "le", 160)
  assert LogScale in rsi_space["epsilon"].suggested
  assert _has_type(rsi_space["epsilon"].suggested, PowersSpec)

  assert macd_space["fast_period"].default == 12
  assert _has_bound(macd_space["slow_period"].suggested, "le", 365)

  assert bollinger_space["num_std"].default == 2.0
  assert _has_bound(bollinger_space["num_std"].suggested, "le", 5.0)
  assert _has_bound(bollinger_space["num_std"].suggested, "multiple_of", 0.25)

  assert ema_space["period"].default == 20
  assert _has_bound(ema_space["period"].suggested, "le", 365)
  assert _has_bound(sar_space["acceleration"].suggested, "multiple_of", 0.01)
  assert _has_bound(sma_space["period"].suggested, "le", 365)
  assert _has_bound(stoch_space["k_period"].suggested, "le", 160)
  assert _has_bound(stoch_space["k_slowing"].suggested, "le", 20)
  assert _has_bound(roc_space["period"].suggested, "le", 160)
  assert LogScale in mfi_space["epsilon"].suggested
  assert _has_type(mfi_space["epsilon"].suggested, PowersSpec)
  assert _has_bound(cci_space["constant"].suggested, "multiple_of", 0.001)
  assert _has_bound(willr_space["period"].suggested, "le", 160)
  assert _has_bound(adosc_space["slow_period"].suggested, "le", 365)


def test_default_search_space_extracts_next_batch_period_suggestions():
  assert _has_bound(default_search_space(adx.Config)["period"].suggested, "le", 160)
  assert _has_bound(default_search_space(plus_di.Config)["period"].suggested, "le", 160)
  assert _has_bound(default_search_space(aroon.Config)["period"].suggested, "le", 160)
  assert _has_bound(default_search_space(cmo.Config)["period"].suggested, "le", 160)
  assert _has_bound(default_search_space(natr.Config)["period"].suggested, "le", 160)


def test_default_search_space_extracts_next_batch_ma_suggestions():
  dema_space = default_search_space(dema.Config)
  trima_space = default_search_space(trima.Config)
  wma_space = default_search_space(wma.Config)
  kama_space = default_search_space(kama.Config)
  apo_space = default_search_space(apo.Config)
  ppo_space = default_search_space(ppo.Config)
  ma_space = default_search_space(ma.Config)
  mavp_space = default_search_space(mavp.Config)

  assert _has_bound(dema_space["period"].suggested, "le", 365)
  assert _has_bound(trima_space["period"].suggested, "le", 365)
  assert _has_bound(wma_space["period"].suggested, "le", 365)
  assert _has_bound(kama_space["slow_period"].suggested, "le", 365)
  assert _has_bound(apo_space["matype"].suggested, "le", 1)
  assert _has_bound(ppo_space["slow_period"].suggested, "le", 365)
  assert _has_bound(ma_space["matype"].suggested, "le", 8)
  assert _has_bound(mavp_space["maxperiod"].suggested, "le", 365)


def test_default_search_space_extracts_next_batch_numeric_suggestions():
  stddev_space = default_search_space(stddev.Config)
  t3_space = default_search_space(t3.Config)

  assert _has_bound(stddev_space["nbdev"].suggested, "multiple_of", 0.25)
  assert _has_bound(t3_space["vfactor"].suggested, "multiple_of", 0.05)


def test_default_search_space_extracts_bombard_batch_suggestions():
  le_cases = (
    (beta, "period", 160),
    (correl, "period", 160),
    (linearreg, "period", 365),
    (midpoint, "period", 160),
    (midprice, "period", 160),
    (sector_correlation, "period", 365),
    (ultosc, "period3", 160),
    (slope, "window", 365),
    (stochrsi, "rsi_period", 160),
    (zscore, "period", 160),
    (rvol, "window", 160),
    (opening_range, "period_minutes", 390),
  )

  for fn, field, expected in le_cases:
    assert _has_bound(default_search_space(fn.Config)[field].suggested, "le", expected)

  assert _has_bound(
    default_search_space(opening_range.Config)["period_minutes"].suggested,
    "multiple_of",
    5,
  )
  assert _has_bound(default_search_space(legs.Config)["deviation"].suggested, "le", 1.0)
  assert _has_bound(
    default_search_space(legs.Config)["deviation"].suggested, "multiple_of", 0.01
  )
  assert LogScale in default_search_space(churn_factor.Config)["epsilon"].suggested
  assert LogScale in default_search_space(rvol.Config)["epsilon"].suggested


def test_default_search_space_extracts_categorical_choices_and_anchor_suggestions():
  pivots_space = default_search_space(pivots.Config)
  legs_space = default_search_space(legs.Config)
  vwap_space = default_search_space(vwap.Config)

  assert pivots_space["method"].choices == (
    "standard",
    "fibonacci",
    "woodie",
    "camarilla",
  )
  assert pivots_space["anchor"].suggested == ("D", "W", "M")
  assert legs_space["method"].choices == ("percentage", "absolute")
  assert vwap_space["anchor"].suggested == ("D", "W", "M", 390)


def test_suggested_metadata_does_not_enforce_validation():
  assert rsi.Config(window=150).window == 150
  assert bollinger_bands.Config(num_std=5.5).num_std == 5.5
  assert sma.Config(period=250).period == 250
  assert stoch.Config(k_slowing=30).k_slowing == 30
  assert roc.Config(period=150).period == 150
  assert cci.Config(constant=0.1234).constant == 0.1234
  assert dema.Config(period=500).period == 500
  assert ma.Config(matype=99).matype == 99
  assert t3.Config(vfactor=1.25).vfactor == 1.25


def test_flatten_config_handles_indicator_configs():
  flat = flatten_config({
    "trend": {
      "atr": atr.Config(period=21),
      "ema": ema.Config(period=50),
    },
    "momentum": rsi.Config(window=14),
  })

  assert flat["trend__atr__period"] == 21
  assert flat["trend__ema__period"] == 50
  assert flat["momentum__window"] == 14
