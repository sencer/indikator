"""Indikator - Technical indicators library."""

from __future__ import annotations

__version__ = "0.2.1"

import os
from pathlib import Path
import tempfile

if "NUMBA_CACHE_DIR" not in os.environ:
  cache_dir = Path(tempfile.gettempdir()) / "indikator-numba-cache"
  cache_dir.mkdir(parents=True, exist_ok=True)
  os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)

# Monkeypatch pandas for runtime subscriptability (e.g. pd.Series[float])
import pandas as pd

try:
  if not hasattr(pd.Series, "__class_getitem__"):
    pd.Series.__class_getitem__ = classmethod(lambda cls, _: cls)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownLambdaType, reportUnknownArgumentType]
  if not hasattr(pd.DataFrame, "__class_getitem__"):
    pd.DataFrame.__class_getitem__ = classmethod(lambda cls, _: cls)  # pyright: ignore[reportAttributeAccessIssue, reportUnknownLambdaType, reportUnknownArgumentType]
except Exception:  # noqa: S110, BLE001
  pass

from indikator.ad import ad
from indikator.adosc import adosc
from indikator.adx import (
  adx,
  adx_with_di,
  adxr,
  dx,
  minus_di,
  minus_dm,
  plus_di,
  plus_dm,
)
from indikator.apo import apo
from indikator.aroon import aroon, aroonosc
from indikator.atr import atr, atr_intraday, trange
from indikator.avgprice import avgprice
from indikator.beta import beta, beta_statistical
from indikator.bollinger import bollinger_bands
from indikator.bop import bop
from indikator.bvc import bvc
from indikator.cci import cci
from indikator.cdl import (
  cdl_2crows,
  cdl_3black_crows,
  cdl_3inside,
  cdl_3line_strike,
  cdl_3outside,
  cdl_3stars_in_south,
  cdl_3white_soldiers,
  cdl_abandoned_baby,
  cdl_advance_block,
  cdl_belt_hold,
  cdl_breakaway,
  cdl_closing_marubozu,
  cdl_conceal_baby_swallow,
  cdl_counterattack,
  cdl_dark_cloud_cover,
  cdl_doji,
  cdl_doji_star,
  cdl_dragonfly_doji,
  cdl_engulfing,
  cdl_evening_doji_star,
  cdl_evening_star,
  cdl_gap_side_by_side_white,
  cdl_gravestone_doji,
  cdl_hammer,
  cdl_hanging_man,
  cdl_harami,
  cdl_harami_cross,
  cdl_high_wave,
  cdl_hikkake,
  cdl_hikkake_mod,
  cdl_homing_pigeon,
  cdl_identical_3crows,
  cdl_in_neck,
  cdl_inverted_hammer,
  cdl_kicking,
  cdl_kicking_by_length,
  cdl_ladder_bottom,
  cdl_long_legged_doji,
  cdl_long_line,
  cdl_marubozu,
  cdl_mat_hold,
  cdl_matching_low,
  cdl_morning_doji_star,
  cdl_morning_star,
  cdl_on_neck,
  cdl_piercing,
  cdl_rickshaw_man,
  cdl_rise_fall_3methods,
  cdl_separating_lines,
  cdl_shooting_star,
  cdl_short_line,
  cdl_spinning_top,
  cdl_stalled_pattern,
  cdl_stick_sandwich,
  cdl_takuri,
  cdl_tasuki_gap,
  cdl_thrusting,
  cdl_tristar,
  cdl_unique_3river,
  cdl_upside_gap_two_crows,
  cdl_xsidegap3methods,
)
from indikator.churn_factor import churn_factor
from indikator.cmo import cmo
from indikator.correl import correl
from indikator.cycle import (
  ht_dcperiod,
  ht_dcphase,
  ht_phasor,
  ht_sine,
  ht_trendline,
  ht_trendmode,
)
from indikator.dema import dema
from indikator.ema import ema
from indikator.ibs import ibs
from indikator.kama import kama
from indikator.legs import legs
from indikator.linearreg import (
  linearreg,
  linearreg_angle,
  linearreg_intercept,
  linearreg_slope,
  tsf,
)
from indikator.ma import ma
from indikator.macd import macd, macdext, macdfix
from indikator.math_transform import (
  acos,
  asin,
  atan,
  ceil,
  cos,
  cosh,
  exp,
  floor,
  ln,
  log10,
  sin,
  sinh,
  sqrt,
  tan,
  tanh,
)
from indikator.mavp import mavp
from indikator.medprice import medprice
from indikator.mesa import mama
from indikator.mfi import mfi
from indikator.midpoint import midpoint
from indikator.midprice import midprice
from indikator.minmax import (
  max_index,
  max_val,
  min_index,
  min_val,
  minmax,
  minmaxindex,
  sum_val,
)
from indikator.mom import mom
from indikator.natr import natr
from indikator.obv import obv
from indikator.opening_range import opening_range
from indikator.pivots import pivots
from indikator.ppo import ppo
from indikator.raw import (
  atr_raw,
  bollinger_bands_raw,
  ibs_raw,
  mfi_raw,
  midprice_raw,
  minmax_raw,
  rsi_raw,
  rvol_intraday_raw,
  rvol_raw,
  sma_raw,
  stddev_raw,
  stoch_raw,
  var_raw,
  vwap_raw,
  wma_raw,
  zscore_intraday_raw,
  zscore_raw,
)
from indikator.roc import roc, rocp, rocr, rocr100
from indikator.rsi import rsi
from indikator.rvol import rvol, rvol_intraday
from indikator.sar import sar, sarext
from indikator.sector_correlation import sector_correlation
from indikator.slope import slope
from indikator.sma import sma
from indikator.stddev import stddev
from indikator.stoch import stoch, stochf
from indikator.stochrsi import stochrsi
from indikator.t3 import t3
from indikator.tema import tema
from indikator.trima import trima
from indikator.trix import trix
from indikator.typprice import typprice
from indikator.ultosc import ultosc
from indikator.var import var
from indikator.vwap import vwap, vwap_anchored
from indikator.wclprice import wclprice
from indikator.willr import willr
from indikator.wma import wma
from indikator.zscore import zscore, zscore_intraday

__all__ = [
  "acos",
  "ad",
  "adosc",
  "adx",
  "adx_with_di",
  "adxr",
  "apo",
  "aroon",
  "aroonosc",
  "asin",
  "atan",
  "atr",
  "atr_intraday",
  "atr_raw",
  "avgprice",
  "beta",
  "beta_statistical",
  "bollinger_bands",
  "bollinger_bands_raw",
  "bop",
  "bvc",
  "cci",
  "cdl_2crows",
  "cdl_3black_crows",
  "cdl_3inside",
  "cdl_3line_strike",
  "cdl_3outside",
  "cdl_3stars_in_south",
  "cdl_3white_soldiers",
  "cdl_abandoned_baby",
  "cdl_advance_block",
  "cdl_belt_hold",
  "cdl_breakaway",
  "cdl_closing_marubozu",
  "cdl_conceal_baby_swallow",
  "cdl_counterattack",
  "cdl_dark_cloud_cover",
  "cdl_doji",
  "cdl_doji_star",
  "cdl_dragonfly_doji",
  "cdl_engulfing",
  "cdl_evening_doji_star",
  "cdl_evening_star",
  "cdl_gap_side_by_side_white",
  "cdl_gravestone_doji",
  "cdl_hammer",
  "cdl_hanging_man",
  "cdl_harami",
  "cdl_harami_cross",
  "cdl_high_wave",
  "cdl_hikkake",
  "cdl_hikkake_mod",
  "cdl_homing_pigeon",
  "cdl_identical_3crows",
  "cdl_in_neck",
  "cdl_inverted_hammer",
  "cdl_kicking",
  "cdl_kicking_by_length",
  "cdl_ladder_bottom",
  "cdl_long_legged_doji",
  "cdl_long_line",
  "cdl_marubozu",
  "cdl_mat_hold",
  "cdl_matching_low",
  "cdl_morning_doji_star",
  "cdl_morning_star",
  "cdl_on_neck",
  "cdl_piercing",
  "cdl_rickshaw_man",
  "cdl_rise_fall_3methods",
  "cdl_separating_lines",
  "cdl_shooting_star",
  "cdl_short_line",
  "cdl_spinning_top",
  "cdl_stalled_pattern",
  "cdl_stick_sandwich",
  "cdl_takuri",
  "cdl_tasuki_gap",
  "cdl_thrusting",
  "cdl_tristar",
  "cdl_unique_3river",
  "cdl_upside_gap_two_crows",
  "cdl_xsidegap3methods",
  "ceil",
  "churn_factor",
  "cmo",
  "correl",
  "cos",
  "cosh",
  "dema",
  "dx",
  "ema",
  "exp",
  "floor",
  "ht_dcperiod",
  "ht_dcphase",
  "ht_phasor",
  "ht_sine",
  "ht_trendline",
  "ht_trendmode",
  "ibs",
  "ibs_raw",
  "kama",
  "legs",
  "linearreg",
  "linearreg_angle",
  "linearreg_intercept",
  "linearreg_slope",
  "ln",
  "log10",
  "ma",
  "macd",
  "macdext",
  "macdfix",
  "mama",
  "mavp",
  "max_index",
  "max_val",
  "medprice",
  "mfi",
  "mfi_raw",
  "midpoint",
  "midprice",
  "midprice_raw",
  "min_index",
  "min_val",
  "minmax",
  "minmax_raw",
  "minmaxindex",
  "minus_di",
  "minus_dm",
  "mom",
  "natr",
  "obv",
  "opening_range",
  "pivots",
  "plus_di",
  "plus_dm",
  "ppo",
  "roc",
  "rocp",
  "rocr",
  "rocr100",
  "rsi",
  "rsi_raw",
  "rvol",
  "rvol_intraday",
  "rvol_intraday_raw",
  "rvol_raw",
  "sar",
  "sarext",
  "sector_correlation",
  "sin",
  "sinh",
  "slope",
  "sma",
  "sma_raw",
  "sqrt",
  "stddev",
  "stddev_raw",
  "stoch",
  "stoch_raw",
  "stochf",
  "stochrsi",
  "sum_val",
  "t3",
  "tan",
  "tanh",
  "tema",
  "trange",
  "trima",
  "trix",
  "tsf",
  "typprice",
  "ultosc",
  "var",
  "var_raw",
  "vwap",
  "vwap_anchored",
  "vwap_raw",
  "wclprice",
  "willr",
  "wma",
  "wma_raw",
  "zscore",
  "zscore_intraday",
  "zscore_intraday_raw",
  "zscore_raw",
]
