"""Tests for Bulk Volume Classification (BVC) indicator."""

import numpy as np
import pandas as pd
import pytest
from datawarden import ValidationError

from indikator import bvc


def test_bvc_standard():
  """Test standard BVC calculation with known values."""
  high = pd.Series([100, 110, 105, 120])
  low = pd.Series([90, 100, 95, 110])
  close = pd.Series([95, 105, 105, 110])  # Z = 0.5, 0.5, 1.0, 0.0
  volume = pd.Series([1000, 2000, 1500, 3000])

  result = bvc(high, low, close, volume).to_pandas()

  # Z-values (close position in range)
  # 95 is mid of (90, 100) -> 0.5
  # 105 is mid of (100, 110) -> 0.5
  # 105 is high of (95, 105) -> 1.0
  # 110 is low of (110, 120) -> 0.0
  expected_z = np.array([0.5, 0.5, 1.0, 0.0])
  np.testing.assert_allclose(result["bvc_z"].values, expected_z)

  # Buy Volume
  expected_buy = volume.values * expected_z
  np.testing.assert_allclose(result["buy_volume"].values, expected_buy)

  # Sell Volume
  expected_sell = volume.values * (1.0 - expected_z)
  np.testing.assert_allclose(result["sell_volume"].values, expected_sell)

  # Bar Delta
  expected_delta = expected_buy - expected_sell
  np.testing.assert_allclose(result["bar_delta"].values, expected_delta)

  # Cumulative Delta
  expected_cum_delta = np.cumsum(expected_delta)
  np.testing.assert_allclose(result["cumulative_delta"].values, expected_cum_delta)


def test_bvc_zero_range():
  """Test BVC with zero-range bars (high == low)."""
  high = pd.Series([100, 100, 100])
  low = pd.Series([100, 100, 100])
  close = pd.Series([100, 100, 100])
  volume = pd.Series([1000, 1000, 1000])

  result = bvc(high, low, close, volume).to_pandas()

  # Should fallback to Z=0.5
  np.testing.assert_allclose(result["bvc_z"].values, 0.5)
  np.testing.assert_allclose(result["buy_volume"].values, 500.0)
  np.testing.assert_allclose(result["sell_volume"].values, 500.0)
  np.testing.assert_allclose(result["bar_delta"].values, 0.0)
  np.testing.assert_allclose(result["cumulative_delta"].values, 0.0)


def test_bvc_bad_data_clamping():
  """Test BVC with data errors (close outside high-low range)."""
  high = pd.Series([100, 100])
  low = pd.Series([90, 90])
  close = pd.Series([110, 80])  # Above high, below low
  volume = pd.Series([1000, 1000])

  result = bvc(high, low, close, volume).to_pandas()

  # Should be clipped to 1.0 and 0.0
  expected_z = np.array([1.0, 0.0])
  np.testing.assert_allclose(result["bvc_z"].values, expected_z)


def test_bvc_validation():
  """Test that BVC validates inputs for Finite/NotEmpty."""
  high = pd.Series([100, np.nan])
  low = pd.Series([90, 90])
  close = pd.Series([95, 95])
  volume = pd.Series([1000, 1000])

  with pytest.raises(ValidationError):
    bvc(high, low, close, volume)

  with pytest.raises(ValidationError):
    bvc(pd.Series([]), pd.Series([]), pd.Series([]), pd.Series([]))
