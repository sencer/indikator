"""Tests for IBS (Internal Bar Strength) indicator."""

import numpy as np
import pandas as pd
import pytest
from datawarden import ValidationError

from indikator import ibs


def test_ibs_standard():
  """Test standard IBS calculation with known values."""
  high = pd.Series([100, 110, 105, 120])
  low = pd.Series([90, 100, 95, 110])
  close = pd.Series([95, 105, 105, 110])

  # Expected calculation: (close - low) / (high - low)
  # 1: (95 - 90) / (100 - 90) = 5 / 10 = 0.5
  # 2: (105 - 100) / (110 - 100) = 5 / 10 = 0.5
  # 3: (105 - 95) / (105 - 95) = 10 / 10 = 1.0
  # 4: (110 - 110) / (120 - 110) = 0 / 10 = 0.0
  expected = np.array([0.5, 0.5, 1.0, 0.0])

  result = ibs(high, low, close).to_pandas()
  np.testing.assert_allclose(result.values, expected)


def test_ibs_zero_range():
  """Test IBS with zero-range bars (high == low)."""
  high = pd.Series([100, 100, 100])
  low = pd.Series([100, 100, 100])
  close = pd.Series([100, 100, 100])

  # Should fallback to 0.5
  result = ibs(high, low, close).to_pandas()
  np.testing.assert_allclose(result.values, 0.5)


def test_ibs_clamping():
  """Test IBS with data errors (close outside high-low range)."""
  high = pd.Series([100, 100])
  low = pd.Series([90, 90])
  close = pd.Series([110, 80])  # Above high, below low

  # Should be clipped to 1.0 and 0.0
  expected = np.array([1.0, 0.0])
  result = ibs(high, low, close).to_pandas()
  np.testing.assert_allclose(result.values, expected)


def test_ibs_validation():
  """Test that IBS validates inputs."""
  high = pd.Series([100, np.nan])
  low = pd.Series([90, 90])
  close = pd.Series([95, 95])

  with pytest.raises(ValidationError):
    ibs(high, low, close)
