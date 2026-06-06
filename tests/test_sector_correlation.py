"""Tests for Sector Correlation."""

import numpy as np
import pandas as pd

from indikator.sector_correlation import sector_correlation


def test_correlation_basic():
  """Test basic correlation."""
  # Perfectly correlated
  s1 = pd.Series([1, 2, 3, 4, 5])
  s2 = pd.Series([2, 4, 6, 8, 10])

  result = sector_correlation(s1, s2, period=3)
  assert hasattr(result, "to_pandas")
  res = result.to_pandas()

  assert res.name == "correlation"

  # Correlation of 1.0 (after window)
  valid = res.dropna()
  assert np.allclose(valid, 1.0)


def test_correlation_inverse():
  """Test inverse correlation."""
  s1 = pd.Series([1, 2, 3, 4, 5])
  s2 = pd.Series([5, 4, 3, 2, 1])

  result = sector_correlation(s1, s2, period=3)
  res = result.to_pandas()

  valid = res.dropna()
  assert np.allclose(valid, -1.0)


def test_correlation_alignment():
  """Test alignment of indices."""
  idx1 = pd.date_range("2024-01-01", periods=5)
  idx2 = pd.date_range("2024-01-01", periods=5)

  s1 = pd.Series(np.arange(5), index=idx1)
  s2 = pd.Series(np.arange(5), index=idx2)

  # Remove one from s2
  s2 = s2.drop(idx2[2])

  # Correlation should handle missing data (by alignment)
  result = sector_correlation(s1, s2, period=3)
  res = result.to_pandas()

  assert len(res) == 5
  # Where mismatch happens, might be NaN if rolling window affected


def test_sector_correlation_matches_pandas_for_aligned_index():
  """Aligned inputs should match pandas rolling corr while using the fast path."""
  rng = np.random.default_rng(42)
  index = pd.date_range("2024-01-01", periods=100, freq="1h")
  stock = pd.Series(rng.normal(size=100), index=index)
  sector = pd.Series(stock * 0.7 + rng.normal(scale=0.2, size=100), index=index)

  result = sector_correlation(stock, sector, period=20).to_pandas()
  expected = stock.rolling(window=20).corr(sector).rename("correlation")

  pd.testing.assert_series_equal(result, expected)


def test_sector_correlation_misaligned_index_matches_pandas_fallback():
  """Sparse sector indexes should keep pandas alignment semantics."""
  stock_dates = pd.date_range("2024-01-01", periods=6, freq="1h")
  sector_dates = stock_dates.delete(2)
  stock = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], index=stock_dates)
  sector = pd.Series([1.0, 2.0, 4.0, 5.0, 6.0], index=sector_dates)

  result = sector_correlation(stock, sector, period=3).to_pandas()
  expected = stock.rolling(window=3).corr(sector).rename("correlation")

  pd.testing.assert_series_equal(result, expected)


def test_sector_correlation_poor_alignment():
  """Test sector_correlation returns default when data alignment is poor."""
  # Stock data at one set of times
  stock_dates = pd.date_range("2024-01-01", periods=10, freq="1h")
  stock = pd.Series([100.0 + i for i in range(10)], index=stock_dates)

  # Sector data at completely different times (no overlap)
  sector_dates = pd.date_range("2024-06-01", periods=10, freq="1h")
  sector = pd.Series([1000.0 + i for i in range(10)], index=sector_dates)

  result = sector_correlation(stock, sector, period=3)

  # Should return NaNs due to poor alignment
  assert pd.isna(result.value).all()
