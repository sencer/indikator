"""Tests for Opening Range Breakout."""

import pandas as pd
import pytest

from indikator.opening_range import opening_range


def test_opening_range_basic():
  """Test basic Opening Range calculation."""
  # 1 hour data, minute intervals.
  # First 30 mins: High=105, Low=95.
  # Rest of day: High=110, Low=90.

  dates = pd.date_range("2024-01-01 09:30", "2024-01-01 16:00", freq="1min")
  n = len(dates)

  high = pd.Series([100.0] * n, index=dates)
  low = pd.Series([100.0] * n, index=dates)
  close = pd.Series([100.0] * n, index=dates)

  # Set OR (09:30 - 10:00)
  # 30 mins = 30 bars (inclusive of 09:30? usually 09:30 to 10:00)
  # Let's say bar 0 to 29.

  high.iloc[5] = 105.0  # High in OR
  low.iloc[10] = 95.0  # Low in OR

  # Set Breakout later
  close.iloc[40] = 106.0  # Breakout Up

  result = opening_range(high, low, close, period_minutes=30)
  assert hasattr(result, "to_pandas")
  df = result.to_pandas()

  assert "or_high" in df.columns
  assert "or_low" in df.columns
  assert "or_breakout" in df.columns

  # OR High should be 105 for the day (after it is established)
  # Note: logic might establish it progressively or at end of OR.
  # Usually standard OR indicators backfill or forward fill from end of OR.
  # My implementation likely computes it.

  # Check at end of day
  assert df["or_high"].iloc[-1] == 105.0
  assert df["or_low"].iloc[-1] == 95.0

  assert df["or_breakout"].iloc[40] == 1


def test_opening_range_infers_each_day_start():
  """Opening range should infer each day's first available timestamp."""
  day1 = pd.date_range("2024-01-01 10:00", periods=4, freq="10min")
  day2 = pd.date_range("2024-01-02 11:00", periods=4, freq="10min")
  dates = day1.append(day2)

  high = pd.Series([10.0, 15.0, 12.0, 11.0, 20.0, 18.0, 22.0, 21.0], index=dates)
  low = pd.Series([8.0, 9.0, 7.0, 8.0, 17.0, 16.0, 15.0, 19.0], index=dates)
  close = pd.Series([9.0, 10.0, 13.0, 16.0, 18.0, 17.0, 23.0, 20.0], index=dates)

  result = opening_range(high, low, close, period_minutes=20).to_pandas()

  # Causal during the opening range: bar 0 only sees bar 0; bar 1 sees bars 0..1.
  assert result["or_high"].iloc[0] == 10.0
  assert result["or_low"].iloc[0] == 8.0
  assert result["or_high"].iloc[1] == 15.0
  assert result["or_low"].iloc[1] == 8.0
  assert result["or_high"].iloc[2] == 15.0
  assert result["or_high"].iloc[-1] == 20.0
  assert result["or_low"].iloc[-1] == 16.0


def test_opening_range_rejects_misaligned_indexes():
  """Mismatched input indexes should fail before positional calculation."""
  dates = pd.date_range("2024-01-01 09:30", periods=5, freq="1min")
  high = pd.Series([10.0] * 5, index=dates)
  low = pd.Series([9.0] * 5, index=dates.shift(1, freq="1min"))
  close = pd.Series([9.5] * 5, index=dates)

  with pytest.raises(ValueError, match="same index"):
    opening_range(high, low, close)
