# Indikator

![CI](https://github.com/sencer/indikator/actions/workflows/ci.yml/badge.svg)
[![PyPI](https://img.shields.io/pypi/v/indikator)](https://pypi.org/project/indikator/)
[![Python](https://img.shields.io/pypi/pyversions/indikator)](https://pypi.org/project/indikator/)
[![License](https://img.shields.io/github/license/sencer/indikator)](https://github.com/sencer/indikator/blob/master/LICENSE)

**High-Performance Technical Indicators for Python**

`indikator` is a powerful, type-safe Python library for financial market analysis. It provides an extensive suite of technical indicators optimized with **Numba** for high performance, validated with **datawarden**, and configurable via **nonfig**.

## Key Features

*   🚀 **High Performance**: Critical calculations are JIT-compiled using `Numba` for near-C speeds, often outperforming TA-Lib in Python environments.
*   🛡️ **Type-Safe & Validated**: Built with strict type checking (`basedpyright`) and runtime data validation using `datawarden`.
*   ⚙️ **Configurable**: Flexible parameter management using `nonfig`'s hierarchical configuration system.
*   🐼 **Pandas Integration**: Seamlessly works with pandas DataFrames and Series. Result dataclasses can be converted to pandas objects with `.to_pandas()` (while candlestick, math-transform, `mavp`, and `minmax` helpers return `pd.Series` directly).
*   📦 **Modern Stack**: Managed with `uv`, linted with `ruff`, and tested with `pytest`.

## Installation

Install using `pip` or `uv`:

```bash
pip install indikator
# or
uv add indikator
```

## Usage

### Basic Usage

Indicators can be used directly as functions. They validate input data automatically.

```python
import pandas as pd
from indikator import rsi, sma

# Load your price data
prices = pd.Series([100, 102, 101, 103, 105, 104, 106], name="close")

# Calculate RSI (returns IndicatorResult)
result = rsi(prices, window=14)

# Convert to pandas Series
rsi_series = result.to_pandas()
print(rsi_series.head())
```

### Multi-Input Indicators

Indicators like ATR or VWAP take multiple Series or a DataFrame.

```python
from indikator import atr, vwap

# ATR takes separate high, low, close Series
result = atr(df['high'], df['low'], df['close'], period=14)
atr_series = result.to_pandas()

# VWAP takes high, low, close, and volume
vwap_result = vwap(df['high'], df['low'], df['close'], df['volume'])
vwap_series = vwap_result.to_pandas()
```

### Configuration (Factory Pattern)

You can create reusable configurations using `.Config().make()`. This is useful for building trading systems with fixed parameters.

```python
# Create a specialized ATR calculator
fast_atr = atr.Config(period=5).make()

# Apply it to multiple datasets
result1 = fast_atr(high1, low1, close1).to_pandas()
result2 = fast_atr(high2, low2, close2).to_pandas()
```

### Suggested Search Spaces

Core indicator parameters expose non-enforced search hints through `nonfig`.
These hints are useful for optimizers without making runtime validation
unnecessarily restrictive.

```python
from nonfig import default_search_space, flatten_config
from indikator import bollinger_bands, macd, rsi

configs = {
    "momentum": rsi.Config(window=14),
    "trend": macd.Config(fast_period=12, slow_period=26),
    "volatility": bollinger_bands.Config(window=20, num_std=2.0),
}

rsi_space = default_search_space(rsi.Config)
assert rsi_space["window"].default == 14

flat = flatten_config(configs)
assert flat["volatility__num_std"] == 2.0
```

### Validation

`indikator` ensures your data is correct before calculation. It checks for finite values, non-empty data, and required columns.

```python
import numpy as np

# This will raise a ValidationError because of the infinity value
invalid_prices = pd.Series([100, np.inf, 102])
try:
    rsi(invalid_prices)
except ValueError as e:
    print(f"Validation Error: {e}")
```

## Performance Modes

The default API is designed for correctness and Pandas ergonomics: inputs are
validated, outputs are lightweight result objects, and callers can convert to
Series/DataFrames with `.to_pandas()`. For production pipelines that already
validate data upstream, the wrapper work can be made optional.

### Trusted Pandas Pipelines

Use `datawarden.config.Overrides(skip_validation=True)` when data has already
been checked once at the boundary of your system. This keeps the normal
result-object API but skips per-call validation.

```python
from datawarden import config
from indikator import rsi, vwap

with config.Overrides(skip_validation=True):
    rsi_result = rsi(close, window=14)
    vwap_result = vwap(high, low, close, volume)
```

This is usually the right choice when you still want Pandas indexes and named
results, but you are calculating many indicators over clean data.

### Raw NumPy Hot Paths

For inner loops, batch research jobs, and services where you already hold
`float64` NumPy arrays, use the raw functions. They skip validation, Pandas
index handling, and result wrapping, and return NumPy arrays directly.

```python
import numpy as np
from indikator import rvol_raw, vwap_raw, zscore_raw

close_arr = close.to_numpy(dtype=np.float64, copy=False)
volume_arr = volume.to_numpy(dtype=np.float64, copy=False)

z = zscore_raw(close_arr, period=20)
rv = rvol_raw(volume_arr, window=14)

# VWAP raw expects session start indices. This example resets every 390 bars.
reset_indices = np.arange(0, len(close_arr), 390, dtype=np.int64)
vw = vwap_raw(high_arr, low_arr, close_arr, volume_arr, reset_indices)
```

Raw functions assume valid, aligned, correctly typed arrays. They are not a
drop-in replacement for the public API at data-ingestion boundaries.

### Machine Tuning

Many rolling kernels use Numba parallel loops. More threads are not always
faster: these workloads are often memory-bandwidth-bound, and thread launch
overhead can dominate on smaller arrays.

Practical starting points:

| Machine / workload | Suggested starting point |
|--------------------|--------------------------|
| Laptop or small VM | benchmark `NUMBA_NUM_THREADS=1` and `2`; `2` is often best |
| 4-8 core desktop | benchmark `2`, `4`, and the default |
| Large server | benchmark representative batch sizes before raising threads broadly |
| Small arrays (<100k rows) | prefer the default API or raw serial-friendly kernels; parallel overhead can dominate |
| Large batches (1M+ rows) | raw functions plus measured thread settings usually give the best throughput |

Set thread count before importing/running Numba kernels:

```bash
NUMBA_NUM_THREADS=2 python your_job.py
```

or in Python before hot work starts:

```python
from numba import set_num_threads

set_num_threads(2)
```

Always profile on the target machine with representative data. The best setting
depends on CPU topology, memory bandwidth, array size, and whether other work is
running in the same process.

## Available Indicators

`indikator` includes a comprehensive set of indicators, including most TA-Lib equivalents and modern intraday indicators.

| Category | Indicators |
|----------|------------|
| **Overlap Studies** | `sma`, `ema`, `wma`, `dema`, `tema`, `trima`, `kama`, `mama`, `t3`, `bollinger_bands`, `sar`, `midpoint`, `midprice` |
| **Momentum** | `rsi`, `stoch`, `macd`, `adx`, `cci`, `mfi`, `roc`, `willr`, `cmo`, `mom`, `ppo`, `ultosc` |
| **Volatility** | `atr`, `natr`, `trange`, `stddev`, `var`, `zscore` |
| **Volume** | `ad`, `adosc`, `obv`, `vwap`, `churn_factor`, `rvol` |
| **Intraday** | `atr_intraday`, `zscore_intraday`, `rvol_intraday`, `opening_range`, `pivots`, `vwap_anchored` |
| **Price Transform** | `avgprice`, `medprice`, `typprice`, `wclprice` |
| **Cycle/Math** | `ht_dcperiod`, `ht_dcphase`, `ht_phasor`, `ht_sine`, `ht_trendline`, `ht_trendmode`, `sin`, `cos`, `tan`, `sqrt`, `exp`, `log10` |
| **Pattern Recognition** | Over 60 candlestick patterns (`cdl_hammer`, `cdl_engulfing`, `cdl_doji`, etc.) |

*Check the documentation for the full list of over 150 functions.*

## License

MIT License. See `LICENSE` for details.
