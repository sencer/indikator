# Indikator Benchmarks

Robust benchmark suite for measuring Indikator indicator throughput and, when
available, comparing it with TA-Lib.

## Quick Start

```bash
# Run the full benchmark table
uv run python benchmarks/run_final_benchmarks.py

# Run selected indicators only
uv run python benchmarks/run_final_benchmarks.py --indicators rvol z-score sma
```

The runner uses interleaved, randomized rounds and reports P25 timings in
milliseconds. When TA-Lib is installed, the table also prints
`Indikator time / TA-Lib time`, where values below `1.00x` mean Indikator was
faster for that case. When TA-Lib is not installed, the same script still runs
Indikator-only timings and prints `-` for the ratio.

## Methodology

- Warmups are isolated from timing rounds.
- Indikator and TA-Lib calls are interleaved in randomized order to reduce cache
  and scheduler bias.
- Garbage collection is disabled only around the timed call.
- Data sizes are `10K`, `100K`, and `1M` rows by default.
- Larger sizes use fewer timing rounds to keep the full suite practical.

## Dependencies

The benchmark runner uses the project dependencies. TA-Lib is optional and is
only needed for comparison ratios.

```bash
uv pip install TA-Lib
```

## Examples

```bash
# Core rolling indicators
uv run python benchmarks/run_final_benchmarks.py --indicators sma rvol z-score

# Intraday indicators
uv run python benchmarks/run_final_benchmarks.py --indicators rvol_intra z-score_intra

# TA-Lib overlap/momentum comparisons
uv run python benchmarks/run_final_benchmarks.py --indicators ema rsi macd atr
```

## Interpreting Results

- Milliseconds are lower-is-better wall-clock timings for one indicator call.
- The ratio is only meaningful when TA-Lib is installed.
- Benchmark on the target machine with representative data before changing
  production thread settings.

For machine tuning, also compare a few `NUMBA_NUM_THREADS` values before the
first Numba kernel runs:

```bash
NUMBA_NUM_THREADS=1 uv run python benchmarks/run_final_benchmarks.py --indicators sma rvol
NUMBA_NUM_THREADS=2 uv run python benchmarks/run_final_benchmarks.py --indicators sma rvol
```
