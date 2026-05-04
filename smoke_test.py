"""
Smoke test: runs uncertainty_pipeline on synthetic 1m bars.

Use this when the real Binance API is unreachable (firewalled sandbox,
offline laptop, etc.). It generates a realistic-ish 1m series with
two-regime volatility switching so the HMM has structure to find,
then drives the same build_windows / HMM / XGBoost path as the
production script.

Usage:
  python smoke_test.py [--days 60] [--seed 0]
"""
import argparse

import numpy as np
import pandas as pd

from uncertainty_pipeline import build_windows, FEATURES, run as _run_real
import uncertainty_pipeline as up


def synth_klines(days: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = days * 24 * 60
    # Two-regime volatility (per-minute log-return sigma)
    sig_lo, sig_hi = 4e-4, 1.6e-3
    # Persistent regime via Markov chain
    p_stay = 0.995
    regime = np.zeros(n, dtype=int)
    for i in range(1, n):
        flip = rng.random() > p_stay
        regime[i] = 1 - regime[i - 1] if flip else regime[i - 1]
    sigma = np.where(regime == 1, sig_hi, sig_lo)
    rets = rng.normal(0.0, sigma)
    # Mild mean reversion to keep prices bounded
    rets -= 0.02 * np.r_[0.0, rets[:-1]]

    price = 60000.0 * np.exp(np.cumsum(rets))
    opens = np.r_[60000.0, price[:-1]]
    closes = price
    # Intra-minute high/low: open/close extremes plus a half-bar wiggle
    wiggle = np.abs(rng.normal(0.0, sigma * 0.6)) * opens
    highs = np.maximum(opens, closes) + wiggle
    lows = np.minimum(opens, closes) - wiggle
    vol_base = 5.0 + 50.0 * (regime == 1)
    volume = rng.gamma(2.0, vol_base)
    trades = rng.poisson(80 + 400 * (regime == 1)).astype(int)

    start = pd.Timestamp("2025-01-01", tz="UTC")
    open_time = start + pd.to_timedelta(np.arange(n), unit="m")
    return pd.DataFrame({
        "open_time": open_time,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volume,
        "trades": trades,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"[smoke] generating {args.days} days of synthetic 1m bars (seed={args.seed})")
    df = synth_klines(args.days, args.seed)

    # Monkey-patch the fetcher so run() uses our synthetic data
    up.fetch_klines = lambda symbol, days: df
    up.run("SYNTH", args.days)


if __name__ == "__main__":
    main()
