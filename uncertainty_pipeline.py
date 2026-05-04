"""
Polymarket 5m crypto reversal-uncertainty pipeline.

Fetches BTCUSDT 1m klines from Binance, builds per-5m-window features
using only the first 4 minutes, fits both an HMM (unsupervised regime
detection) and an XGBoost classifier (supervised P(late reversal)),
and reports gating performance.

Usage:
  python uncertainty_pipeline.py --symbol BTCUSDT --days 60

Requirements:
  pip install pandas numpy requests scikit-learn xgboost hmmlearn
"""
import argparse
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from hmmlearn import hmm
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

BINANCE = "https://api.binance.com/api/v3/klines"


# -------------------------------------------------------------- data

def fetch_klines(symbol: str, days: int) -> pd.DataFrame:
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=days)
    start_ms, end_ms = int(start.timestamp() * 1000), int(end.timestamp() * 1000)
    rows, cur = [], start_ms
    while cur < end_ms:
        r = requests.get(
            BINANCE,
            params={"symbol": symbol, "interval": "1m",
                    "startTime": cur, "endTime": end_ms, "limit": 1000},
            timeout=10,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cur = batch[-1][6] + 1  # close_time + 1ms
        time.sleep(0.1)
    cols = ["open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"]
    df = pd.DataFrame(rows, columns=cols)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df["trades"] = df["trades"].astype(int)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df[["open_time", "open", "high", "low", "close", "volume", "trades"]]


# ---------------------------------------------------------- features

def build_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Group 1m bars into non-overlapping 5m windows. Features use only
    the first 4 bars (minutes 1-4); label uses minute 5 vs minute 1 open."""
    df = df.iloc[: (len(df) // 5) * 5].copy()
    df["wid"] = np.arange(len(df)) // 5
    g = df.groupby("wid")

    out = pd.DataFrame({
        "win_start": g["open_time"].first(),
        "win_open":  g["open"].first(),
        "win_close": g["close"].last(),
    })

    def feats(group):
        sub = group.iloc[:4]
        last = group.iloc[4]
        rets = np.log(sub["close"] / sub["open"]).values
        open0 = sub["open"].iloc[0]
        close3 = sub["close"].iloc[-1]
        high4, low4 = sub["high"].max(), sub["low"].min()
        sign4 = np.sign(close3 - open0)
        sign5 = np.sign(last["close"] - open0)
        return pd.Series({
            "ret_4m":          np.log(close3 / open0),
            "abs_ret_4m":      abs(np.log(close3 / open0)),
            "vol_4m":          np.std(rets),
            "range_pct":       (high4 - low4) / open0,
            "range_to_move":   (high4 - low4) / (abs(close3 - open0) + 1e-9),
            "n_sign_changes":  int(np.sum(np.diff(np.sign(rets)) != 0)),
            "vol_sum":         sub["volume"].sum(),
            "trades_sum":      sub["trades"].sum(),
            "open_crossings":  int(np.sum(np.diff(np.sign(sub["close"].values - open0)) != 0)),
            "late_reversal":   int(sign4 != 0 and sign5 != 0 and sign4 != sign5),
        })

    feat = g.apply(feats, include_groups=False)
    out = out.join(feat).sort_values("win_start").reset_index(drop=True)

    # Rolling context (uses past windows only -- no leak)
    out["vol_4m_roll12"]    = out["vol_4m"].rolling(12, min_periods=1).mean()
    out["vol_of_vol"]       = out["vol_4m"].rolling(12, min_periods=2).std().fillna(0)
    out["range_roll12"]     = out["range_pct"].rolling(12, min_periods=1).mean()
    out["crossings_roll12"] = out["open_crossings"].rolling(12, min_periods=1).mean()
    return out


FEATURES = [
    "abs_ret_4m", "vol_4m", "range_pct", "range_to_move",
    "n_sign_changes", "vol_sum", "trades_sum", "open_crossings",
    "vol_4m_roll12", "vol_of_vol", "range_roll12", "crossings_roll12",
]


# ------------------------------------------------------------ models

def run(symbol: str, days: int):
    print(f"Fetching {symbol} 1m klines for last {days} days...")
    raw = fetch_klines(symbol, days)
    print(f"  got {len(raw)} bars from {raw['open_time'].min()} to {raw['open_time'].max()}")

    print("Building 5m windows + features...")
    w = build_windows(raw)
    print(f"  {len(w)} windows; reversal base rate {w['late_reversal'].mean():.2%}")

    X = w[FEATURES].values
    y = w["late_reversal"].values

    cut = int(len(w) * 0.7)
    X_tr, X_te = X[:cut], X[cut:]
    y_tr, y_te = y[:cut], y[cut:]
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    # ---- HMM (unsupervised, 3 states) ----
    print("\n--- HMM (3 states) ---")
    hm = hmm.GaussianHMM(n_components=3, covariance_type="full",
                         n_iter=100, random_state=42).fit(X_tr_s)
    s_te = hm.predict(X_te_s)
    vol_idx = FEATURES.index("vol_4m")
    state_vol = [X_te[s_te == s, vol_idx].mean() if (s_te == s).any() else 0
                 for s in range(3)]
    order = np.argsort(state_vol)  # 0=calmest, 2=most volatile
    name_of = {order[0]: "calm", order[1]: "medium", order[2]: "stressed"}
    for s in order:
        m = s_te == s
        if m.any():
            print(f"  state={name_of[s]:8s} n={m.sum():5d}  rev_rate={y_te[m].mean():.2%}  "
                  f"mean_vol={X_te[m, vol_idx].mean():.5f}")

    # ---- XGBoost (supervised) ----
    print("\n--- XGBoost (predicts P(late_reversal)) ---")
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=42)
    clf.fit(X_tr_s, y_tr)
    p = clf.predict_proba(X_te_s)[:, 1]
    print(f"  AUC={roc_auc_score(y_te, p):.3f}  Brier={brier_score_loss(y_te, p):.4f}  "
          f"base={y_te.mean():.3f}")

    print("\n  P(rev) decile -> actual rate:")
    dec = pd.qcut(p, 10, labels=False, duplicates="drop")
    cal = (pd.DataFrame({"d": dec, "p": p, "y": y_te})
             .groupby("d").agg(p_pred=("p", "mean"),
                               actual=("y", "mean"),
                               n=("y", "size")).round(4))
    print(cal.to_string())

    print("\n  Feature importance:")
    imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    for k, v in imp.items():
        print(f"    {k:20s} {v:.3f}")

    print("\n--- Gate: trade only when P(reversal) < threshold ---")
    print(f"  {'thresh':>8s} {'coverage':>10s} {'rev_rate':>10s} {'lift':>8s}")
    base = y_te.mean()
    for t in [0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30]:
        m = p < t
        if m.sum() > 50:
            rate = y_te[m].mean()
            print(f"  P<{t:.3f} {m.mean():>9.1%} {rate:>9.2%} {(base-rate)/base:>7.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--days", type=int, default=60)
    a = ap.parse_args()
    run(a.symbol, a.days)
