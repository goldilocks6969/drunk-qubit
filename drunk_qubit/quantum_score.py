"""
quantum_score.py — Quantum Scoring System
===========================================
This module takes the quantum walk insight and applies it to real stocks.

THE BIG IDEA:
We measure how "quantum-like" each stock's price path is. Stocks that trend
(high Hurst exponent, positive autocorrelation) behave more like a quantum
walker — spreading faster than random. We bet on those stocks.

KEY CONCEPTS FOR BEGINNERS:
---------------------------
Rolling Window: Instead of computing one number for all 5 years, we compute
it on the last 60 days, then slide forward one day. This captures HOW the
stock's behavior changes over time.

Autocorrelation: "Does today's return predict tomorrow's?"
  - Positive = momentum (up days followed by more up days)
  - Zero = random (no predictability)
  - Negative = mean reversion (up days followed by down days)

Composite Score: We blend multiple signals:
  quantum_score = 0.6 × normalized_hurst + 0.4 × normalized_autocorrelation
The weights are chosen to emphasize Hurst (the stronger signal) while
still using autocorrelation as confirmation.

Cross-Sectional Ranking: Instead of using raw scores, we RANK stocks
relative to each other. The top 20% by score → buy signal.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# 1. Rolling Hurst Exponent
# ---------------------------------------------------------------------------

def hurst_exponent(series: np.ndarray, min_window: int = 10, max_window: int = None) -> float:
    """
    Compute the Hurst exponent using the Rescaled Range (R/S) method.
    Same algorithm as classical_walk.py, but optimized for speed.

    REMINDER:
    H ≈ 0.5 → random walk (boring)
    H > 0.5 → trending (quantum-like, we want these!)
    H < 0.5 → mean-reverting
    """
    series = np.asarray(series, dtype=float)
    n = len(series)

    if max_window is None:
        max_window = min(n // 2, n - 1)

    if max_window <= min_window:
        return 0.5  # Default to random walk if series too short

    log_sizes = []
    log_rs = []

    for w in range(min_window, max_window + 1):
        n_windows = n // w
        if n_windows < 1:
            continue

        rs_list = []
        for i in range(n_windows):
            window = series[i * w : (i + 1) * w]
            mean_val = np.mean(window)
            centered = window - mean_val
            cumdev = np.cumsum(centered)
            R = np.max(cumdev) - np.min(cumdev)
            S = np.std(window, ddof=0)
            if S > 1e-10:
                rs_list.append(R / S)

        if len(rs_list) > 0:
            log_sizes.append(np.log(w))
            log_rs.append(np.log(np.mean(rs_list)))

    if len(log_sizes) < 2:
        return 0.5

    slope, _ = np.polyfit(log_sizes, log_rs, 1)
    return np.clip(slope, 0.0, 1.0)  # Clamp to valid range


def rolling_hurst(returns: pd.Series, window: int = 60) -> pd.Series:
    """
    Compute Hurst exponent on a rolling window.

    BEGINNER NOTE:
    We slide a 60-day window across the return series, computing H each day.
    This tells us: "Is this stock trending RIGHT NOW?"

    A stock might be random for months, then suddenly start trending.
    The rolling Hurst captures that regime change.

    Parameters
    ----------
    returns : pd.Series
        Daily log returns.
    window : int
        Rolling window size in trading days. 60 ≈ 3 months.

    Returns
    -------
    pd.Series
        Hurst exponent at each date (NaN for first `window` days).
    """
    result = pd.Series(index=returns.index, dtype=float)

    values = returns.values
    for i in range(window, len(values)):
        chunk = values[i - window:i]
        if np.std(chunk) < 1e-10:
            result.iloc[i] = 0.5
        else:
            result.iloc[i] = hurst_exponent(chunk)

    return result


# ---------------------------------------------------------------------------
# 2. Rolling Autocorrelation
# ---------------------------------------------------------------------------

def rolling_autocorrelation(returns: pd.Series, window: int = 60, lag: int = 1) -> pd.Series:
    """
    Compute rolling autocorrelation at a given lag.

    BEGINNER NOTE:
    Autocorrelation at lag 1 answers: "If the stock went up today,
    is it more likely to go up tomorrow?"

    - autocorr > 0 → momentum (trends continue)
    - autocorr ≈ 0 → random (no memory)
    - autocorr < 0 → mean reversion (trends reverse)

    We use lag=1 (one day) because that's the most actionable signal.
    """
    result = returns.rolling(window).apply(
        lambda x: pd.Series(x).autocorr(lag=lag) if len(x) >= window else np.nan,
        raw=False
    )
    return result


# ---------------------------------------------------------------------------
# 3. Composite Quantum Score
# ---------------------------------------------------------------------------

def quantum_score(returns: pd.Series, window: int = 60) -> pd.Series:
    """
    Compute the composite "quantum score" for a single stock.

    FORMULA:
    quantum_score = 0.6 × norm(hurst) + 0.4 × norm(autocorrelation)

    WHERE:
    - norm(x) = (x - mean) / std, computed cross-sectionally later
    - 0.6/0.4 weights: Hurst gets more weight because it captures the
      fundamental spreading rate; autocorrelation is confirmation.

    BEGINNER NOTE:
    This is NOT a true quantum computation — it's a classical statistic
    INSPIRED by quantum walk theory. The insight is that quantum walks
    spread faster because of interference (H > 0.5), and we use that
    same measurement to find stocks that trend.
    """
    h = rolling_hurst(returns, window=window)
    ac = rolling_autocorrelation(returns, window=window, lag=1)

    # Fill NaN autocorrelations with 0 (neutral)
    ac = ac.fillna(0)

    # Normalize each component to 0-1 range within this stock's history
    def safe_normalize(s):
        s_min, s_max = s.min(), s.max()
        if s_max - s_min < 1e-10:
            return pd.Series(0.5, index=s.index)
        return (s - s_min) / (s_max - s_min)

    h_norm = safe_normalize(h)
    ac_norm = safe_normalize(ac)

    # Weighted composite
    score = 0.6 * h_norm + 0.4 * ac_norm

    return score


# ---------------------------------------------------------------------------
# 4. Score Multiple Stocks (Cross-Sectional)
# ---------------------------------------------------------------------------

def score_universe(price_data: dict, window: int = 60) -> pd.DataFrame:
    """
    Score all stocks in a universe and rank them.

    BEGINNER NOTE:
    "Universe" = the set of stocks we're considering.
    "Cross-sectional" = comparing stocks to each other at each point in time.

    The process:
    1. Compute quantum_score for each stock independently
    2. At each date, rank all stocks by their score
    3. Top 20% → signal = 1 (buy), rest → signal = 0 (don't buy)

    Parameters
    ----------
    price_data : dict
        {ticker: pd.DataFrame with 'log_return' column}
    window : int
        Rolling window for Hurst and autocorrelation.

    Returns
    -------
    pd.DataFrame
        Columns = tickers, values = quantum_score at each date.
    """
    scores = {}

    for ticker, df in price_data.items():
        if 'log_return' not in df.columns:
            continue
        returns = df['log_return'].dropna()
        if len(returns) < window + 20:
            continue
        scores[ticker] = quantum_score(returns, window=window)

    score_df = pd.DataFrame(scores)

    # Drop rows where all scores are NaN (startup period)
    score_df = score_df.dropna(how='all')

    return score_df


def generate_signals(score_df: pd.DataFrame, top_pct: float = 0.20) -> pd.DataFrame:
    """
    Convert scores to buy/don't-buy signals.

    BEGINNER NOTE:
    "Go long the top 20%" means:
    - At each date, rank all stocks by quantum_score
    - Buy the top 20% (highest scores = most "quantum-like" = strongest trend)
    - Don't buy the rest
    - Rebalance daily (in practice you'd do this less often)

    Parameters
    ----------
    score_df : pd.DataFrame
        Quantum scores for each stock (from score_universe).
    top_pct : float
        What fraction of stocks to buy (0.20 = top 20%).

    Returns
    -------
    pd.DataFrame
        Same shape as score_df, but values are 0 (don't buy) or 1 (buy).
    """
    signals = pd.DataFrame(0, index=score_df.index, columns=score_df.columns)

    for date in score_df.index:
        row = score_df.loc[date].dropna()
        if len(row) < 3:
            continue

        # Rank stocks: highest score = rank 1
        n_select = max(1, int(len(row) * top_pct))
        top_tickers = row.nlargest(n_select).index
        signals.loc[date, top_tickers] = 1

    return signals


# ---------------------------------------------------------------------------
# MAIN — Demo on synthetic data
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from drunk_qubit.classical_walk import fetch_stock_data

    print("=" * 60)
    print("QUANTUM SCORE — Stock Ranking System")
    print("=" * 60)

    # Download/generate data for a few tickers
    tickers = ["SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
               "META", "TSLA", "JPM", "V"]

    print(f"\n[1/3] Fetching data for {len(tickers)} tickers...")
    price_data = {}
    for t in tickers:
        price_data[t] = fetch_stock_data(t, period="5y")

    print(f"\n[2/3] Computing quantum scores...")
    score_df = score_universe(price_data, window=60)
    print(f"  Score matrix shape: {score_df.shape}")
    print(f"  Date range: {score_df.index[0]} to {score_df.index[-1]}")

    # Show latest scores
    latest = score_df.iloc[-1].sort_values(ascending=False)
    print(f"\n  Latest quantum scores (ranked):")
    print(f"  {'Ticker':<8} {'Score':>8}")
    print(f"  {'─'*8} {'─'*8}")
    for ticker, score in latest.items():
        indicator = " ← BUY" if score >= latest.quantile(0.80) else ""
        print(f"  {ticker:<8} {score:>8.4f}{indicator}")

    print(f"\n[3/3] Generating signals...")
    signals = generate_signals(score_df, top_pct=0.20)
    n_buys = signals.sum(axis=1).mean()
    print(f"  Average stocks held per day: {n_buys:.1f}")

    print("\n✓ Chunk 3 complete! Quantum scoring system is ready.")
