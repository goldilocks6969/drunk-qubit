"""
classical_walk.py — The Classical Drunk
========================================
This module simulates the "classical random walk" — the foundation of stock
price models since the 1950s.

KEY CONCEPTS FOR BEGINNERS:
---------------------------
Random Walk: Imagine flipping a coin each second. Heads = step right, tails =
step left. After many steps, you haven't gone far because steps cancel out.
Your distance from start grows as sqrt(t) — the SQUARE ROOT of time.

Hurst Exponent (H): A single number between 0 and 1 that measures how
"trendy" a time series is:
  - H = 0.5 → Pure random walk (coin flips, no memory)
  - H > 0.5 → Trending / momentum (the "quantum-like" stocks we want!)
  - H < 0.5 → Mean-reverting (price bounces back to average)

Think of H as a "trendiness score." This whole project is about finding
stocks with high H and betting on them.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
import yfinance as yf
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Random Walk Simulator
# ---------------------------------------------------------------------------

def simulate_classical_walk(n_steps: int = 1000, n_walkers: int = 500, seed: int = 42) -> np.ndarray:
    """
    Simulate many classical random walkers.

    Think of 500 drunk people all starting at position 0 on a number line.
    Each one flips a coin every second: heads → step right (+1), tails → step left (-1).

    Parameters
    ----------
    n_steps : int
        How many coin flips (time steps) each walker takes.
    n_walkers : int
        How many independent walkers to simulate (for statistics).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    positions : np.ndarray, shape (n_walkers, n_steps + 1)
        Position of each walker at each time step. Row = walker, Column = time.
    """
    rng = np.random.default_rng(seed)

    # Each step is +1 or -1 with equal probability (fair coin flip)
    steps = rng.choice([-1, 1], size=(n_walkers, n_steps))

    # Position = cumulative sum of steps (where you end up after all flips so far)
    # We prepend a column of zeros (everyone starts at position 0)
    positions = np.zeros((n_walkers, n_steps + 1))
    positions[:, 1:] = np.cumsum(steps, axis=1)

    return positions


# ---------------------------------------------------------------------------
# 2. Verify sqrt(t) Spreading
# ---------------------------------------------------------------------------

def compute_spreading(positions: np.ndarray) -> dict:
    """
    Measure how fast the walkers spread out over time.

    "Spreading" = the standard deviation of all walkers' positions at each
    time step. For a classical random walk, this should grow as sqrt(t).

    We verify this by fitting a line on a LOG-LOG plot:
      - If log(spread) vs log(t) has slope ≈ 0.5 → spread ~ sqrt(t) ✓
      - If slope ≈ 1.0 → spread ~ t (that would be quantum-like!)

    Returns
    -------
    dict with:
        'times': array of time steps
        'spread': standard deviation at each step
        'slope': the fitted slope on the log-log plot (should be ~0.5)
    """
    n_steps = positions.shape[1] - 1
    times = np.arange(1, n_steps + 1)

    # Standard deviation across all walkers at each time step
    spread = np.std(positions[:, 1:], axis=0)

    # Fit a line on log-log scale: log(spread) = slope * log(t) + intercept
    # slope ≈ 0.5 means spread grows as t^0.5 = sqrt(t)
    log_t = np.log(times)
    log_spread = np.log(spread)
    slope, intercept = np.polyfit(log_t, log_spread, 1)

    return {
        'times': times,
        'spread': spread,
        'slope': slope,
        'intercept': intercept
    }


# ---------------------------------------------------------------------------
# 3. Hurst Exponent Calculator (R/S Method)
# ---------------------------------------------------------------------------

def hurst_exponent(series: np.ndarray, min_window: int = 20, max_window: int = None) -> float:
    """
    Calculate the Hurst exponent using the Rescaled Range (R/S) method.

    HOW IT WORKS (beginner version):
    1. Chop the time series into windows of different sizes
    2. For each window size, compute: Range / Standard Deviation
    3. Plot log(R/S) vs log(window size)
    4. The slope of that line = Hurst exponent

    WHY IT MATTERS:
    - H ≈ 0.5 → random walk, no useful signal
    - H > 0.5 → the series trends (momentum), we want to BUY these stocks
    - H < 0.5 → the series mean-reverts

    Parameters
    ----------
    series : np.ndarray
        A 1D time series (e.g., daily stock returns).
    min_window : int
        Smallest window size to test.
    max_window : int
        Largest window size (defaults to len(series) // 2).

    Returns
    -------
    float
        The Hurst exponent (0 to 1).
    """
    series = np.asarray(series, dtype=float)
    n = len(series)

    if max_window is None:
        max_window = n // 2

    # We'll test many different window sizes
    window_sizes = []
    rs_values = []

    for w in range(min_window, max_window + 1):
        # How many non-overlapping windows of size w fit in the series?
        n_windows = n // w
        if n_windows < 1:
            continue

        rs_list = []
        for i in range(n_windows):
            # Extract one window
            window = series[i * w : (i + 1) * w]

            # Mean-center it (subtract the average)
            mean_val = np.mean(window)
            centered = window - mean_val

            # Cumulative deviation from mean
            cumdev = np.cumsum(centered)

            # R = Range of cumulative deviation
            R = np.max(cumdev) - np.min(cumdev)

            # S = Standard deviation of original window
            S = np.std(window, ddof=0)

            if S > 0:
                rs_list.append(R / S)

        if len(rs_list) > 0:
            window_sizes.append(w)
            rs_values.append(np.mean(rs_list))

    # Fit line on log-log scale → slope = Hurst exponent
    log_sizes = np.log(window_sizes)
    log_rs = np.log(rs_values)
    slope, _ = np.polyfit(log_sizes, log_rs, 1)

    return slope


# ---------------------------------------------------------------------------
# 4. Plotting
# ---------------------------------------------------------------------------

def plot_classical_spread(positions: np.ndarray, spread_data: dict, save_path: str = "outputs/classical_spread.png"):
    """
    Create a 2-panel chart:
    Left: Spaghetti plot of random walks (shows the "drunk" paths)
    Right: Log-log spread plot (verifies sqrt(t) growth)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("The Classical Drunk — Random Walk Simulation", fontsize=14, fontweight='bold')

    # Left panel: show 50 random walker paths
    n_show = min(50, positions.shape[0])
    times_full = np.arange(positions.shape[1])
    for i in range(n_show):
        ax1.plot(times_full, positions[i], alpha=0.15, linewidth=0.5, color='steelblue')

    # Overlay the mean and ±1 std envelope
    mean_pos = np.mean(positions, axis=0)
    std_pos = np.std(positions, axis=0)
    ax1.plot(times_full, mean_pos, color='navy', linewidth=2, label='Mean position')
    ax1.fill_between(times_full, mean_pos - std_pos, mean_pos + std_pos,
                     alpha=0.2, color='navy', label='±1 std dev')
    ax1.set_xlabel("Time steps")
    ax1.set_ylabel("Position")
    ax1.set_title("500 Random Walkers")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Right panel: log-log spread plot
    t = spread_data['times']
    spread = spread_data['spread']
    slope = spread_data['slope']

    ax2.loglog(t, spread, 'o', markersize=2, alpha=0.5, color='steelblue', label='Measured spread')

    # Overlay the fitted line
    fit_line = np.exp(spread_data['intercept']) * t ** slope
    ax2.loglog(t, fit_line, '--', color='red', linewidth=2,
               label=f'Fit: slope = {slope:.3f} (theory = 0.500)')

    # Also show the theoretical sqrt(t) line for reference
    theoretical = np.exp(spread_data['intercept']) * t ** 0.5
    ax2.loglog(t, theoretical, ':', color='gray', linewidth=1.5, label='Theoretical √t')

    ax2.set_xlabel("Time steps (log scale)")
    ax2.set_ylabel("Spread / Std Dev (log scale)")
    ax2.set_title("Spreading Rate — Log-Log Plot")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Chart saved → {save_path}")


# ---------------------------------------------------------------------------
# 5. Real Stock Data — SPY Hurst Exponent
# ---------------------------------------------------------------------------

def generate_synthetic_stock(ticker: str = "SPY", n_days: int = 1260, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic stock data for testing when yfinance is unavailable.

    Uses a Geometric Brownian Motion (GBM) model — the standard model for
    stock prices. Adds slight momentum (autocorrelation) to make it interesting.

    BEGINNER NOTE:
    - GBM assumes prices follow: dS/S = μ*dt + σ*dW
      where μ = average daily return, σ = daily volatility, dW = random noise
    - 1260 trading days ≈ 5 years (252 trading days per year)
    """
    rng = np.random.default_rng(seed)

    # Realistic parameters for SPY
    annual_return = 0.10   # ~10% per year
    annual_vol = 0.18      # ~18% annual volatility
    daily_return = annual_return / 252
    daily_vol = annual_vol / np.sqrt(252)

    # Generate returns with slight autocorrelation (momentum)
    noise = rng.normal(0, daily_vol, n_days)
    log_returns = np.zeros(n_days)
    log_returns[0] = daily_return + noise[0]
    for i in range(1, n_days):
        # 5% autocorrelation — slight momentum, makes H slightly > 0.5
        log_returns[i] = daily_return + 0.05 * log_returns[i-1] + noise[i]

    # Build price series
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days + 1)
    prices = 100 * np.exp(np.concatenate([[0], np.cumsum(log_returns)]))

    df = pd.DataFrame({
        'Close': prices,
        'log_return': np.concatenate([[np.nan], log_returns])
    }, index=dates)
    df = df.dropna()

    print(f"  ✓ Generated {len(df)} synthetic trading days for {ticker}")
    return df


def fetch_stock_data(ticker: str = "SPY", period: str = "5y") -> pd.DataFrame:
    """
    Download historical stock data using yfinance (with synthetic fallback).

    BEGINNER NOTE:
    - SPY = the S&P 500 ETF, tracks the 500 biggest US companies
    - "period='5y'" means 5 years of daily prices
    - We compute "log returns" — the % change each day, on a log scale.
      Log returns are preferred in finance because they're additive
      (you can sum them across days) and roughly normally distributed.
    """
    print(f"  Downloading {ticker} data ({period})...")
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        if len(df) < 10:
            raise ValueError("Insufficient data returned")

        # Log returns = ln(price_today / price_yesterday)
        df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
        df = df.dropna()
        print(f"  ✓ Got {len(df)} trading days for {ticker}")
        return df

    except Exception as e:
        print(f"  ⚠ yfinance failed ({e}), using synthetic data...")
        # Use different seeds per ticker so each synthetic stock is unique
        seed = sum(ord(c) for c in ticker)
        return generate_synthetic_stock(ticker, seed=seed)


# ---------------------------------------------------------------------------
# MAIN — Run everything
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("THE CLASSICAL DRUNK — Random Walk Baseline")
    print("=" * 60)

    # --- Step 1: Simulate random walks ---
    print("\n[1/3] Simulating 500 classical random walkers (1000 steps each)...")
    positions = simulate_classical_walk(n_steps=1000, n_walkers=500)
    spread_data = compute_spreading(positions)

    print(f"  Spreading slope (log-log): {spread_data['slope']:.4f}")
    print(f"  Expected for random walk:  0.5000")
    print(f"  → {'✓ Confirmed sqrt(t) spreading!' if abs(spread_data['slope'] - 0.5) < 0.05 else '⚠ Unexpected slope'}")

    # --- Step 2: Plot it ---
    print("\n[2/3] Generating classical spread chart...")
    plot_classical_spread(positions, spread_data)

    # --- Step 3: Real stock data ---
    print("\n[3/3] Computing Hurst exponent on real SPY data...")
    spy_data = fetch_stock_data("SPY", period="5y")

    # Compute Hurst on the cumulative log returns (price path)
    log_returns = spy_data['log_return'].values
    H = hurst_exponent(log_returns)

    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  SPY Hurst Exponent: {H:.4f}      │")
    print(f"  │                                 │")
    if H > 0.55:
        print(f"  │  → Trending! (quantum-like)     │")
    elif H < 0.45:
        print(f"  │  → Mean-reverting               │")
    else:
        print(f"  │  → Near random walk             │")
    print(f"  └─────────────────────────────────┘")

    print("\n✓ Chunk 1 complete! Check outputs/classical_spread.png")
