"""
backtest.py — Portfolio Backtester
====================================
This module tests whether the quantum score signal actually makes money.

KEY CONCEPTS FOR BEGINNERS:
---------------------------
Backtesting: "Time travel" for trading strategies. We pretend it's 5 years
ago, apply our quantum score signals day by day, and see what happens. It's
the closest thing to a controlled experiment in finance.

IMPORTANT CAVEATS:
- Past performance ≠ future results (this is a prototype, not financial advice)
- We assume we can trade at the close price (slight optimism)
- We add 10 basis points (0.10%) per trade to account for costs
- We equal-weight all selected stocks (simple approach)

Transaction Costs: Every time you buy or sell a stock, you pay fees:
  - Brokerage commission
  - Bid-ask spread (you buy at the "ask" price and sell at the "bid")
  - Market impact (your trade moves the price slightly)
  We model all of this as a flat 10 bps (0.10%) per trade.

Sharpe Ratio: The most common measure of risk-adjusted return.
  Sharpe = (annualized return - risk-free rate) / annualized volatility
  - > 1.0 = very good
  - 0.5 - 1.0 = decent
  - < 0.5 = meh (might just be noise)

Max Drawdown: The worst peak-to-valley loss during the backtest.
  If your portfolio went from $120k to $85k, drawdown = -29.2%.
  Small drawdowns = smoother ride = easier to stick with the strategy.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from drunk_qubit.classical_walk import fetch_stock_data
from drunk_qubit.quantum_score import score_universe, generate_signals


# ---------------------------------------------------------------------------
# 1. Portfolio Backtester
# ---------------------------------------------------------------------------

def backtest_strategy(returns_df: pd.DataFrame, signals_df: pd.DataFrame,
                      transaction_cost_bps: float = 10.0) -> pd.DataFrame:
    """
    Backtest a long-only equal-weight strategy.

    HOW IT WORKS:
    1. Each day, look at the signal: which stocks are "BUY"?
    2. Equal-weight those stocks (if 3 stocks selected, put 1/3 in each)
    3. Your daily return = average of the selected stocks' returns
    4. Subtract transaction costs when the portfolio changes (turnover)

    BEGINNER NOTE:
    "Equal-weight" means we put the same dollar amount in each selected stock.
    If we pick AAPL, MSFT, NVDA → we put $33.33 in each for every $100.

    "Turnover" = how much of the portfolio changes each day.
    If yesterday we held {AAPL, MSFT} and today we hold {MSFT, NVDA},
    we sold AAPL and bought NVDA → turnover = 50% of portfolio.

    Parameters
    ----------
    returns_df : pd.DataFrame
        Daily log returns for each ticker.
    signals_df : pd.DataFrame
        Binary signals (1 = buy, 0 = don't buy).
    transaction_cost_bps : float
        Transaction cost in basis points (10 bps = 0.10%).

    Returns
    -------
    pd.DataFrame with columns:
        'strategy_return': daily strategy return (after costs)
        'strategy_cumulative': cumulative strategy return
        'benchmark_return': SPY daily return
        'benchmark_cumulative': cumulative SPY return
    """
    tc = transaction_cost_bps / 10_000  # Convert bps to decimal

    # Align dates
    common_dates = returns_df.index.intersection(signals_df.index)
    returns_df = returns_df.loc[common_dates]
    signals_df = signals_df.loc[common_dates]

    # Compute weights: equal-weight among selected stocks
    weights = signals_df.div(signals_df.sum(axis=1), axis=0).fillna(0)

    # Daily portfolio return (before costs)
    portfolio_returns = (weights * returns_df).sum(axis=1)

    # Compute turnover (sum of absolute weight changes)
    weight_changes = weights.diff().abs().sum(axis=1).fillna(0)
    turnover_cost = weight_changes * tc

    # Strategy return after costs
    strategy_returns = portfolio_returns - turnover_cost

    # Benchmark: SPY (or first ticker if SPY not available)
    if 'SPY' in returns_df.columns:
        benchmark_returns = returns_df['SPY']
    else:
        benchmark_returns = returns_df.iloc[:, 0]

    # Build results DataFrame
    results = pd.DataFrame({
        'strategy_return': strategy_returns,
        'strategy_cumulative': np.exp(strategy_returns.cumsum()) - 1,
        'benchmark_return': benchmark_returns,
        'benchmark_cumulative': np.exp(benchmark_returns.cumsum()) - 1,
        'turnover': weight_changes,
    }, index=common_dates)

    return results


# ---------------------------------------------------------------------------
# 2. Performance Metrics
# ---------------------------------------------------------------------------

def compute_metrics(results: pd.DataFrame) -> dict:
    """
    Compute all the stats you'd report in a backtest summary.

    BEGINNER NOTE:
    These are the standard metrics every quant fund reports:

    Annualized Return: What the strategy returns per year, on average.
      Calculated by compounding daily returns over 252 trading days.

    Annualized Volatility: How bumpy the ride is. Lower = smoother.

    Sharpe Ratio: Return per unit of risk. The holy grail metric.
      Sharpe = annualized_return / annualized_volatility
      (We're simplifying by assuming risk-free rate ≈ 0 for illustration)

    Max Drawdown: Worst peak-to-valley fall. Answers "how much could I
      have lost at the worst possible time?"

    Win Rate: What % of months did the strategy beat the benchmark?
    """
    strat = results['strategy_return']
    bench = results['benchmark_return']

    n_days = len(strat)
    n_years = n_days / 252

    # --- Strategy metrics ---
    total_strat = np.exp(strat.sum()) - 1
    annual_strat = (1 + total_strat) ** (1 / n_years) - 1

    annual_vol = strat.std() * np.sqrt(252)
    sharpe = annual_strat / annual_vol if annual_vol > 0 else 0

    # Max drawdown
    cumulative = np.exp(strat.cumsum())
    running_max = cumulative.cummax()
    drawdowns = (cumulative - running_max) / running_max
    max_drawdown = drawdowns.min()

    # --- Benchmark metrics ---
    total_bench = np.exp(bench.sum()) - 1
    annual_bench = (1 + total_bench) ** (1 / n_years) - 1

    # --- Win rate (monthly) ---
    monthly_strat = strat.resample('ME').sum()
    monthly_bench = bench.resample('ME').sum()
    common_months = monthly_strat.index.intersection(monthly_bench.index)
    if len(common_months) > 0:
        win_rate = (monthly_strat.loc[common_months] > monthly_bench.loc[common_months]).mean()
    else:
        win_rate = 0.5

    # --- Average turnover ---
    avg_turnover = results['turnover'].mean()

    return {
        'total_return': total_strat,
        'annual_return': annual_strat,
        'annual_volatility': annual_vol,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_drawdown,
        'benchmark_total_return': total_bench,
        'benchmark_annual_return': annual_bench,
        'win_rate': win_rate,
        'avg_daily_turnover': avg_turnover,
        'n_days': n_days,
    }


# ---------------------------------------------------------------------------
# 3. Permutation Test
# ---------------------------------------------------------------------------

def permutation_test(returns_df: pd.DataFrame, signals_df: pd.DataFrame,
                     real_sharpe: float, n_permutations: int = 200) -> float:
    """
    Test whether the strategy's performance is statistically significant.

    HOW IT WORKS:
    1. Take the real signals and shuffle them randomly (scramble which
       stocks get selected on which days)
    2. Re-run the backtest with shuffled signals
    3. Repeat 200 times
    4. Count: what % of random strategies beat the real one?

    If < 5% of random strategies beat ours → p-value < 0.05 → the result
    is "statistically significant" (probably not just luck).

    BEGINNER NOTE:
    This is like asking: "If a monkey randomly picked stocks, how often
    would it do better than our quantum score?" If the answer is "almost
    never," our signal is probably real.
    """
    print(f"  Running permutation test ({n_permutations} shuffles)...")
    rng = np.random.default_rng(42)
    beat_count = 0

    for i in range(n_permutations):
        # Shuffle signals: for each day, randomly permute which stocks are selected
        shuffled = signals_df.copy()
        for date in shuffled.index:
            row = shuffled.loc[date].values
            rng.shuffle(row)
            shuffled.loc[date] = row

        # Run backtest with shuffled signals
        results = backtest_strategy(returns_df, shuffled)
        metrics = compute_metrics(results)

        if metrics['sharpe_ratio'] >= real_sharpe:
            beat_count += 1

        if (i + 1) % 50 == 0:
            print(f"    Completed {i+1}/{n_permutations} permutations...")

    p_value = beat_count / n_permutations
    return p_value


# ---------------------------------------------------------------------------
# 4. Results Plot
# ---------------------------------------------------------------------------

def plot_backtest_results(results: pd.DataFrame, metrics: dict, p_value: float,
                          save_path: str = "outputs/backtest_results.png"):
    """
    Create a comprehensive backtest results chart.
    3 panels: cumulative returns, drawdown, and rolling Sharpe.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), height_ratios=[3, 1.5, 1.5])
    fig.suptitle("The Drunk Qubit — Backtest Results",
                 fontsize=16, fontweight='bold', y=0.98)

    # --- Panel 1: Cumulative Returns ---
    ax1 = axes[0]
    ax1.plot(results.index, results['strategy_cumulative'] * 100,
             color='#e74c3c', linewidth=2, label='Quantum Strategy')
    ax1.plot(results.index, results['benchmark_cumulative'] * 100,
             color='steelblue', linewidth=2, label='SPY Benchmark')
    ax1.fill_between(results.index, 0, results['strategy_cumulative'] * 100,
                     alpha=0.1, color='#e74c3c')
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.set_title("Strategy vs Benchmark")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Add stats box
    stats_text = (
        f"Strategy: {metrics['annual_return']*100:.1f}% ann. | "
        f"Sharpe: {metrics['sharpe_ratio']:.2f} | "
        f"Max DD: {metrics['max_drawdown']*100:.1f}%\n"
        f"Benchmark: {metrics['benchmark_annual_return']*100:.1f}% ann. | "
        f"Win Rate: {metrics['win_rate']*100:.0f}% | "
        f"p-value: {p_value:.3f}"
    )
    ax1.text(0.02, 0.05, stats_text, transform=ax1.transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # --- Panel 2: Drawdown ---
    ax2 = axes[1]
    cumulative = np.exp(results['strategy_return'].cumsum())
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max * 100

    ax2.fill_between(results.index, drawdown, 0, alpha=0.4, color='#e74c3c')
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("Strategy Drawdown")
    ax2.grid(True, alpha=0.3)

    # --- Panel 3: Rolling 60-day Sharpe ---
    ax3 = axes[2]
    rolling_ret = results['strategy_return'].rolling(60).mean() * 252
    rolling_vol = results['strategy_return'].rolling(60).std() * np.sqrt(252)
    rolling_sharpe = rolling_ret / rolling_vol

    ax3.plot(results.index, rolling_sharpe, color='#2ecc71', linewidth=1.5)
    ax3.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax3.axhline(y=1, color='green', linestyle='--', linewidth=0.5, alpha=0.5)
    ax3.set_ylabel("Rolling Sharpe (60d)")
    ax3.set_title("Rolling Risk-Adjusted Performance")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Backtest chart saved → {save_path}")


# ---------------------------------------------------------------------------
# MAIN — Full Pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("THE DRUNK QUBIT — Full Backtest Pipeline")
    print("=" * 60)

    # --- 30 large-cap tickers ---
    TICKERS = [
        "SPY", "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
        "BRK-B", "JPM", "V", "JNJ", "WMT", "PG", "MA", "HD", "DIS",
        "BAC", "XOM", "PFE", "KO", "PEP", "CSCO", "ABT", "MRK",
        "INTC", "NKE", "CRM", "ORCL", "AMD"
    ]

    # --- Step 1: Download data ---
    print(f"\n[1/5] Fetching data for {len(TICKERS)} tickers...")
    price_data = {}
    for t in TICKERS:
        price_data[t] = fetch_stock_data(t, period="5y")

    # Build returns DataFrame
    returns_dict = {}
    for t, df in price_data.items():
        if 'log_return' in df.columns and len(df) > 100:
            returns_dict[t] = df['log_return']

    returns_df = pd.DataFrame(returns_dict).dropna(how='all')
    returns_df = returns_df.fillna(0)
    print(f"  Returns matrix: {returns_df.shape[0]} days × {returns_df.shape[1]} stocks")

    # --- Step 2: Compute scores ---
    print(f"\n[2/5] Computing quantum scores (60-day rolling window)...")
    score_df = score_universe(price_data, window=60)
    print(f"  Score matrix: {score_df.shape}")

    # --- Step 3: Generate signals ---
    print(f"\n[3/5] Generating trading signals (top 20%)...")
    signals_df = generate_signals(score_df, top_pct=0.20)

    # Align signals and returns
    common_idx = returns_df.index.intersection(signals_df.index)
    common_cols = returns_df.columns.intersection(signals_df.columns)
    returns_aligned = returns_df.loc[common_idx, common_cols]
    signals_aligned = signals_df.loc[common_idx, common_cols]

    n_selected = signals_aligned.sum(axis=1).mean()
    print(f"  Average stocks held per day: {n_selected:.1f}")

    # --- Step 4: Run backtest ---
    print(f"\n[4/5] Running backtest with 10bps transaction costs...")
    results = backtest_strategy(returns_aligned, signals_aligned)
    metrics = compute_metrics(results)

    # --- Print results ---
    print(f"\n  ╔══════════════════════════════════════════╗")
    print(f"  ║        BACKTEST RESULTS SUMMARY          ║")
    print(f"  ╠══════════════════════════════════════════╣")
    print(f"  ║  Annualised Return:  {metrics['annual_return']*100:>7.2f}%            ║")
    print(f"  ║  Benchmark (SPY):    {metrics['benchmark_annual_return']*100:>7.2f}%            ║")
    print(f"  ║  Sharpe Ratio:       {metrics['sharpe_ratio']:>7.2f}             ║")
    print(f"  ║  Max Drawdown:       {metrics['max_drawdown']*100:>7.2f}%            ║")
    print(f"  ║  Win Rate (monthly): {metrics['win_rate']*100:>7.1f}%            ║")
    print(f"  ║  Avg Daily Turnover: {metrics['avg_daily_turnover']*100:>7.2f}%            ║")
    print(f"  ╚══════════════════════════════════════════╝")

    # --- Step 5: Permutation test ---
    print(f"\n[5/5] Permutation test (is this luck or skill?)...")
    p_value = permutation_test(returns_aligned, signals_aligned,
                                metrics['sharpe_ratio'], n_permutations=200)

    significance = "✓ Significant!" if p_value < 0.05 else "✗ Not significant"
    print(f"\n  Permutation p-value: {p_value:.3f} → {significance}")
    if p_value < 0.05:
        print(f"  → Less than 5% of random strategies beat ours — not just luck!")
    else:
        print(f"  → Random strategies often do as well — signal may be weak.")

    # --- Plot ---
    print(f"\n  Generating results chart...")
    plot_backtest_results(results, metrics, p_value)

    # --- Write JSON for frontend ---
    import json
    stats_for_web = {
        'annual_return': round(metrics['annual_return'], 4),
        'benchmark_annual_return': round(metrics['benchmark_annual_return'], 4),
        'sharpe_ratio': round(metrics['sharpe_ratio'], 4),
        'max_drawdown': round(metrics['max_drawdown'], 4),
        'win_rate': round(metrics['win_rate'], 4),
        'avg_daily_turnover': round(metrics['avg_daily_turnover'], 4),
        'p_value': round(p_value, 4),
        'n_days': metrics['n_days'],
    }
    stats_path = Path("outputs/backtest_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, 'w') as f:
        json.dump(stats_for_web, f, indent=2)
    print(f"  ✓ Stats JSON saved → {stats_path}")

    print("\n✓ Chunk 4 complete! Full backtest done.")
    print("  Check outputs/backtest_results.png")
    print("  Frontend will auto-load stats from outputs/backtest_stats.json")
