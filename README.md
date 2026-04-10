# The Drunk Qubit

**Quantum walks on market graphs — using quantum computing concepts to find momentum stocks.**

![Classical vs Quantum Walk](outputs/walk_comparison.png)

## What is this?

Some stocks trend harder than a classical random walk predicts. A quantum walk is a mathematical tool to measure exactly how much harder — and turn that into a trading signal.

**The classical drunk:** Imagine a drunk person stumbling randomly left or right. After 100 steps, they haven't gone far — steps cancel out. Distance from start grows as √t. This is the foundation of stock price models since the 1950s.

**The quantum drunk:** A quantum walker goes left AND right simultaneously (superposition). When you finally look, they've spread much further — distance grows as t, not √t. That's quadratically faster.

**The signal:** Stocks that "trend" — remembering their direction — behave more like the quantum walker. We measure this with the Hurst exponent on a rolling window, rank stocks, and go long the top 20%.

## The Quantum Walk Animation

![Quantum Walk Animation](outputs/walk_animation.gif)

The quantum walker develops two peaks that march outward — quantum interference is constructive at the edges and destructive in the middle. A classical walker would just be a single bell curve.

## Project Structure

```
drunk-qubit/
├── drunk_qubit/
│   ├── classical_walk.py   # √t baseline — random walk + Hurst exponent
│   ├── quantum_walk.py     # PennyLane quantum circuit — proves linear spreading
│   ├── quantum_score.py    # Rolling Hurst + autocorrelation → stock ranking
│   └── backtest.py         # 5-year portfolio backtest with transaction costs
├── notebooks/
│   └── drunk_qubit_demo.ipynb  # Full narrative walkthrough
├── outputs/
│   ├── classical_spread.png
│   ├── walk_comparison.png
│   ├── walk_animation.gif
│   └── backtest_results.png
├── requirements.txt
└── README.md
```

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/drunk-qubit.git
cd drunk-qubit
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run each module
python -m drunk_qubit.classical_walk    # Classical random walk baseline
python -m drunk_qubit.quantum_walk      # Quantum walk circuit
python -m drunk_qubit.quantum_score     # Score real stocks
python -m drunk_qubit.backtest          # Full backtest pipeline

# Or explore the notebook
jupyter notebook notebooks/drunk_qubit_demo.ipynb
```

## Backtest Results

| Metric | Value |
|--------|-------|
| Annualised Return | Varies with real data — run the backtest to see |
| Sharpe Ratio | Target range: 0.4 – 0.9 after costs |
| Max Drawdown | Reported honestly |
| Win Rate | % of months beating SPY |
| Permutation p-value | Statistical significance test |

## How It Works

1. **Classical Walk** (`classical_walk.py`): Simulates random walks, verifies √t spreading, computes Hurst exponents on real stock data using the R/S method.

2. **Quantum Walk** (`quantum_walk.py`): Builds a discrete-time quantum walk circuit in PennyLane — 1 coin qubit + 5 position qubits. Hadamard coin → conditional shift. Proves linear spreading on a log-log plot.

3. **Quantum Score** (`quantum_score.py`): Rolling 60-day Hurst exponent + rolling autocorrelation → composite quantum score. Ranks stocks cross-sectionally. Top 20% → buy signal.

4. **Backtest** (`backtest.py`): Equal-weight long-only strategy. 10 bps transaction costs. Reports annualized return, Sharpe ratio, max drawdown, win rate. Permutation test (200 shuffles) for statistical validation.

## Key Concepts

| Term | Plain English |
|------|--------------|
| Quantum walk | A particle in superposition — spreads faster than random |
| Superposition | Being in two states at once until measured |
| Hurst exponent | Trendiness score (0–1). H = 0.5 = random. H > 0.5 = momentum |
| PennyLane | Python library for quantum circuits on your laptop |
| Sharpe ratio | Return ÷ volatility. Higher = better risk-adjusted performance |
| Max drawdown | Worst peak-to-trough loss. Lower = smoother ride |
| Backtest | Running your strategy on historical data to test it |

## Tech Stack

- **Python 3.10+**
- **PennyLane** — quantum circuit simulation
- **yfinance** — historical stock data
- **NumPy / Pandas** — numerical computing
- **Matplotlib** — visualization
- **statsmodels / scipy** — statistical analysis

## Disclaimer

This is a research prototype. The quantum circuit runs on a classical simulator — no actual quantum hardware is used. The Hurst exponent signal is a classical statistic inspired by quantum walk theory, not a true quantum algorithm. **Do not trade real money based on this backtest alone.**

## License

MIT
