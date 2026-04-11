Built a quantum-inspired momentum trading system this weekend. Here's the idea in 30 seconds:

Most stock prices behave like a drunk person stumbling randomly — steps cancel out and you don't go very far. But some stocks trend. They "remember" their direction. In quantum mechanics, there's a perfect analogy for this: the quantum walk.

A classical random walker spreads as √t. A quantum walker — moving in superposition — spreads as t. Quadratically faster. That difference is measurable.

So I built a pipeline that does exactly that:

→ Simulates quantum walks using real quantum circuits (PennyLane)
→ Computes rolling Hurst exponents on 30 large-cap stocks to measure how "quantum-like" each price path is
→ Ranks stocks cross-sectionally and goes long the top quintile
→ Backtests the strategy over 5 years with transaction costs and validates with permutation testing

The results? Honest. The raw Hurst signal alone doesn't beat SPY as a standalone factor. But that's the point — this isn't about building a magic money printer. It's about bridging quantum computing, statistical signal processing, and quantitative finance into one coherent system.

What I actually learned building this:

1. Quantum walks exhibit linear spreading due to constructive interference at the distribution tails — verified this on a 6-qubit circuit
2. The Hurst exponent is a powerful measure of long-range dependence, but as a single factor it needs to be combined with regime detection or cross-asset signals to generate meaningful alpha
3. Permutation testing is non-negotiable for backtest validation — without it you're just curve-fitting noise

Tech: Python, PennyLane, yfinance, NumPy, Pandas, Matplotlib

The full codebase is open source with a live interactive demo. Link in comments.

#QuantumComputing #QuantitativeFinance #MachineLearning #Python #AlgoTrading
