#!/bin/bash
# ──────────────────────────────────────────────
# The Drunk Qubit — Build Script
# Run this ONCE to generate all outputs.
# After this, index.html will show real results.
# ──────────────────────────────────────────────

set -e
echo ""
echo "  ╔═══════════════════════════════════════╗"
echo "  ║     THE DRUNK QUBIT — Building...     ║"
echo "  ╚═══════════════════════════════════════╝"
echo ""

# Step 1: Classical walk
echo "━━━ [1/4] Classical walk baseline ━━━"
python -m drunk_qubit.classical_walk
echo ""

# Step 2: Quantum walk (slowest step)
echo "━━━ [2/4] Quantum walk circuit ━━━"
python -m drunk_qubit.quantum_walk
echo ""

# Step 3: Quantum scoring
echo "━━━ [3/4] Quantum scoring ━━━"
python -m drunk_qubit.quantum_score
echo ""

# Step 4: Full backtest (writes stats JSON for frontend)
echo "━━━ [4/4] Full backtest ━━━"
python -m drunk_qubit.backtest
echo ""

echo "  ╔═══════════════════════════════════════╗"
echo "  ║           BUILD COMPLETE              ║"
echo "  ╠═══════════════════════════════════════╣"
echo "  ║                                       ║"
echo "  ║  Generated files:                     ║"
echo "  ║    outputs/classical_spread.png       ║"
echo "  ║    outputs/walk_comparison.png        ║"
echo "  ║    outputs/walk_animation.gif         ║"
echo "  ║    outputs/backtest_results.png       ║"
echo "  ║    outputs/backtest_stats.json        ║"
echo "  ║                                       ║"
echo "  ║  Now open index.html in your browser  ║"
echo "  ║  or deploy to GitHub Pages.           ║"
echo "  ║                                       ║"
echo "  ╚═══════════════════════════════════════╝"
