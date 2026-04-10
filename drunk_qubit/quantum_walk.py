"""
quantum_walk.py — The Quantum Drunk
=====================================
This module implements a discrete-time quantum walk using PennyLane.

KEY CONCEPTS FOR BEGINNERS:
---------------------------
Qubit: The quantum version of a bit. A bit is 0 OR 1. A qubit can be 0 AND 1
at the same time (superposition) until you measure it.

Quantum Walk: Instead of flipping a coin (classical), we apply a "Hadamard gate"
to a coin qubit — putting it in superposition of left AND right. Then we
conditionally shift the walker's position. Because the coin is in superposition,
the walker moves BOTH directions simultaneously.

Why it spreads faster: In a classical walk, left and right steps cancel out
(destructive averaging). In a quantum walk, the probability amplitudes interfere
CONSTRUCTIVELY at the edges, so the walker is much more likely to be found
far from the start. Spread grows as t (linear) instead of sqrt(t).

PennyLane: A Python library that lets you build quantum circuits and simulate
them on your laptop — no quantum computer needed. Think of it as "PyTorch
but for quantum."

Circuit structure:
  - Wire 0: "Coin" qubit (Hadamard = fair quantum coin flip)
  - Wires 1-5: "Position" register (5 qubits = 32 positions, centered at 16)
  - Each step: Hadamard(coin) → Conditional shift (increment/decrement position)
"""

import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Quantum Walk Circuit
# ---------------------------------------------------------------------------

N_POSITION_WIRES = 5  # 2^5 = 32 positions (labeled 0 to 31)
N_POSITIONS = 2 ** N_POSITION_WIRES
CENTER = N_POSITIONS // 2  # Position 16 = "start"

# Total wires: 1 coin + 5 position
COIN_WIRE = 0
POSITION_WIRES = list(range(1, N_POSITION_WIRES + 1))
ALL_WIRES = [COIN_WIRE] + POSITION_WIRES

# Create a PennyLane device (quantum simulator running on your CPU)
dev = qml.device("default.qubit", wires=len(ALL_WIRES))


def increment_position():
    """
    Increment the position register by 1 (binary addition).

    BEGINNER NOTE:
    The position is stored as a 5-bit binary number across 5 qubits.
    To add 1 in binary, we flip bits from least significant to most,
    stopping when we flip a 0→1. This is done with multi-controlled
    NOT (Toffoli-like) gates.

    Example: position = 01010 (= 10 in decimal)
    After increment: 01011 (= 11)
    """
    n = len(POSITION_WIRES)
    # Binary increment using cascaded CNOT/Toffoli gates
    for i in range(n - 1, 0, -1):
        controls = POSITION_WIRES[i:n]
        target = POSITION_WIRES[i - 1]
        qml.MultiControlledX(wires=controls + [target])
    # Flip the least significant bit (always happens in +1)
    qml.PauliX(wires=POSITION_WIRES[-1])


def decrement_position():
    """
    Decrement the position register by 1 (reverse of increment).
    """
    n = len(POSITION_WIRES)
    qml.PauliX(wires=POSITION_WIRES[-1])
    for i in range(1, n):
        controls = POSITION_WIRES[i:n]
        target = POSITION_WIRES[i - 1]
        qml.MultiControlledX(wires=controls + [target])


def one_step():
    """
    One step of the quantum walk:
    1. Apply Hadamard to the coin qubit (superposition of left/right)
    2. If coin = |0⟩ → move position LEFT (decrement)
    3. If coin = |1⟩ → move position RIGHT (increment)

    BEGINNER NOTE:
    The Hadamard gate is the quantum equivalent of a fair coin flip.
    It transforms |0⟩ → (|0⟩ + |1⟩)/√2  — equal chance of both states.
    But unlike a classical coin, both outcomes EXIST simultaneously.

    The conditional shift means: "do different things depending on the
    coin state, but since the coin is in superposition, do BOTH."
    """
    # Quantum coin flip
    qml.Hadamard(wires=COIN_WIRE)

    # Conditional shift: coin=|0⟩ → decrement, coin=|1⟩ → increment
    # First: if coin=|1⟩, increment position
    qml.ctrl(increment_position, control=COIN_WIRE, control_values=[1])()

    # Then: if coin=|0⟩, decrement position
    qml.ctrl(decrement_position, control=COIN_WIRE, control_values=[0])()


@qml.qnode(dev)
def quantum_walk_circuit(n_steps: int):
    """
    Full quantum walk circuit.

    1. Initialize position to CENTER (binary encode 16 = 10000)
    2. Apply n_steps of the walk
    3. Measure probability of each position

    Returns: probability distribution over all 2^6 = 64 basis states
    (we'll extract just the position part)
    """
    # Set starting position to CENTER (16 = binary 10000)
    # Flip the MSB of the position register
    qml.PauliX(wires=POSITION_WIRES[0])

    # Apply n_steps of the quantum walk
    for _ in range(n_steps):
        one_step()

    # Return probabilities of all basis states
    return qml.probs(wires=ALL_WIRES)


# ---------------------------------------------------------------------------
# 2. Extract Position Probabilities
# ---------------------------------------------------------------------------

def get_position_distribution(n_steps: int) -> np.ndarray:
    """
    Run the quantum walk for n_steps and return the probability of each position.

    BEGINNER NOTE:
    The circuit returns probabilities for ALL basis states (coin × position).
    We "trace out" (sum over) the coin qubit to get just the position
    probabilities. This is like asking "where is the walker?" without
    caring about the coin state.
    """
    # Get full probability distribution
    full_probs = quantum_walk_circuit(n_steps)

    # Sum over coin qubit (first qubit) to get position-only distribution
    # Basis states are ordered: |coin⟩|position⟩
    # Even indices = coin=0, odd indices = coin=1
    position_probs = np.zeros(N_POSITIONS)
    for i in range(len(full_probs)):
        # Position index = last 5 bits
        pos_idx = i % N_POSITIONS
        position_probs[pos_idx] += full_probs[i]

    return position_probs


# ---------------------------------------------------------------------------
# 3. Compute Spreading (Standard Deviation)
# ---------------------------------------------------------------------------

def compute_quantum_spreading(max_steps: int = 20) -> dict:
    """
    Run the quantum walk for 1, 2, ..., max_steps and measure the spread
    (standard deviation of position) at each step.

    BEGINNER NOTE:
    Standard deviation = how "spread out" the walker is from the center.
    - Classical: std grows as sqrt(t) → slope ≈ 0.5 on log-log plot
    - Quantum: std grows as t → slope ≈ 1.0 on log-log plot

    That 2x difference in slope is the whole magic — the quantum walker
    explores the space quadratically faster.
    """
    print(f"  Running quantum walk for steps 1 to {max_steps}...")
    steps_list = []
    spreads = []

    positions = np.arange(N_POSITIONS) - CENTER  # positions centered at 0

    for s in range(1, max_steps + 1):
        probs = get_position_distribution(s)

        # Mean position (should be near 0 for symmetric walk)
        mean_pos = np.sum(positions * probs)

        # Standard deviation = spread
        std_pos = np.sqrt(np.sum((positions - mean_pos) ** 2 * probs))

        steps_list.append(s)
        spreads.append(std_pos)

        if s % 5 == 0:
            print(f"    Step {s}/{max_steps}: spread = {std_pos:.3f}")

    # Fit slope on log-log plot
    log_t = np.log(steps_list)
    log_spread = np.log(np.array(spreads) + 1e-10)
    slope, intercept = np.polyfit(log_t, log_spread, 1)

    return {
        'steps': np.array(steps_list),
        'spreads': np.array(spreads),
        'slope': slope,
        'intercept': intercept
    }


# ---------------------------------------------------------------------------
# 4. Classical Walk Spreading (for comparison)
# ---------------------------------------------------------------------------

def compute_classical_spreading_analytical(max_steps: int = 20) -> dict:
    """
    Theoretical classical spreading: std = sqrt(t).
    No simulation needed — it's just math.
    """
    steps = np.arange(1, max_steps + 1)
    spreads = np.sqrt(steps)  # Classical: spread = sqrt(t)

    log_t = np.log(steps)
    log_spread = np.log(spreads)
    slope, intercept = np.polyfit(log_t, log_spread, 1)

    return {
        'steps': steps,
        'spreads': spreads,
        'slope': slope,
        'intercept': intercept
    }


# ---------------------------------------------------------------------------
# 5. Comparison Plot
# ---------------------------------------------------------------------------

def plot_comparison(quantum_data: dict, classical_data: dict,
                    save_path: str = "outputs/walk_comparison.png"):
    """
    The headline chart: classical vs quantum spreading on one plot.
    This is the chart that goes at the top of your README.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Classical vs Quantum Walk — The Core Insight",
                 fontsize=14, fontweight='bold')

    # LEFT: Linear scale
    ax1.plot(classical_data['steps'], classical_data['spreads'],
             'o-', color='steelblue', linewidth=2, markersize=4,
             label=f'Classical (slope={classical_data["slope"]:.2f})')
    ax1.plot(quantum_data['steps'], quantum_data['spreads'],
             's-', color='#e74c3c', linewidth=2, markersize=4,
             label=f'Quantum (slope={quantum_data["slope"]:.2f})')
    ax1.set_xlabel("Number of Steps")
    ax1.set_ylabel("Spread (Std Dev of Position)")
    ax1.set_title("Linear Scale")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # RIGHT: Log-log scale (slopes are clearly visible here)
    ax2.loglog(classical_data['steps'], classical_data['spreads'],
               'o-', color='steelblue', linewidth=2, markersize=4,
               label=f'Classical: slope = {classical_data["slope"]:.3f}')
    ax2.loglog(quantum_data['steps'], quantum_data['spreads'],
               's-', color='#e74c3c', linewidth=2, markersize=4,
               label=f'Quantum: slope = {quantum_data["slope"]:.3f}')

    # Reference lines
    t = quantum_data['steps']
    ax2.loglog(t, 0.8 * np.sqrt(t), '--', color='steelblue', alpha=0.5,
               label='~ √t (classical theory)')
    ax2.loglog(t, 0.4 * t, '--', color='#e74c3c', alpha=0.5,
               label='~ t (quantum theory)')

    ax2.set_xlabel("Steps (log scale)")
    ax2.set_ylabel("Spread (log scale)")
    ax2.set_title("Log-Log Scale — Slopes Tell the Story")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Comparison chart saved → {save_path}")


# ---------------------------------------------------------------------------
# 6. Animation
# ---------------------------------------------------------------------------

def create_walk_animation(max_steps: int = 18, save_path: str = "outputs/walk_animation.gif"):
    """
    Create a GIF showing the quantum probability distribution evolving over time.
    The bimodal peaks spreading outward is the "hero visual" of the project.

    BEGINNER NOTE:
    Unlike the classical walk (bell curve centered at 0), the quantum walk
    develops TWO peaks that move away from the center. This is because of
    constructive interference — the quantum amplitudes add up at the edges
    instead of averaging out in the middle.
    """
    print(f"  Generating animation ({max_steps} frames)...")
    positions = np.arange(N_POSITIONS) - CENTER

    # Pre-compute all distributions
    distributions = []
    for s in range(1, max_steps + 1):
        probs = get_position_distribution(s)
        distributions.append(probs)
        if s % 5 == 0:
            print(f"    Computed frame {s}/{max_steps}")

    # Create animation
    fig, ax = plt.subplots(figsize=(10, 5))

    def animate(frame_idx):
        ax.clear()
        probs = distributions[frame_idx]
        step = frame_idx + 1

        # Bar chart of position probabilities
        colors = ['#e74c3c' if p > 0.01 else '#3498db' for p in probs]
        ax.bar(positions, probs, color=colors, alpha=0.8, width=0.8)

        ax.set_xlim(-CENTER - 1, CENTER + 1)
        ax.set_ylim(0, max(0.35, max(probs) * 1.2))
        ax.set_xlabel("Position", fontsize=12)
        ax.set_ylabel("Probability", fontsize=12)
        ax.set_title(f"Quantum Walk — Step {step}/{max_steps}",
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.2)

        # Add annotation
        std = np.sqrt(np.sum((positions ** 2) * probs))
        ax.text(0.02, 0.95, f"Spread (σ) = {std:.2f}\nClassical σ would be {np.sqrt(step):.2f}",
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    anim = FuncAnimation(fig, animate, frames=max_steps, interval=400, repeat=True)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(save_path, writer=PillowWriter(fps=3))
    plt.close()
    print(f"  ✓ Animation saved → {save_path}")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("THE QUANTUM DRUNK — Quantum Walk with PennyLane")
    print("=" * 60)

    # --- Step 1: Run quantum walk and measure spreading ---
    print("\n[1/3] Computing quantum walk spreading...")
    quantum_data = compute_quantum_spreading(max_steps=20)
    classical_data = compute_classical_spreading_analytical(max_steps=20)

    print(f"\n  ┌────────────────────────────────────────┐")
    print(f"  │  Classical spreading slope: {classical_data['slope']:.4f}      │")
    print(f"  │  Quantum spreading slope:   {quantum_data['slope']:.4f}      │")
    print(f"  │                                        │")
    print(f"  │  Quantum spreads ~{quantum_data['slope']/classical_data['slope']:.1f}x faster!       │")
    print(f"  └────────────────────────────────────────┘")

    # --- Step 2: Comparison chart ---
    print("\n[2/3] Generating comparison chart...")
    plot_comparison(quantum_data, classical_data)

    # --- Step 3: Animation ---
    print("\n[3/3] Creating probability distribution animation...")
    create_walk_animation(max_steps=18)

    print("\n✓ Chunk 2 complete!")
    print("  Check outputs/walk_comparison.png and outputs/walk_animation.gif")
