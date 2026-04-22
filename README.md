<div align="center">
  
# 🧠 Matrix Game AI: Feature-Based Q-Learning
**A Zero-Dependency Reinforcement Learning Environment Built in Pure Python**

![Python](https://img.shields.io/badge/Python-3.6+-blue.svg)
![Dependencies](https://img.shields.io/badge/Dependencies-None-brightgreen.svg)
![AI](https://img.shields.io/badge/AI-Approximate_Q--Learning-orange.svg)
![UI](https://img.shields.io/badge/UI-Tkinter-purple.svg)

</div>

---

## 🎯 The Game
Welcome to the Matrix Game! This is an asymmetric, mathematics-driven puzzle played on a 4x4 grid. 

- **The Rules:** Players take turns placing a number from the set `[-3, -2, -1, 1, 2, 3]` into an empty cell. The number `0` is strictly forbidden.
- **The Catch:** You cannot make a move that causes immediate linear dependency (a row becoming a perfect multiple of another). Attempting to do so triggers a `Rank Deficiency` traceback, penalizing the player.
- **The Objective:** 
  - **Player 1 (The RL Agent):** Wants the final, fully filled matrix to be **Regular** (Determinant ≠ 0).
  - **Player 2 (The Human / Heuristic):** Wants the final matrix to be **Singular** (Determinant == 0).

---

## 🤖 The Architecture: Why This AI is "Proper"

To address the state-space explosion inherent in a 4x4 matrix game (over 33 trillion possible configurations), we bypassed traditional Tabular Q-Learning and built a highly generalized **Approximate (Feature-Based) Q-Learning** model.

### 1. State → Feature Representation
Instead of storing Q-values for every possible matrix configuration, the agent extracts core structural properties to approximate the Q-function as a linear combination of these features:
*   **`det`**: Magnitude of stability.
*   **`num_empty`**: Game progress.
*   **`rank`**: Mathematical dimension via Gaussian elimination.
*   **`zero_rows`**: Structural penalties.
*   **`action_value`**: Learning contextual advantages of -3 vs +3.

### 2. Dense Reward Shaping
The learning signal is continuous, providing strict feedback loops:
*   **Step penalty**: `-0.1`
*   **Determinant improvement**: `+1.0`
*   **Determinant degradation**: `-1.0`
*   **Invalid move (rank issue)**: `-5.0` (triggers rollback)
*   **Singular matrix**: `-50.0` (Loss)
*   **Full board (non-singular)**: `+50.0` (Win)

### 3. Smart Heuristic Baseline
The training baseline `HeuristicAgent` does not play randomly. It actively simulates all valid moves, avoids singular states, and greedily maximizes the determinant magnitude to force the RL agent into deeper, high-quality exploration.

---

## 💎 Elegant Design Choices

1. **Constraint-Aware RL**: Avoids invalid matrix structures proactively during learning through Action Pruning.
2. **Rollback Mechanism**: Prevents dead-end states and maintains training continuity via explicit `UNDO` actions inside the active policy.
3. **Minimalist Linear Algebra**: Solves Gaussian elimination, safe determinants, and rank deficiency entirely in native Python. **No `numpy` or `sympy` required.**

---

## 🚀 How to Run

Because this project uses pure Python and standard libraries (`tkinter`), installation is instant.

### 1. Train the Model
Run the training loop to simulate games using gradient descent to optimize feature weights, outputting to `weights.json`.
```bash
python train.py
```

### 2. Evaluate the Agent
Run large-scale, headless simulations to test the RL Agent against the Heuristic Agent and calculate the Win Rate and Average Game Length.
```bash
python evaluate.py
```

### 3. Play the Game!
Launch the interactive graphical user interface. You can select your game mode from the main menu and try to mathematically outsmart the generalized AI!
```bash
python play.py
```

---
*Built with logic, math, and Reinforcement Learning.*
