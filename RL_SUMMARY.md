# 🧠 Reinforcement Learning & Architecture Summary

This document outlines the core AI principles driving the Matrix Game, breaking down Reinforcement Learning, the specific flavor of Q-Learning we utilized, and the elegant engineering decisions that make the system highly efficient.

---

## 1. Reinforcement Learning (RL) Overview

Reinforcement Learning is an area of Machine Learning inspired by behavioral psychology. It focuses on how an **Agent** ought to take **Actions** within an **Environment** in order to maximize some notion of cumulative **Reward**.

Unlike supervised learning (where a model is given labeled data to study), an RL agent learns purely by trial and error. 
- **State ($S$)**: The current configuration of the environment.
- **Action ($A$)**: A valid move the agent can make.
- **Reward ($R$)**: Immediate feedback (positive or negative) given by the environment after an action.
- **Policy ($\pi$)**: The underlying strategy the agent develops; a mapping of what action to take in what state.

In this Matrix Game, the agent's objective is to construct a **Regular Matrix** (`det(A) ≠ 0`). It explores billions of game trajectories, receiving punishments for causing rank deficiency or singularity, and rewards for stabilizing the matrix structure.

---

## 2. Q-Learning

**Q-Learning** is a specific, model-free reinforcement learning algorithm. Its goal is to learn the **Quality** (the "Q-value") of a specific action in a specific state. 

The Q-value represents the *expected future cumulative reward* of taking action $A$ in state $S$. The algorithm updates its knowledge using the **Bellman Equation**:

$$Q(S, A) = Q(S, A) + \alpha \times [R + \gamma \times \max(Q(S', A')) - Q(S, A)]$$

Where:
- $\alpha$ (Alpha) is the **Learning Rate** (how much new information overrides old information).
- $\gamma$ (Gamma) is the **Discount Factor** (how much the agent cares about long-term future rewards vs immediate rewards).
- $S'$ is the next state.

In standard Tabular Q-Learning, the agent builds a massive lookup table containing a score for every single possible state. However, a 4x4 matrix game has roughly **33 Trillion** possible board combinations, making a lookup table mathematically impossible to complete.

---

## 3. Elegant Algorithms & Implementation Methods

To bypass the limitations of traditional Q-Learning, we implemented several highly elegant architectural solutions:

### A. Approximate (Feature-Based) Q-Learning
Instead of memorizing exact, literal board configurations, the agent extracts **Structural Features** from the matrix. We process the matrix into 5 linear metrics:
1. `det`: The absolute magnitude of the matrix determinant.
2. `num_empty`: The number of empty cells remaining.
3. `rank`: The mathematical dimension of the matrix via Gaussian elimination.
4. `zero_rows`: The count of structurally dead rows.
5. `action_value`: The specific numerical integer being placed (`-3` vs `+3`).

The agent maintains a tiny dictionary of just 6 weights (one for each feature, plus a bias). To evaluate an action, it simply calculates the dot product of the Features and its Weights:
$$Q(S, A) = \sum (Weight_i \times Feature_i)$$
This allows the agent to **generalize**. If it sees a board state it has never encountered before, it doesn't freeze; it simply evaluates the structural math and makes an intelligent, generalized decision.

### B. Action Pruning (Constraint-Aware RL)
Before the agent even scores available moves, the Environment performs a shallow simulation of every available option. If placing a number immediately causes a row to become linearly dependent (Rank Deficiency), the Environment silently **prunes** that action from the valid list. 
By constraining the action space, the agent spends 100% of its processing power evaluating strategically viable moves rather than stumbling into mathematically impossible dead-ends.

### C. Pure-Python Linear Algebra
Typically, evaluating determinants and matrix ranks requires heavy external C-based libraries like `numpy` or `sympy`. To keep this project ultra-lightweight and portable, we implemented **Gaussian Elimination** natively in Python. The custom `safe_determinant()` algorithm dynamically resolves empty `None` cells as `0`s, allowing the mathematical engine to evaluate intermediate, partially-filled game states without crashing.
