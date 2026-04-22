# Summary on Reinforcement Learning

Reinforcement Learning (RL) is an area of machine learning framework aimed at making sequential decisions by modeling a software agent placed in an interactive environment. Rather than utilizing labeled historical answers (as seen in supervised learning), an RL architecture explores the environment, receives state perceptions, takes actions, and processes reward mechanisms. The fundamental goal of the mechanism is to maximize cumulative future rewards through trial-and-error feedback loops.

## Explicit Reward Function

To train the Q-Learning agent effectively, the environment enforces strict feedback loops through an explicitly defined reward function. The RL agent's overarching objective is to keep the matrix "Regular" (determinant ≠ 0).

*   **Valid Move (`+1`)**: Standard placement of a number that does not trigger a game-ending condition or rule violation.
*   **Rank Deficiency Penalty (`-5`)**: Attempting to place a number that immediately drops the rank of the matrix. This invokes a rollback mechanic (Traceback) and nullifies the move.
*   **Occupied Cell Penalty (`-10`)**: Attempting to place a number in a cell that is already occupied.
*   **Winning Reward (`+10`)**: The board is successfully filled, and the matrix is evaluated as Regular (determinant ≠ 0).
*   **Losing Penalty (`-10`)**: The board is filled, but the matrix evaluates to Singular (determinant = 0).

## Specific Description of Q-Learning

Q-Learning is a specific, model-free reinforcement learning algorithm. It aims to learn the value of an action in a particular state by mapping `(State, Action)` pairs to subjective scores known as Q-values. It is represented through a table schema (or neural network, for deep Q-learning). In a tabular approach, discrete board states map strictly to actions:

1. **Initialization:** A Q-table initializes arbitrarily (usually near 0).
2. **Exploration vs Exploitation (Epsilon-Greedy):** The agent rolls a random probability. If it sits below `epsilon`, it plays randomly exploring unknown actions. Otherwise, it exploits the highest recognized Q-Value mapped to its state. 
3. **Bellman Equation Updating:** When a move is completed, the Q-Value updates via temporal difference.
   `Q_new(s_t, a_t) = Q_old(s_t, a_t) + alpha * (reward + gamma * max(Q(s_t+1, a)) - Q_old(s_t, a_t))`
   Where `alpha` acts as learning velocity, and `gamma` acts as the discount factor for distant future observations. 

Over sequential game transitions, the optimal paths mathematically converge.

## Heuristic Agent Explanation

While the RL Agent relies on the Bellman equation to map state paths over time, the `HeuristicAgent` serves as the baseline opponent. The heuristic strategy involves shallow simulation:
1. It analyzes all available empty cells and possible numbers.
2. It loops through permutations and simulates placing them onto a temporary board.
3. It performs a real-time matrix rank evaluation. If the placement causes an immediate rank deficiency (linear dependency across rows), it rejects it.
4. It accepts the first move that successfully avoids rank deficiency. 

By avoiding immediate suicide via the `-5` penalty, the heuristic opponent acts intelligently, forcing the RL agent to play longer, deeper games. This ensures high-quality state-space exploration during training instead of easy wins against random noise.

## Elegant Implementation Detail

A particularly elegant aspect of this implementation is the execution of environment-validated rank deficiencies minimizing dependencies, exclusively natively. 

### Pure Python Matrix Rank Mathematics and Tracebacks
We entirely circumvent the need for heavy matrix libraries (such as `numpy` or `sympy`) to evaluate the environment matrix's structure, solving the "minimal external libraries" constraint organically. 
The system extracts dynamically initialized rows natively and computes rank dimension checks linearly across Gaussian reduction via relative pivot normalizations natively wrapped in the mathematical environment model.

This enforces the game constraints perfectly: dynamically checking if placing a parameter linearly scales alongside existing rows, throwing an exception, issuing a penalty reward matrix (-5), and explicitly using a traceback cache implementation (`self.history`) to immediately pop the board state back without mutating the visual progression.
