import random
import copy
from matrix_math import check_rank_deficiency, is_singular, safe_determinant

class QLearningAgent:
    def __init__(self, action_space_size, env, alpha=0.001, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.1):
        self.weights = {
            "det": 0.0,
            "num_empty": 0.0,
            "rank": 0.0,
            "zero_rows": 0.0,
            "action_value": 0.0,
            "bias": 0.0
        }
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.action_space_size = action_space_size

    def get_q_value(self, features):
        return sum(self.weights[f] * features.get(f, 0.0) for f in self.weights)

    def get_action(self, state, valid_actions):
        if random.random() < self.epsilon:
            return random.choice(valid_actions)
        
        q_vals = []
        for a in valid_actions:
            next_state, action_val = self.env.simulate_step(state, a)
            features = self.env.extract_features(next_state, action_val)
            q_vals.append((a, self.get_q_value(features)))
            
        max_q = max(q_vals, key=lambda x: x[1])[1]
        best_actions = [a for a, q in q_vals if abs(q - max_q) < 1e-6]
        
        # Tie-breaking dynamically handled by random choice among best
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, done, next_valid_actions):
        _, action_val = self.env.simulate_step(state, action)
        features = self.env.extract_features(next_state, action_val)
        current_q = self.get_q_value(features)
        
        if done:
            next_q = 0
        else:
            if next_valid_actions:
                q_vals = []
                for a in next_valid_actions:
                    ns, av = self.env.simulate_step(next_state, a)
                    fs = self.env.extract_features(ns, av)
                    q_vals.append(self.get_q_value(fs))
                next_q = max(q_vals) if q_vals else 0
            else:
                next_q = 0
                
        td_error = reward + self.gamma * next_q - current_q
        
        # Clip TD error to avoid exploding gradients
        td_error = max(-100.0, min(100.0, td_error))
        
        for f in self.weights:
            # Clip weights to avoid nan
            self.weights[f] += self.alpha * td_error * features.get(f, 0.0)
            self.weights[f] = max(-1000.0, min(1000.0, self.weights[f]))

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

class HeuristicAgent:
    def __init__(self, env):
        self.env = env
        
    def get_action(self, valid_actions):
        best_score = float('-inf')
        best_action = None

        for action in valid_actions:
            if action == "UNDO":
                continue
                
            r, c, val = self.env.decode_action(action)
            temp_board = [list(row) for row in self.env.board]
            temp_board[r][c] = val
            
            if check_rank_deficiency(temp_board):
                continue
                
            if is_singular(temp_board):
                continue
                
            # Maximize determinant magnitude to avoid singular states and instability
            score = abs(safe_determinant(temp_board))
            
            if score > best_score:
                best_score = score
                best_action = action

        if best_action is None:
            # Fallback
            fallback = [a for a in valid_actions if a != "UNDO"]
            return random.choice(fallback) if fallback else valid_actions[0]
            
        return best_action
