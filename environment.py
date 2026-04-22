import random
import copy
from matrix_math import check_rank_deficiency, is_singular, safe_determinant, safe_rank, count_zero_rows

ALLOWED_NUMBERS = [-3, -2, -1, 1, 2, 3]

class MatrixGameEnv:
    def __init__(self):
        self.allowed_numbers = ALLOWED_NUMBERS
        self.reset()
        
    def reset(self):
        self.board = [[None for _ in range(4)] for _ in range(4)]
        cells_to_fill = 2
        filled_count = 0
        while filled_count < cells_to_fill:
            r = random.randint(0, 3)
            c = random.randint(0, 3)
            if self.board[r][c] is None:
                self.board[r][c] = random.choice(self.allowed_numbers)
                filled_count += 1
        self.history = []
        return self.get_state()
        
    def get_state(self):
        return [list(row) for row in self.board]

    def extract_features(self, matrix, action_val=0):
        num_empty = sum(1 for row in matrix for val in row if val is None)
        return {
            "det": abs(safe_determinant(matrix)),
            "num_empty": num_empty,
            "rank": safe_rank(matrix),
            "zero_rows": count_zero_rows(matrix),
            "action_value": action_val,
            "bias": 1.0
        }

    def simulate_step(self, board, action_idx):
        if action_idx == "UNDO":
            return board, 0 # Approximation
        temp = [list(row) for row in board]
        r, c, val = self.decode_action(action_idx)
        if temp[r][c] is None:
            temp[r][c] = val
        return temp, val

    def get_valid_actions(self):
        actions = []
        for r in range(4):
            for c in range(4):
                if self.board[r][c] is None:
                    for i in range(len(self.allowed_numbers)):
                        val = self.allowed_numbers[i]
                        test_board = [list(row) for row in self.board]
                        test_board[r][c] = val
                        if not check_rank_deficiency(test_board):
                            actions.append((r * 4 + c) * len(self.allowed_numbers) + i)
        if self.history:
            actions.append("UNDO")
        return actions

    def decode_action(self, action_idx):
        if action_idx == "UNDO":
            return -1, -1, "UNDO"
        num_len = len(self.allowed_numbers)
        cell_idx = int(action_idx) // num_len
        r = cell_idx // 4
        c = cell_idx % 4
        val = self.allowed_numbers[int(action_idx) % num_len]
        return r, c, val

    def is_full(self):
        return all(None not in row for row in self.board)

    def compute_reward(self, prev_matrix, new_matrix, done, singular, invalid):
        r = -0.1
        if invalid:
            return -5
            
        prev_det = abs(safe_determinant(prev_matrix))
        new_det = abs(safe_determinant(new_matrix))

        if new_det > prev_det:
            r += 1
        else:
            r -= 1

        if check_rank_deficiency(new_matrix):
            r -= 5

        if singular:
            return -50

        if done:
            return +50

        return r

    def step(self, action_idx):
        if action_idx == "UNDO":
            if self.history:
                self.board = self.history.pop()
                return self.get_state(), -0.5, False, {"status": "Undo", "error": False}
            return self.get_state(), -5, False, {"error": "Invalid Undo"}

        r, c, val = self.decode_action(action_idx)
        prev_matrix = [list(row) for row in self.board]
        
        if self.board[r][c] is not None:
            reward = self.compute_reward(prev_matrix, prev_matrix, False, False, True)
            return self.get_state(), reward, False, {"error": "Occupied"}
            
        self.history.append([list(row) for row in self.board])
        self.board[r][c] = val
        
        if check_rank_deficiency(self.board):
            self.board = self.history.pop()
            reward = self.compute_reward(prev_matrix, prev_matrix, False, False, True)
            return self.get_state(), reward, False, {"error": "RankDeficiency"}
            
        done = self.is_full()
        singular = is_singular(self.board) if done else False
            
        reward = self.compute_reward(prev_matrix, self.board, done, singular, False)
        info = {"status": "Valid"}
        if done:
            info["end"] = "Singular" if singular else "Regular"
            
        return self.get_state(), reward, done, info
