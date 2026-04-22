import json
import random
import time
from environment import MatrixGameEnv
from agents import QLearningAgent, HeuristicAgent
from gui import GUI

def smart_sleep(gui, seconds):
    """Sleeps but remains responsive to the Cancel button and window close events."""
    end_time = time.time() + seconds
    while time.time() < end_time:
        if not gui.is_running: return False
        gui.root.update()
        if gui.cancel_var.get():
            return False
        time.sleep(0.05)
    return True

def run_game_loop(gui, rl_agent, heuristic_agent):
    while gui.is_running:
        mode = gui.get_game_mode()
        if mode == "QUIT" or not gui.is_running:
            break
            
        env = MatrixGameEnv()
        
        if mode == "RL_VS_HEU":
            p1, p2 = "RL", "HEU"
        elif mode == "HUM_VS_RL":
            p1, p2 = "HUM", "RL"
        elif mode == "HUM_VS_HEU":
            p1, p2 = "HUM", "HEU"
        else: # RL_VS_HUM
            p1, p2 = "RL", "HUM"

        state = env.reset()
        done = False
        
        status = "Game Started!"
        gui.draw_board(env, status, show_panel=(p1 == "HUM"))
        if not smart_sleep(gui, 1.0): continue
        
        turn = 1
        
        while not done and not gui.cancel_var.get() and gui.is_running:
            current_player = p1 if turn == 1 else p2
            
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
                
            if current_player == "RL":
                status = "RL Agent is thinking..."
                gui.draw_board(env, status, show_panel=False)
                if not smart_sleep(gui, 0.5): break
                
                action = rl_agent.get_action(state, valid_actions)
                r, c, v = env.decode_action(action)
                next_state, reward, done, info = env.step(action)
                
                if info.get('error'):
                    status = f"RL Agent invalid move: {info['error']}."
                    gui.draw_board(env, status, show_panel=False)
                    if not smart_sleep(gui, 0.8): break
                    continue
                    
                status = f"RL Agent placed {v}."
                
            elif current_player == "HEU":
                status = "Heuristic Agent is thinking..."
                gui.draw_board(env, status, show_panel=False)
                if not smart_sleep(gui, 0.5): break
                
                action = heuristic_agent.get_action(valid_actions)
                r, c, v = env.decode_action(action)
                next_state, reward, done, info = env.step(action)
                
                if info.get('error'):
                    status = f"Heuristic Agent invalid move: {info['error']}."
                    gui.draw_board(env, status, show_panel=False)
                    if not smart_sleep(gui, 0.8): break
                    continue
                    
                status = f"Heuristic Agent placed {v}."
                
            elif current_player == "HUM":
                status = "Your Turn! Select a number and click a cell."
                gui.draw_board(env, status, show_panel=True)
                
                human_valid = False
                while not human_valid and not gui.cancel_var.get() and gui.is_running:
                    move = gui.get_human_move()
                    if move == "QUIT" or gui.cancel_var.get() or not gui.is_running:
                        break
                        
                    hr, hc, hv = move
                    num_idx = env.allowed_numbers.index(hv)
                    cell_idx = hr * 4 + hc
                    h_action = cell_idx * len(env.allowed_numbers) + num_idx
                    
                    if h_action not in valid_actions:
                        status = "Invalid move (rank deficiency). Try again!"
                        gui.draw_board(env, status, show_panel=True)
                        continue
                        
                    next_state, reward, h_done, info = env.step(h_action)
                    
                    if info.get('error'):
                        status = f"Invalid move: {info['error']}. Try again!"
                        gui.draw_board(env, status, show_panel=True)
                    else:
                        human_valid = True
                        done = h_done
                        status = f"You placed {hv}."
            
            if gui.cancel_var.get() or not gui.is_running:
                break
                
            # After move
            state = next_state
            gui.draw_board(env, status, show_panel=False)
            if not smart_sleep(gui, 0.8): break
            
            if done:
                if info.get('end') == 'Singular':
                    winner = p2 if p1 == "RL" else p1
                    status = f"Game Over. Matrix is Singular. {winner} WON!"
                else:
                    winner = p1 if p1 == "RL" else p2
                    status = f"Game Over. Matrix is Regular. {winner} WON!"
                gui.draw_board(env, status, show_panel=False)
                break
                
            turn = 2 if turn == 1 else 1
            
        if done and gui.is_running and not gui.cancel_var.get():
            gui.draw_board(env, status + " (Click < Menu to return)", show_panel=False)
            while not gui.cancel_var.get() and gui.is_running:
                gui.root.update()
                time.sleep(0.1)

def play():
    gui = GUI()
    env = MatrixGameEnv()
    
    action_space_size = 96
    rl_agent = QLearningAgent(action_space_size, env, epsilon=0.0)
    try:
        with open('weights.json', 'r') as f:
            rl_agent.weights = json.load(f)
        print("Loaded trained Approximate Q-Learning weights.")
    except Exception:
        print("No weights found, RL agent will play randomly.")

    heuristic_agent = HeuristicAgent(env)
    run_game_loop(gui, rl_agent, heuristic_agent)

if __name__ == "__main__":
    play()
