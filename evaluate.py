import json
from environment import MatrixGameEnv
from agents import QLearningAgent, HeuristicAgent

def evaluate(num_games=1000):
    env = MatrixGameEnv()
    
    # Load Q-table
    action_space_size = 96
    rl_agent = QLearningAgent(action_space_size, epsilon=0.0) # Greedy only
    try:
        with open('q_table.json', 'r') as f:
            q_table = json.load(f)
            rl_agent.q_table = {k: {int(a): v for a,v in val.items()} for k, val in q_table.items()}
    except Exception as e:
        print("Could not load q_table.json for evaluation.")
        return

    heuristic_agent = HeuristicAgent(env)
    
    rl_wins = 0
    heuristic_wins = 0
    total_moves = 0
    invalid_moves_penalties = 0

    print(f"Starting evaluation over {num_games} games...")
    
    for i in range(num_games):
        state = env.reset()
        done = False
        moves_in_game = 0
        
        while not done:
            # RL Turn
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
                
            action = rl_agent.get_action(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            moves_in_game += 1
            
            if info.get('error'):
                invalid_moves_penalties += 1
                continue
                
            if done:
                if info.get('end') == 'Singular':
                    heuristic_wins += 1 # RL Lost
                else:
                    rl_wins += 1 # RL Won
                break
                
            # Heuristic Turn
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
                
            h_action = heuristic_agent.get_action(valid_actions)
            next_state, h_reward, done, info = env.step(h_action)
            state = next_state
            moves_in_game += 1
            
            if info.get('error'):
                continue
                
            if done:
                if info.get('end') == 'Singular':
                    heuristic_wins += 1
                else:
                    rl_wins += 1
                break
                
        total_moves += moves_in_game

    win_rate = (rl_wins / num_games) * 100
    avg_length = total_moves / num_games
    print("\n--- Evaluation Metrics ---")
    print(f"Total Games Played: {num_games}")
    print(f"RL Agent Win Rate:  {win_rate:.2f}% ({rl_wins} wins)")
    print(f"Heuristic Win Rate: {100 - win_rate:.2f}% ({heuristic_wins} wins)")
    print(f"Average Game Length:{avg_length:.2f} moves")
    print(f"Total Invalid Moves:{invalid_moves_penalties} (RL agent attempted rank deficiency)")

if __name__ == "__main__":
    evaluate()
