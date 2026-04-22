import json
from environment import MatrixGameEnv
from agents import QLearningAgent, HeuristicAgent

def train(episodes=5000):
    env = MatrixGameEnv()
    
    action_space_size = 96
    rl_agent = QLearningAgent(action_space_size, env)
    heuristic_agent = HeuristicAgent(env)
    
    win_count = 0
    loss_count = 0
    
    for e in range(episodes):
        state = env.reset()
        done = False
        
        loop_guard = 0
        while not done:
            loop_guard += 1
            if loop_guard > 500:
                break
                
            valid_actions = env.get_valid_actions()
            if not valid_actions:
                break
            
            action = rl_agent.get_action(state, valid_actions)
            next_state, reward, done, info = env.step(action)
            
            if done:
                rl_agent.learn(state, action, reward, next_state, done, [])
                if info.get('end') == 'Regular':
                    win_count += 1
                else:
                    loss_count += 1
                break
                
            if info.get('error'):
                rl_agent.learn(state, action, reward, state, False, env.get_valid_actions())
                continue
                
            h_valid = env.get_valid_actions()
            if not h_valid:
                break
                
            h_done_turn = False
            while not h_done_turn:
                h_action = heuristic_agent.get_action(h_valid)
                next_state2, h_reward, done2, h_info = env.step(h_action)
                
                if h_info.get('error'):
                    if h_action in h_valid:
                        h_valid.remove(h_action)
                    if not h_valid:
                        h_done_turn = True
                else:
                    h_done_turn = True
            
            if done2:
                final_reward = h_reward 
                rl_agent.learn(state, action, final_reward, next_state2, True, [])
                if h_info.get('end') == 'Regular':
                    win_count += 1
                else:
                    loss_count += 1
                break
            else:
                rl_agent.learn(state, action, reward, next_state2, False, env.get_valid_actions())
                state = next_state2
                
        rl_agent.decay_epsilon()
        
        if (e + 1) % 500 == 0:
            print(f"Episode {e + 1}/{episodes} - Epsilon: {rl_agent.epsilon:.3f} - Wins (Regular): {win_count} - Losses (Singular): {loss_count}")
            # Optional: Print weights for monitoring
            print(f"Current Weights: {rl_agent.weights}")
    
    with open('weights.json', 'w') as f:
        json.dump(rl_agent.weights, f)
    print("Training complete! Linear weights saved to weights.json")

if __name__ == "__main__":
    train(5000)
