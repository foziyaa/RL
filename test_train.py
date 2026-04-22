import traceback
import sys

def debug_run():
    from environment import MatrixGameEnv
    from agents import QLearningAgent, HeuristicAgent

    env = MatrixGameEnv()
    rl_agent = QLearningAgent(96)
    heuristic_agent = HeuristicAgent(env)
    
    print("starting debug run")
    state = env.reset()
    done = False
    
    steps = 0
    try:
        while not done:
            steps += 1
            if steps > 100:
                print("Stuck!")
                break
                
            valid_actions = env.get_valid_actions()
            action = rl_agent.get_action(state, valid_actions)
            r, c, v = env.decode_action(action)
            print(f"RL Agent plays {v} at ({r}, {c})")
            next_state, reward, done, info = env.step(action)
            print("RL result:", reward, done, info)
            
            if info.get('error'):
                print("RL Error:", info)
                continue
                
            if done:
                print("Done on RL turn!")
                break
                
            h_valid = env.get_valid_actions()
            h_action = heuristic_agent.get_action(h_valid)
            hr, hc, hv = env.decode_action(h_action)
            print(f"Heuristic Agent plays {hv} at ({hr}, {hc})")
            next_state2, h_reward, done2, h_info = env.step(h_action)
            print("Heuristic result:", h_reward, done2, h_info)
            
            state = next_state2
            if done2:
                print("Done on Heuristic turn!")
                break
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    debug_run()
