import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from GymTraffic import GymTrafficEnv

def TestPolicy(env, policy):
    state, _ = env.reset()
    
    # Lists to track the history
    q1_history = []
    q2_history = []
    actions_history = []
    time_steps = []
    
    # Max queue truncation value (same as used in training)
    max_queue_truncate = 20
    
    # Simulate one episode
    step = 0
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        # Convertingg to tuple format used in policy
        q1 = min(state['q1'], max_queue_truncate)
        q2 = min(state['q2'], max_queue_truncate)
        state_tuple = (q1, q2, state['l'], state['t'])
        
        action = policy.get(state_tuple, 0)  # Default to action 0 if state not in policy
        
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        # Record state and action
        q1_history.append(state['q1'])
        q2_history.append(state['q2'])
        actions_history.append(action)
        time_steps.append(step)
        
        state = next_state
        step += 1
    
    # Calculate statistics
    total_queue_sum = np.array(q1_history) + np.array(q2_history)
    avg_queue_sum = np.mean(total_queue_sum)
    
    action_counts = np.bincount(actions_history, minlength=2)
    action_percentages = action_counts / len(actions_history) * 100
    
    fig = plt.figure(figsize=(16, 12))
    
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(time_steps, q1_history, 'b-', label='Queue 1')
    ax1.plot(time_steps, q2_history, 'r-', label='Queue 2')
    ax1.plot(time_steps, total_queue_sum, 'g--', label='Total Queue')
    ax1.set_xlabel('Time Slots')
    ax1.set_ylabel('Queue Length')
    ax1.set_title('Queue Lengths over Time')
    ax1.legend()
    ax1.grid(True)
    
    
    ax3 = fig.add_subplot(2, 2, 2)
    avg_data = [np.mean(q1_history), np.mean(q2_history), avg_queue_sum]
    labels = ['Avg Queue 1', 'Avg Queue 2', 'Avg Total Queue']
    bars = ax3.bar(labels, avg_data, color=['blue', 'red', 'green'])
    ax3.set_ylabel('Queue Length')
    ax3.set_title(f'Average Queue Lengths\nEpisode Duration: {step} time slots')
    
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}', ha='center', va='bottom')
    
    ax4 = fig.add_subplot(2, 2, 3)
    ax4.pie(action_counts, labels=['Road 1 Green', 'Road 2 Green'], 
            autopct='%1.1f%%', colors=['lightblue', 'lightcoral'],
            explode=(0.05, 0.05), shadow=True)
    ax4.set_title('Action Distribution')
    
    plt.tight_layout()
    plt.savefig('policy_test_results.png')
    plt.show()


env = GymTrafficEnv()
policy = np.load('policy3.npy', allow_pickle=True).item() 
TestPolicy(env, policy)
env.close()
