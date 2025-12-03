import numpy as np
import gymnasium as gym
from GymTraffic import GymTrafficEnv
import matplotlib.pyplot as plt


def truncate_state(state, max_queue):
    # Truncate queue lengths to max_queue
    if isinstance(state, dict):
        q1 = min(state['q1'], max_queue)
        q2 = min(state['q2'], max_queue)
        return (q1, q2, state['l'], state['t'])
    else:
        return (min(state[0], max_queue),
                min(state[1], max_queue),
                state[2],
                state[3])


def exploration_strat(Q, state_tuple, num_actions, epsilon, nu=10e-6):
    if np.random.random() < epsilon:
        sum_q = nu 
        
        for a in range(num_actions):
            sum_q += abs(Q[(state_tuple, a)])
        
        q_bar = {}
        for a in range(num_actions):
            q_bar[a] = Q[(state_tuple, a)] / (nu + sum_q)
        
        exp_sum = 0
        for a in range(num_actions):
            exp_sum += np.exp(q_bar[a])
        
        # Calculate the probability for each action
        probs = []
        for a in range(num_actions):
            prob = np.exp(q_bar[a]) / exp_sum
            probs.append(prob)
        
        action = np.random.choice(range(num_actions), p=probs)
    else:
        q_values = [Q[(state_tuple, a)] for a in range(num_actions)]
        action = np.argmax(q_values)
    
    return action


def SARSA(env, beta, Nepisodes, initial_alpha=0.1, initial_epsilon=0.2):
    Q = {} #dict of state-action pairs
    x = 1e-6 # avoiding division by zero
    
    max_queue_truncate = 20 #truncate queue lengths to 20 if greater
    
    episode_rewards = []
    episode_lengths = []
    avg_rewards_per_timeslot = []
    
    for episode in range(Nepisodes):
        # decay lr and er 
        alpha = initial_alpha     #decaying lr was giving worse results so kept it constant
        epsilon = initial_epsilon * (1 - episode / Nepisodes)
        
        # resetting the episode 
        state, _ = env.reset()
        
        # converting state dict to hashable tuple for dictionary key, truncating queue lengths
        state_tuple = truncate_state(state, max_queue_truncate)
        
        for a in range(env.action_space.n):
            if (state_tuple, a) not in Q:
                Q[(state_tuple, a)] = 0.0
     
        action = exploration_strat(Q, state_tuple, env.action_space.n, epsilon, x)
        
        total_reward = 0
        time_steps = 0
        
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            time_steps += 1
            next_state_tuple = truncate_state(next_state, max_queue_truncate)
            
            for a in range(env.action_space.n):
                if (next_state_tuple, a) not in Q:
                    Q[(next_state_tuple, a)] = 0.0
            
            next_action = exploration_strat(Q, next_state_tuple, env.action_space.n, epsilon, x)
            
            target = reward + beta * Q[(next_state_tuple, next_action)]
            Q[(state_tuple, action)] += alpha * (target - Q[(state_tuple, action)])
            
            state_tuple = next_state_tuple
            action = next_action
            
            total_reward += reward
        
        episode_rewards.append(total_reward)
        episode_lengths.append(time_steps)
        avg_reward_per_timeslot = total_reward / time_steps if time_steps > 0 else 0
        avg_rewards_per_timeslot.append(avg_reward_per_timeslot)
        
        if (episode + 1) % 100 == 0:
            avg_reward = sum(episode_rewards[-100:]) / 100
            avg_reward_ts = sum(avg_rewards_per_timeslot[-100:]) / 100
            print(f"Episode {episode+1}/{Nepisodes}, Avg Reward: {avg_reward:.2f}, " +
                  f"Avg Reward per Timeslot: {avg_reward_ts:.4f}, Alpha: {alpha:.4f}, Epsilon: {epsilon:.4f}")

    policy = {}
    for state_tuple, a in Q:
        if state_tuple not in policy:
            
            policy[state_tuple] = 0
            max_q = Q[(state_tuple, 0)]
            
            for action in range(1, env.action_space.n):
                if Q[(state_tuple, action)] > max_q:
                    max_q = Q[(state_tuple, action)]
                    policy[state_tuple] = action
    
    return policy


def ExpectedSARSA(env, beta, Nepisodes, initial_alpha=0.1, initial_epsilon=0.2):
    Q = {} # dict of state-action pairs
    x = 1e-6 # avoiding division by zero
    
    max_queue_truncate = 20 # truncate queue lengths to 20 if greater
    
    episode_rewards = []
    episode_lengths = []
    avg_rewards_per_timeslot = []
    
    for episode in range(Nepisodes):
        # decay lr and er 
        alpha = initial_alpha      #decaying lr was giving worse results so kept it constant
        epsilon = initial_epsilon * (1 - episode / Nepisodes)
        
        # resetting the episode 
        state, _ = env.reset()
        
        # converting state dict to hashable tuple for dictionary key, truncating queue lengths
        state_tuple = truncate_state(state, max_queue_truncate)
        
        for a in range(env.action_space.n):
            if (state_tuple, a) not in Q:
                Q[(state_tuple, a)] = 0.0
        
        action = exploration_strat(Q, state_tuple, env.action_space.n, epsilon, x)
        
        total_reward = 0
        time_steps = 0
        
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            
            next_state, reward, terminated, truncated, _ = env.step(action)
            time_steps += 1
            next_state_tuple = truncate_state(next_state, max_queue_truncate)
            
            for a in range(env.action_space.n):
                if (next_state_tuple, a) not in Q:
                    Q[(next_state_tuple, a)] = 0.0
            
            # according to the epsilon-greedy policy
            expected_value = 0
            q_values = [Q[(next_state_tuple, a)] for a in range(env.action_space.n)]
            best_action = np.argmax(q_values)
            
            # Calculate policy probabilities for epsilon-greedy
            for a in range(env.action_space.n):
                #  probability for best action, epsilon/ |A| for all other actions
                if a == best_action:
                    prob = (1 - epsilon) + epsilon / env.action_space.n
                else:
                    prob = epsilon / env.action_space.n
                
                expected_value += prob * Q[(next_state_tuple, a)]
            
            # Update Q-value using Expected SARSA formula
            target = reward + beta * expected_value
            Q[(state_tuple, action)] += alpha * (target - Q[(state_tuple, action)])
            
            action = exploration_strat(Q, next_state_tuple, env.action_space.n, epsilon, x)
            
            state_tuple = next_state_tuple
            
            total_reward += reward
        
        episode_rewards.append(total_reward)
        episode_lengths.append(time_steps)
        avg_reward_per_timeslot = total_reward / time_steps if time_steps > 0 else 0
        avg_rewards_per_timeslot.append(avg_reward_per_timeslot)
        
        if (episode + 1) % 100 == 0:
            avg_reward = sum(episode_rewards[-100:]) / 100
            avg_reward_ts = sum(avg_rewards_per_timeslot[-100:]) / 100
            print(f"Episode {episode+1}/{Nepisodes}, Avg Reward: {avg_reward:.2f}, " +
                  f"Avg Reward per Timeslot: {avg_reward_ts:.4f}, Alpha: {alpha:.4f}, Epsilon: {epsilon:.4f}")

    policy = {}
    for state_tuple, a in Q:
        if state_tuple not in policy:
            
            policy[state_tuple] = 0
            max_q = Q[(state_tuple, 0)]
            
            for action in range(1, env.action_space.n):
                if Q[(state_tuple, action)] > max_q:
                    max_q = Q[(state_tuple, action)]
                    policy[state_tuple] = action
    
    return policy


def estimate_q_values(state, n_actions, V, model, beta):
    q_values = np.zeros(n_actions)
    for a in range(n_actions):
        if (state, a) in model:
            for next_state, reward, done, prob in model[(state, a)]:
                q_values[a] += prob * (reward + beta * V.get(next_state, -15))
    return q_values


def softmax(q_values):
    q = np.array(q_values)
    q = q - np.max(q)  # for numerical stability
    e = np.exp(q)
    return e / np.sum(e)


def choose_action(state, n_actions, V, model, beta, epsilon):
    if np.random.rand() < epsilon:
        q_vals = estimate_q_values(state, n_actions, V, model, beta)
        probs = softmax(q_vals)
        return np.random.choice(np.arange(n_actions), p=probs)
    else:
        q_vals = estimate_q_values(state, n_actions, V, model, beta)
        return np.argmax(q_vals)


def update_model(model, visits, state, action, next_state, reward, done):
    key = (state, action)
    if key not in model:
        model[key] = []
        visits[key] = 0
    visits[key] += 1

    for i, (s, r, d, _) in enumerate(model[key]):
        if s == next_state and r == reward and d == done:
            break
    else:
        model[key].append((next_state, reward, done, 0.0))

    counts = {}
    for s, r, d, _ in model[key]:
        counts[(s, r, d)] = counts.get((s, r, d), 0) + 1

    total = visits[key]
    model[key] = [(s, r, d, counts[(s, r, d)]/total) for (s, r, d, _) in model[key]]


def ValueFunctionSARSA(env, beta=0.99, Nepisodes=1000, alpha=0.1):
    V = {}
    model = {}
    visits = {}
    rewards = []
    avg_rewards = []
    max_queue_truncate = 20
    
    for episode in range(Nepisodes):
        state, _ = env.reset()
        state_tuple = truncate_state(state, max_queue_truncate)
        V.setdefault(state_tuple, -15.0)
        epsilon = max(0.2 * (1 - episode / Nepisodes), 0.05)
        action = choose_action(state_tuple, env.action_space.n, V, model, beta, epsilon)

        done = False
        total_reward = 0
        steps = 0

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state_tuple = truncate_state(next_state, max_queue_truncate)
            done = terminated or truncated

            update_model(model, visits, state_tuple, action, next_state_tuple, reward, done)
            V.setdefault(next_state_tuple, -15.0)
            next_action = choose_action(next_state_tuple, env.action_space.n, V, model, beta, epsilon)

            if not done:
                V[state_tuple] += alpha * (reward + beta * V[next_state_tuple] - V[state_tuple])
            else:
                V[state_tuple] += alpha * (reward - V[state_tuple])

            state_tuple = next_state_tuple
            action = next_action

            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        avg_reward_per_timeslot = total_reward / steps if steps > 0 else 0
        avg_rewards.append(avg_reward_per_timeslot)
        
        if (episode+1) % 100 == 0:
            avg_reward = sum(rewards[-100:]) / 100
            avg_reward_ts = sum(avg_rewards[-100:]) / 100
            print(f"Episode {episode+1}/{Nepisodes}, Avg Reward: {avg_reward:.2f}, " +
                  f"Avg Reward per Timeslot: {avg_reward_ts:.4f}, Epsilon: {epsilon:.4f}")

    # Convert the value function to a policy dictionary
    policy = {}
    for state_tuple in V:
        q_vals = estimate_q_values(state_tuple, env.action_space.n, V, model, beta)
        policy[state_tuple] = int(np.argmax(q_vals))
    
    return policy


env = GymTrafficEnv()
    
Nepisodes = 2000
alpha = 0.1
beta = 0.997        

policy1 = SARSA(env, beta, Nepisodes, alpha)
policy2 = ExpectedSARSA(env, beta, Nepisodes, alpha)
policy3 = ValueFunctionSARSA(env, beta, Nepisodes, alpha)

np.save('policy1.npy', policy1)
np.save('policy2.npy', policy2)
np.save('policy3.npy', policy3)
env.close()