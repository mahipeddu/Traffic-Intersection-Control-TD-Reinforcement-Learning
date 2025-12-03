import numpy as np
from GymTraffic import GymTrafficEnv

def truncate_state(state, max_queue):
    if isinstance(state, dict):
        return (min(state['q1'], max_queue),
                min(state['q2'], max_queue),
                state['l'],
                state['t'])
    else:
        return (min(state[0], max_queue),
                min(state[1], max_queue),
                state[2],
                state[3])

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

def ValueFunctionSARSA(env, beta=0.99, Nepisodes=1000, alpha=0.1, max_queue=20):
    V = {}
    model = {}
    visits = {}
    rewards = []
    avg_rewards = []

    for episode in range(Nepisodes):
        state, _ = env.reset()
        state = truncate_state(state, max_queue)
        V.setdefault(state, -15.0)
        epsilon = max(0.2 * (1 - episode / 500), 0.05)
        action = choose_action(state, env.action_space.n, V, model, beta, epsilon)

        done = False
        total_reward = 0
        steps = 0

        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = truncate_state(next_state, max_queue)
            done = terminated or truncated

            update_model(model, visits, state, action, next_state, reward, done)
            V.setdefault(next_state, -15.0)
            next_action = choose_action(next_state, env.action_space.n, V, model, beta, epsilon)

            if not done:
                V[state] += alpha * (reward + beta * V[next_state] - V[state])
            else:
                V[state] += alpha * (reward - V[state])

            state = next_state
            action = next_action

            total_reward += reward
            steps += 1

        rewards.append(total_reward)
        avg_rewards.append(total_reward / steps if steps > 0 else 0)
        if (episode+1) % 100 == 0:
            print(f"Episode {episode+1}: Avg reward/timeslot (last 100): {np.mean(avg_rewards[-100:]):.4f}")

    # ---- Save trained greedy policy as .npy ----
    max_l, max_t = 3, 10
    policy = np.zeros((max_queue+1, max_queue+1, max_l+1, max_t+1), dtype=int)
    for q1 in range(max_queue+1):
        for q2 in range(max_queue+1):
            for l in range(max_l+1):
                for t in range(max_t+1):
                    state_tuple = (q1, q2, l, t)
                    q_vals = estimate_q_values(state_tuple, env.action_space.n, V, model, beta)
                    policy[q1, q2, l, t] = int(np.argmax(q_vals))
    np.save('policy3.npy', policy)
    print("Saved policy to policy3.npy")
    return avg_rewards

# --- RUN ---
if __name__ == "__main__":
    env = GymTrafficEnv()
    avg_rewards = ValueFunctionSARSA(env, beta=0.997, Nepisodes=1000, alpha=0.1)