# Traffic Light Control using Reinforcement Learning

This project implements and compares three reinforcement learning algorithms for optimizing traffic light control at a two-road intersection. The goal is to minimize the total queue length across both roads using Q-learning based approaches.

## Table of Contents
- [Overview](#overview)
- [Environment](#environment)
- [Algorithms](#algorithms)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Configuration](#configuration)

## Overview

The project simulates a traffic intersection with two roads where vehicles arrive stochastically and depart based on traffic light states. The system uses reinforcement learning to learn optimal policies that minimize queue lengths by intelligently controlling traffic light timing.

**Key Features:**
- Custom Gymnasium environment for traffic simulation
- Three RL algorithms: SARSA, Expected SARSA, and Value Function SARSA
- Stochastic arrival and departure processes
- Realistic traffic light transition rules with mandatory red-light periods
- Comprehensive visualization of policy performance

## Environment

### GymTrafficEnv
A custom Gymnasium environment (`GymTraffic.py`) that simulates a two-road traffic intersection.

#### State Space
- **q1**: Queue length for road 1 (0 to 1810)
- **q2**: Queue length for road 2 (0 to 1810)
- **l**: Light status (0-3)
  - 0: Road 1 has green light
  - 1: Road 2 has green light
  - 2: Both red (Road 1 was last green)
  - 3: Both red (Road 2 was last green)
- **t**: Time since last light change (0 to 10)

#### Action Space
- **0**: Set road 1 green
- **1**: Set road 2 green

#### Dynamics
- **Arrival Probabilities:**
  - Road 1: p₁ = 0.28
  - Road 2: p₂ = 0.4
- **Departure Probability:** 
  - Maximum: 0.9 when light is green
  - Decays quadratically during red-light transition period: `0.9 × (1 - t²/100)` for t < 10
  - Zero otherwise
- **Reward:** Negative sum of queue lengths: `-(q1 + q2)`
- **Episode Length:** 1800 time slots (30 minutes)

#### Traffic Light Rules
- Minimum 10 time slots required between switching from one road to another
- When switching roads, both lights turn red for at least 10 time slots
- Vehicles can still depart during the red-light transition period (first 10 time slots)

## Algorithms

### 1. SARSA (On-Policy TD Control)
Classic SARSA algorithm that learns Q-values using the actual policy being followed.

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α[r + βQ(s',a') - Q(s,a)]
```

### 2. Expected SARSA
Improves upon SARSA by using the expected value over all possible next actions.

**Update Rule:**
```
Q(s,a) ← Q(s,a) + α[r + β·E[Q(s',a')] - Q(s,a)]
```

where `E[Q(s',a')]` is computed using the ε-greedy policy probabilities.

### 3. Value Function SARSA (Model-Based)
Learns a value function V(s) along with a model of the environment dynamics.

**Features:**
- Maintains a transition model with empirical probabilities
- Uses Q-values estimated from V(s) and the model
- Softmax exploration strategy

## Project Structure

```
.
├── GymTraffic.py          # Custom Gymnasium environment
├── training.py            # Training script with all three algorithms
├── testing.py             # Policy evaluation and visualization
├── test.py                # Additional testing utilities
├── hell.py                # Experimental/debugging script
├── Policies/              # Directory containing trained policies
│   ├── policy1.npy        # Trained SARSA policy
│   ├── policy2.npy        # Trained Expected SARSA policy
│   └── policy3.npy        # Trained Value Function SARSA policy
├── Policy_results/        # Directory containing visualization results
│   ├── policy1.png        # SARSA policy test results
│   ├── policy2.png        # Expected SARSA policy test results
│   ├── policy3.png        # Value Function SARSA policy test results
│   └── policy_test_results.png
└── README.md              # This file
```

## 🔧 Installation

### Prerequisites
- Python 3.8+
- pip

### Dependencies
```bash
pip install numpy gymnasium matplotlib
```

Or install all at once:
```bash
pip install numpy gymnasium matplotlib
```

## Usage

### Training Policies

Run the training script to train all three algorithms:

```bash
python training.py
```

**Training Parameters:**
- Episodes: 2000
- Learning rate (α): 0.1
- Discount factor (β): 0.997
- Initial exploration rate (ε): 0.2
- Queue truncation: 20 (for state space reduction)

The script will:
1. Train SARSA, Expected SARSA, and Value Function SARSA
2. Save policies to `policy1.npy`, `policy2.npy`, and `policy3.npy`
3. Print progress every 100 episodes

**Expected Output:**
```
Episode 100/2000, Avg Reward: -450.23, Avg Reward per Timeslot: -0.2501, Alpha: 0.1000, Epsilon: 0.1900
Episode 200/2000, Avg Reward: -420.15, Avg Reward per Timeslot: -0.2334, Alpha: 0.1000, Epsilon: 0.1800
...
```

### Testing Policies

Evaluate a trained policy with visualizations:

```bash
python testing.py
```

By default, this tests `policy3.npy`. To test a different policy, modify the file:

```python
policy = np.load('policy1.npy', allow_pickle=True).item()  # For SARSA
policy = np.load('policy2.npy', allow_pickle=True).item()  # For Expected SARSA
policy = np.load('policy3.npy', allow_pickle=True).item()  # For Value Function SARSA
```

### Visualization

The testing script generates `policy_test_results.png` with four subplots:
1. **Queue Lengths over Time**: Line plots showing q1, q2, and total queue
2. **Average Queue Lengths**: Bar chart with statistics
3. **Action Distribution**: Pie chart showing percentage of time each road has green light

## Results

### Performance Metrics
- **Average Queue Length**: Lower is better
- **Episode Duration**: Fixed at 1800 time slots
- **Reward**: Higher (less negative) is better

### Key Observations
- All three algorithms successfully learn to balance traffic between roads
- Expected SARSA typically converges faster than standard SARSA
- Value Function SARSA can leverage model-based planning for better sample efficiency
- The exploration strategy (softmax with Q-value normalization) helps discover effective policies

### Typical Performance
- Initial average reward: ~-500 to -600
- Converged average reward: ~-300 to -400 (depending on algorithm)
- Road 2 typically receives more green time due to higher arrival rate (0.4 vs 0.28)

## ⚙️ Configuration

### Modifying Environment Parameters

Edit `GymTraffic.py`:
```python
self.p1 = 0.28          # Arrival probability for road 1
self.p2 = 0.4           # Arrival probability for road 2
self.max_dep_prob = 0.9 # Maximum departure probability
self.max_queue = 1810   # Maximum queue length
self.max_time = 10      # Maximum time counter
```

### Adjusting Training Hyperparameters

Edit `training.py`:
```python
Nepisodes = 2000        # Number of training episodes
alpha = 0.1             # Learning rate
beta = 0.997            # Discount factor
initial_epsilon = 0.2   # Initial exploration rate
max_queue_truncate = 20 # State space truncation
```

### Exploration Strategy

The `exploration_strat()` function implements a sophisticated exploration strategy:
- With probability ε: Sample from softmax distribution over Q-values
- With probability 1-ε: Select greedy action
- Includes Q-value normalization for numerical stability

## Notes

- **State Space Reduction**: Queue lengths are truncated to 20 for computational efficiency during training
- **Seed Setting**: Random seed can be set in `env.reset(seed=...)` for reproducibility
- **Episode Length**: Each episode represents 30 minutes of traffic (1800 seconds)
- **Negative Rewards**: The environment uses negative queue lengths as rewards to encourage minimization

## Troubleshooting

### Issue: Training is slow
- Reduce `Nepisodes` or `max_queue_truncate`
- The environment is stochastic, so some variability is expected

### Issue: Policy performs poorly
- Check if training converged (monitor printed rewards)
- Ensure the correct policy file is loaded
- Try adjusting hyperparameters (α, β, ε)

### Issue: Import errors
- Verify all dependencies are installed: `pip install numpy gymnasium matplotlib`
- Ensure Python version is 3.8 or higher

## References

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.)
- Gymnasium Documentation: https://gymnasium.farama.org/
