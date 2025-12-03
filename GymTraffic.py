import numpy as np
import gymnasium as gym
from gymnasium.spaces import Discrete, Box, Dict

class GymTrafficEnv(gym.Env):
    def __init__(self):
        
        self.p1 = 0.28  # Arrival probability for road 1
        self.p2 = 0.4   # Arrival probability for road 2
        self.max_dep_prob = 0.9  # Maximum departure probability
        self.max_queue = 1810  # Maximum queue length
        self.max_time = 10     # Maximum time counter
        self.max_episode_length = 1800  # Truncate episodes after 1800 time slots (30 minutes)

        # Action space: 0 (set road 1 green) or 1 (set road 2 green)
        self.action_space = Discrete(2)
        
        # Observation space
        self.observation_space = Dict({
            'q1': Box(low=0, high=self.max_queue, shape=(), dtype=np.int32),  # Queue length road 1
            'q2': Box(low=0, high=self.max_queue, shape=(), dtype=np.int32),  # Queue length road 2
            'l': Discrete(4),  # Light status: 0,1,2,3
            't': Box(low=0, high=self.max_time, shape=(), dtype=np.int32)  # Time since last light change
        })
        
        self.reset()
        
    def departure_prob(self, road, l, t):
        
        if road == 1:  # Road 1
            if l == 0:  # Road 1 has green light
                return self.max_dep_prob
            elif l == 2 and t < 10:  # Road 1 recently turned red
                return self.max_dep_prob * (1 - (t**2)/100)
            else:
                return 0.0
        else:
            if l == 1:  # Road 2 has green light
                return self.max_dep_prob
            elif l == 3 and t < 10:  # Road 2 recently turned red
                return self.max_dep_prob * (1 - (t**2)/100)
            else:
                return 0.0
        
    def step(self, action):
        # Store current state
        q1, q2, l, t = self.state['q1'], self.state['q2'], self.state['l'], self.state['t']
        
        # Increment episode step counter
        self.current_step += 1
        
        # 1. Update light status (l) and timer (t) based on action
        new_l, new_t = l, t
        
        if action == 0:  # Try to set Road 1 green
            if l == 0:  # Road 1 already green
                new_t = t + 1
            elif l == 2:  # Both red, Road 1 was last green
                new_l, new_t = 0, 0  # Road 1 can turn green again
            elif l == 3 and t >= 10:  # Both red, Road 2 was last green, enough time passed
                new_l, new_t = 0, 0  # Road 1 can turn green
            else:
                new_t = t + 1
        else:  # action == 1, Try to set Road 2 green
            if l == 1:  # Road 2 already green
                new_t = t + 1
            elif l == 3:  # Both red, Road 2 was last green
                new_l, new_t = 1, 0  # Road 2 can turn green again
            elif l == 2 and t >= 10:  # Both red, Road 1 was last green, enough time passed
                new_l, new_t = 1, 0  # Road 2 can turn green
            else:  # Action not allowed
                new_t = t + 1
                
        if l == 0 and action == 1 and new_l == l:  # Trying to switch from Road 1 to Road 2
            new_l, new_t = 2, 0  # Both red, Road 1 was last green
        elif l == 1 and action == 0 and new_l == l:  # Trying to switch from Road 2 to Road 1
            new_l, new_t = 3, 0  # Both red, Road 2 was last green
            
        # Calculate departure probabilities
        pd1 = self.departure_prob(1, l, t)
        pd2 = self.departure_prob(2, l, t)
        
        # Road 1 queue update
        arrival1 = 1 if np.random.random() < self.p1 else 0
        departure1 = 1 if q1 > 0 and np.random.random() < pd1 else 0
        new_q1 = max(0, min(q1 + arrival1 - departure1, self.max_queue))
        
        # Road 2 queue update
        arrival2 = 1 if np.random.random() < self.p2 else 0
        departure2 = 1 if q2 > 0 and np.random.random() < pd2 else 0
        new_q2 = max(0, min(q2 + arrival2 - departure2, self.max_queue))
        
        #Calculate reward as negative of total queue length
        reward = -(new_q1 + new_q2)
        
        self.state = {
            'q1': new_q1,
            'q2': new_q2,
            'l': new_l,
            't': new_t
        }
        
        # truncation step 
        terminated = False
        truncated = self.current_step >= self.max_episode_length
        
        info = {
            'arrivals': (arrival1, arrival2),
            'departures': (departure1, departure2)
        }
        
        return self.state, reward, terminated, truncated, info
    
    def reset(self, seed=None, options=None):
        
        if seed is not None:
            np.random.seed(seed)  #used same seed to test initially and to debug 
            
        self.state = {
            'q1': np.random.randint(0, 11),  # Random queue length between 0-10
            'q2': np.random.randint(0, 11),  # Random queue length between 0-10
            'l': 0,  # Road 1 has green light initially
            't': 0
        }
        
        self.current_step = 0
        
        info = {}
        return self.state, info
    
    def render(self):
        # Used for graphics. NOT NEEDED FOR THIS ASSIGNMENT.
        pass
    
