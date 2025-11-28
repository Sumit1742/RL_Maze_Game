import numpy as np
import random
import pickle

class QLearningAgent:
    def __init__(self, env, alpha=0.7, gamma=0.95, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        self.env = env
        self.n_states = env.rows * env.cols
        self.n_actions = 4  # up, down, left, right
        self.Q = np.zeros((self.n_states, self.n_actions))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def step_env(self, state, action):
        r, c = self.env.from_state(state)
        if action == 0: nr, nc = r-1, c
        elif action == 1: nr, nc = r+1, c
        elif action == 2: nr, nc = r, c-1
        else: nr, nc = r, c+1

        # invalid -> stay, -5
        if not self.env.is_free(nr, nc):
            return state, -5, False

        new_state = self.env.to_state(nr, nc)
        if (nr, nc) == self.env.goal:
            return new_state, 50, True
        return new_state, -1, False

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions-1)
        return int(np.argmax(self.Q[state]))

    def train(self, episodes=2000, max_steps=500, progress_callback=None):
        # progress_callback(ep, total_episodes, steps, total_reward, epsilon)
        for ep in range(1, episodes+1):
            state = self.env.to_state(*self.env.start)
            done = False
            steps = 0
            total_reward = 0
            while not done and steps < max_steps:
                action = self.choose_action(state)
                new_state, reward, done = self.step_env(state, action)
                self.Q[state, action] += self.alpha * (reward + self.gamma * np.max(self.Q[new_state]) - self.Q[state, action])
                state = new_state
                total_reward += reward
                steps += 1
            # decay
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            if progress_callback:
                progress_callback(ep, episodes, steps, total_reward, self.epsilon)

    def get_policy_path(self, max_steps=1000):
        path = []
        state = self.env.to_state(*self.env.start)
        visited = set()
        for _ in range(max_steps):
            path.append(self.env.from_state(state))
            action = int(np.argmax(self.Q[state]))
            new_state, reward, done = self.step_env(state, action)
            if new_state == state: break
            state = new_state
            if done:
                path.append(self.env.from_state(state)); break
            if state in visited: break
            visited.add(state)
        return path

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.Q, f)

    def load(self, path):
        with open(path, 'rb') as f:
            self.Q = pickle.load(f)
