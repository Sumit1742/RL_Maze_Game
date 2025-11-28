import numpy as np

class QLearningAgent:
    def __init__(self, rows, cols, actions=4, lr=0.1, discount=0.99, epsilon=1.0):
        self.q_table = np.zeros((rows, cols, actions))
        self.lr = lr
        self.discount = discount
        self.epsilon = epsilon
        self.actions = actions

    def choose_action(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.actions)
        x, y = state
        return np.argmax(self.q_table[x][y])

    def update(self, state, action, reward, next_state):
        x, y = state
        nx, ny = next_state

        predict = self.q_table[x][y][action]
        target = reward + self.discount * np.max(self.q_table[nx][ny])

        self.q_table[x][y][action] += self.lr * (target - predict)
