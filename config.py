# simple configuration for the game
ROWS = 21           # must be odd
COLS = 21           # must be odd
CELL_SIZE = 24
SCREEN_W = COLS * CELL_SIZE
SCREEN_H = ROWS * CELL_SIZE
FPS = 30

# Q-Learning hyperparams (default)
ALPHA = 0.7
GAMMA = 0.95
EPSILON = 1.0
EPS_DECAY = 0.995
MIN_EPS = 0.01
