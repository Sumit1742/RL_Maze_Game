import random

class Maze:
    """
    Perfect maze via recursive backtracker (odd dims).
    0 = free, 1 = wall. start=(1,1), goal=(rows-2, cols-2)
    """

    def __init__(self, rows=21, cols=21, seed=None):
        assert rows % 2 == 1 and cols % 2 == 1, "rows and cols should be odd"
        self.rows, self.cols = rows, cols
        self.seed = seed
        if seed is not None:
            random.seed(seed)
        self.grid = [[1 for _ in range(cols)] for _ in range(rows)]
        self.start = (1, 1)
        self.goal = (rows - 2, cols - 2)
        self._generate()

    def _generate(self):
        stack = [self.start]
        self.grid[self.start[0]][self.start[1]] = 0
        while stack:
            r, c = stack[-1]
            neighbours = []
            for dr, dc in ((-2,0),(2,0),(0,-2),(0,2)):
                nr, nc = r+dr, c+dc
                if 0 < nr < self.rows-1 and 0 < nc < self.cols-1 and self.grid[nr][nc] == 1:
                    neighbours.append((nr, nc))
            if neighbours:
                nr, nc = random.choice(neighbours)
                wall_r, wall_c = (r + nr)//2, (c + nc)//2
                self.grid[wall_r][wall_c] = 0
                self.grid[nr][nc] = 0
                stack.append((nr, nc))
            else:
                stack.pop()
        # ensure start & goal are free
        sr, sc = self.start; gr, gc = self.goal
        self.grid[sr][sc] = 0; self.grid[gr][gc] = 0

    def is_free(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols and self.grid[r][c] == 0

    def to_state(self, r, c):
        return r * self.cols + c

    def from_state(self, s):
        return divmod(s, self.cols)

    def neighbors(self, r, c):
        out = []
        for dr, dc, a in [(-1,0,0),(1,0,1),(0,-1,2),(0,1,3)]:
            nr, nc = r+dr, c+dc
            if self.is_free(nr, nc):
                out.append(((nr, nc), a))
        return out
