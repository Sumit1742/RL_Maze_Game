import pygame

WHITE = (245,245,245)
BLACK = (20,20,20)
GREY  = (180,180,180)
BLUE  = (66,135,245)
GREEN = (50,200,50)
RED   = (200,50,50)
YELLOW= (240,220,100)

FONT_NAME = None

def draw_grid(screen, maze, cell_size):
    rows, cols = maze.rows, maze.cols
    for r in range(rows):
        for c in range(cols):
            rect = pygame.Rect(c*cell_size, r*cell_size, cell_size, cell_size)
            color = BLACK if maze.grid[r][c] == 1 else WHITE
            pygame.draw.rect(screen, color, rect)
            pygame.draw.rect(screen, GREY, rect, 1)

def draw_start_goal(screen, maze, cell_size):
    sr, sc = maze.start; gr, gc = maze.goal
    pygame.draw.rect(screen, BLUE, pygame.Rect(sc*cell_size, sr*cell_size, cell_size, cell_size))
    pygame.draw.rect(screen, GREEN, pygame.Rect(gc*cell_size, gr*cell_size, cell_size, cell_size))

def draw_path(screen, path, cell_size):
    if not path: return
    for (r,c) in path:
        rect = pygame.Rect(c*cell_size + cell_size//4, r*cell_size + cell_size//4, cell_size//2, cell_size//2)
        pygame.draw.rect(screen, YELLOW, rect)

def draw_agent(screen, pos, cell_size):
    r, c = pos
    center = (c*cell_size + cell_size//2, r*cell_size + cell_size//2)
    pygame.draw.circle(screen, RED, center, cell_size//3)

def draw_text(screen, text, x, y, size=18, color=(10,10,10)):
    font = pygame.font.SysFont(FONT_NAME, size)
    surf = font.render(text, True, color)
    screen.blit(surf, (x,y))
