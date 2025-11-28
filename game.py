import pygame, sys, time, os
from config import *
from maze import Maze
from qlearning import QLearningAgent
from utils import *
import threading

SAVE_PATH = "q_table.pkl"

def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H + 80))
    pygame.display.set_caption("AI Maze Solver — Full Game")
    clock = pygame.time.Clock()

    maze = Maze(rows=ROWS, cols=COLS, seed=42)
    agent = QLearningAgent(maze, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON, epsilon_decay=EPS_DECAY, min_epsilon=MIN_EPS)

    # state
    mode = "menu"   # menu, training, watch
    training = False
    training_progress = {"ep":0, "total":0, "steps":0, "reward":0, "eps":agent.epsilon}
    path = []
    step_idx = 0
    play_speed = 8  # frames per step
    paused = False

    def progress_cb(ep, total, steps, reward, eps):
        training_progress["ep"] = ep
        training_progress["total"] = total
        training_progress["steps"] = steps
        training_progress["reward"] = reward
        training_progress["eps"] = eps

    # training thread to avoid blocking GUI
    def train_thread(episodes=2000):
        nonlocal training, mode, path
        training = True
        mode = "training"
        agent.train(episodes=episodes, progress_callback=progress_cb)
        training = False
        mode = "watch"
        path = agent.get_policy_path()

    # load Q if exists
    if os.path.exists(SAVE_PATH):
        try:
            agent.load(SAVE_PATH)
            print("Loaded Q-table from", SAVE_PATH)
            path = agent.get_policy_path()
            mode = "watch"
        except Exception as e:
            print("Failed to load:", e)

    # menu loop & main
    running = True
    frames = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if mode == "menu":
                    if event.key == pygame.K_1:
                        # Train default episodes
                        t = threading.Thread(target=train_thread, args=(3000,), daemon=True)
                        t.start()
                    elif event.key == pygame.K_2:
                        # Quick train fewer episodes
                        t = threading.Thread(target=train_thread, args=(600,), daemon=True)
                        t.start()
                    elif event.key == pygame.K_3:
                        # Load Q-table
                        if os.path.exists(SAVE_PATH):
                            agent.load(SAVE_PATH); path = agent.get_policy_path(); mode="watch"
                    elif event.key == pygame.K_4:
                        # Generate new maze
                        maze = Maze(rows=ROWS, cols=COLS)
                        agent = QLearningAgent(maze, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON, epsilon_decay=EPS_DECAY, min_epsilon=MIN_EPS)
                        path = []
                elif mode in ("watch","training"):
                    if event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_s:
                        # save Q-table
                        agent.save(SAVE_PATH)
                        print("Saved Q-table to", SAVE_PATH)
                    elif event.key == pygame.K_r:
                        # retrain small
                        if not training:
                            t = threading.Thread(target=train_thread, args=(1000,), daemon=True)
                            t.start()
                    elif event.key == pygame.K_RIGHT:
                        if step_idx < len(path)-1:
                            step_idx += 1
                    elif event.key == pygame.K_LEFT:
                        if step_idx > 0:
                            step_idx -= 1
                    elif event.key == pygame.K_UP:
                        play_speed = max(1, play_speed - 1)
                    elif event.key == pygame.K_DOWN:
                        play_speed += 1
                    elif event.key == pygame.K_m:
                        mode = "menu"

        screen.fill((220,220,220))
        # draw maze area
        draw_grid(screen, maze, CELL_SIZE)
        draw_start_goal(screen, maze, CELL_SIZE)
        draw_path(screen, path, CELL_SIZE)

        # mode-specific logic
        if mode == "menu":
            draw_text(screen, "AI Maze Solver — Menu (press 1 to Train 3000, 2 Quick Train 600, 3 Load Q, 4 New Maze)", 10, SCREEN_H+5, 20)
            draw_text(screen, "After training, watch mode starts automatically. Controls: SPACE pause, S save, R retrain, M menu", 10, SCREEN_H+35, 18)
        elif mode in ("training","watch"):
            draw_text(screen, f"Mode: {mode}   Episodes: {training_progress.get('ep',0)}/{training_progress.get('total',0)}", 10, SCREEN_H+5, 20)
            draw_text(screen, f"Last ep steps:{training_progress.get('steps',0)} reward:{training_progress.get('reward',0)} eps:{training_progress.get('eps',0):.3f}", 10, SCREEN_H+35, 18)
            draw_text(screen, "Controls: SPACE pause/resume, S save Q, R retrain small, M menu, Arrow keys step/speed", 10, SCREEN_H+55, 16)
            # show agent moving along path
            if path:
                if not paused and not training:
                    frames += 1
                    if frames % play_speed == 0:
                        if step_idx < len(path)-1:
                            step_idx += 1
                # draw agent
                draw_agent(screen, path[step_idx], CELL_SIZE)
            else:
                draw_text(screen, "No path yet. Train the agent (press 1 or 2 in Menu).", 10, SCREEN_H+60, 16, color=(100,0,0))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
