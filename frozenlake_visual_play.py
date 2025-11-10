import os
import time
import numpy as np

try:
    import gymnasium as gym
except ImportError:
    raise ImportError("Please install gymnasium (pip install gymnasium) before running this script.")


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------
ENV_NAME = "FrozenLake-v1"
MAP_NAME = "4x4"
IS_SLIPPERY = True       # True = stochastic, False = perfect deterministic
MAX_STEPS = 100
EPISODES = 5
STEP_DELAY = 0.3         # Time between movement steps
FINAL_FRAME_DELAY = 4.0  # Time to show final step (✅/❌ result)
RESULTS_DIR = "results"
Q_TABLE_PATH = os.path.join(RESULTS_DIR, "q_table.npy")

USE_COLORS = True


# -------------------------------------------------
# COLORS
# -------------------------------------------------
class bcolors:
    AGENT = "\033[96m" if USE_COLORS else ""
    GOAL = "\033[92m" if USE_COLORS else ""
    HOLE = "\033[91m" if USE_COLORS else ""
    FROZEN = "\033[94m" if USE_COLORS else ""
    ENDC = "\033[0m" if USE_COLORS else ""
    BOLD = "\033[1m" if USE_COLORS else ""


# -------------------------------------------------
# LOAD TRAINED Q-TABLE
# -------------------------------------------------
if not os.path.exists(Q_TABLE_PATH):
    raise FileNotFoundError("❌ Q-table not found! Please run frozenlake_qlearning.py first.")

q_table = np.load(Q_TABLE_PATH)
print(f"✅ Loaded trained Q-table from {Q_TABLE_PATH}\n")


# -------------------------------------------------
# ENVIRONMENT
# -------------------------------------------------
env = gym.make(ENV_NAME, map_name=MAP_NAME, is_slippery=IS_SLIPPERY, render_mode="ansi")


# -------------------------------------------------
# RENDER GRID FUNCTION
# -------------------------------------------------
def render_grid(state, desc):
    if len(desc.shape) == 2:
        rows, cols = desc.shape
    else:
        side = int(np.sqrt(len(desc)))
        rows, cols = side, side

    flat = desc.flatten()
    for r in range(rows):
        row_tiles = []
        for c in range(cols):
            idx = r * cols + c
            tile = flat[idx]
            if idx == state:
                cell = f"{bcolors.AGENT}{bcolors.BOLD}A{bcolors.ENDC}"
            elif tile == b"G":
                cell = f"{bcolors.GOAL}G{bcolors.ENDC}"
            elif tile == b"H":
                cell = f"{bcolors.HOLE}H{bcolors.ENDC}"
            else:
                cell = f"{bcolors.FROZEN}F{bcolors.ENDC}"
            row_tiles.append(cell)
        print(" ".join(row_tiles))
    print()


# -------------------------------------------------
# MAIN LOOP
# -------------------------------------------------
successes = 0
episode_summaries = []

print(f"{bcolors.BOLD}🎮 Starting visual playback for {EPISODES} episodes...{bcolors.ENDC}\n")
time.sleep(1)

for episode in range(1, EPISODES + 1):
    state, _ = env.reset()
    desc = env.unwrapped.desc
    done = False
    total_reward = 0
    steps = 0

    while not done and steps < MAX_STEPS:
        # clear screen for animation
        print("\033[H\033[J", end="")

        print(f"{bcolors.BOLD}Episode {episode} | Step {steps + 1}{bcolors.ENDC}")
        render_grid(state, desc)
        time.sleep(STEP_DELAY)

        action = np.argmax(q_table[state, :])
        old_state = state
        new_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # border feedback
        if new_state == old_state and not done:
            print(f"{bcolors.HOLE}⚠️  Agent bumped into a border and stayed in place!{bcolors.ENDC}")
            time.sleep(0.25)

        state = new_state
        total_reward += reward
        steps += 1

        if done:
            # final display frame
            print("\033[H\033[J", end="")
            print(f"{bcolors.BOLD}Episode {episode} | Final Step {steps}{bcolors.ENDC}\n")
            render_grid(state, desc)

            if reward == 1:
                result = f"{bcolors.GOAL}✅ Episode {episode}: Agent reached the GOAL in {steps} steps!{bcolors.ENDC}"
                successes += 1
            else:
                result = f"{bcolors.HOLE}❌ Episode {episode}: Agent fell into a HOLE after {steps} steps!{bcolors.ENDC}"

            summary = f"{result}\n🎯 Total Reward: {total_reward:.2f}\n"
            print(summary)
            episode_summaries.append(summary)

            # show final frame longer
            time.sleep(FINAL_FRAME_DELAY)
            break

    if not done:
        result = f"{bcolors.HOLE}⏹ Episode {episode}: Max steps reached without goal.{bcolors.ENDC}"
        summary = f"{result}\n🎯 Total Reward: {total_reward:.2f}\n"
        print(summary)
        episode_summaries.append(summary)
        time.sleep(FINAL_FRAME_DELAY)


# -------------------------------------------------
# PRINT FINAL SUMMARY (PERSISTENT)
# -------------------------------------------------
print(f"{bcolors.BOLD}\n=================== FINAL OUTCOMES ==================={bcolors.ENDC}\n")
for s in episode_summaries:
    print(s)
print(f"{bcolors.BOLD}🏁 Demo completed: {successes}/{EPISODES} successful episodes.{bcolors.ENDC}\n")

env.close()
