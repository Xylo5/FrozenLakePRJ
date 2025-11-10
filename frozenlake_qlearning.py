import os
import time
import math
import numpy as np
import matplotlib.pyplot as plt

try:
    import gymnasium as gym
except ImportError:
    raise ImportError("Please install gymnasium (pip install gymnasium) before running this script.")

# ------------------------------------------------
# CONFIGURATION
# ------------------------------------------------
ENV_NAME = "FrozenLake-v1"
MAP_NAME = "4x4"
IS_SLIPPERY = True  # stochastic environment (realistic)

NUM_EPISODES = 18000          # ensures convergence
MAX_STEPS_PER_EPISODE = 100
LEARNING_RATE = 0.12          # moderate stability
DISCOUNT_FACTOR = 0.99        # long-term reward focus
BORDER_PENALTY = 0.010        # gentle penalty
EPSILON = 1.0
MAX_EPSILON = 1.0
MIN_EPSILON = 0.01
EPSILON_DECAY_RATE = 0.00018  # slower decay for more exploration
MOVING_AVG_WINDOW = 200
PLOT_UPDATE_INTERVAL = 150

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Clean up old results before each run
for f in ["q_table.npy", "training_plot.png", "policy.png"]:
    try:
        os.remove(os.path.join(OUTPUT_DIR, f))
    except FileNotFoundError:
        pass

ACTION_ARROWS = {0: "←", 1: "↓", 2: "→", 3: "↑"}

# ------------------------------------------------
# ENVIRONMENT SETUP
# ------------------------------------------------
env = gym.make(ENV_NAME, map_name=MAP_NAME, is_slippery=IS_SLIPPERY)
n_states = env.observation_space.n
n_actions = env.action_space.n
print(f"Environment: {ENV_NAME} | States: {n_states} | Actions: {n_actions} | Slippery: {IS_SLIPPERY}\n")

q_table = np.zeros((n_states, n_actions))
rewards_all_episodes = []

# ------------------------------------------------
# TRAINING INITIALIZATION
# ------------------------------------------------
start_time = time.time()
plt.ion()
fig, ax = plt.subplots(figsize=(8, 4))
ax.set_xlabel('Episode')
ax.set_ylabel('Reward / Moving Avg')
ax.set_title('FrozenLake Q-Learning')
line1, = ax.plot([], [], label='Episode reward')
line2, = ax.plot([], [], label=f'{MOVING_AVG_WINDOW}-ep moving avg')
ax.legend()

episode_indices, episode_rewards, moving_avgs = [], [], []

# ------------------------------------------------
# TRAINING LOOP
# ------------------------------------------------
for episode in range(1, NUM_EPISODES + 1):
    state, _ = env.reset()
    done = False
    total_reward = 0

    for step in range(MAX_STEPS_PER_EPISODE):
        # ε-greedy action selection
        if np.random.uniform(0, 1) < EPSILON:
            action = env.action_space.sample()
        else:
            action = np.argmax(q_table[state, :])

        old_state = state
        new_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Border penalty (if no movement)
        if new_state == old_state and not done:
            reward -= BORDER_PENALTY

        # Q-learning update
        q_table[state, action] += LEARNING_RATE * (
            reward + DISCOUNT_FACTOR * np.max(q_table[new_state, :]) - q_table[state, action]
        )

        state = new_state
        total_reward += reward
        if done:
            break

    # Epsilon decay (exploration → exploitation)
    EPSILON = MIN_EPSILON + (MAX_EPSILON - MIN_EPSILON) * math.exp(-EPSILON_DECAY_RATE * episode)

    rewards_all_episodes.append(total_reward)
    episode_indices.append(episode)
    episode_rewards.append(total_reward)

    # Moving average calculation
    ma = np.mean(episode_rewards[-MOVING_AVG_WINDOW:]) if len(episode_rewards) >= MOVING_AVG_WINDOW else np.mean(episode_rewards)
    moving_avgs.append(ma)

    # Live plot update
    if episode % PLOT_UPDATE_INTERVAL == 0 or episode == 1 or episode == NUM_EPISODES:
        line1.set_data(episode_indices, episode_rewards)
        line2.set_data(episode_indices, moving_avgs)
        ax.set_xlim(0, max(episode_indices) + 10)
        ax.set_ylim(-0.1, 1.1)
        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.01)

    # Progress log
    if episode % (NUM_EPISODES // 10) == 0:
        print(f"Episode {episode}/{NUM_EPISODES} | Avg Reward: {ma:.3f} | EPSILON: {EPSILON:.3f}")

# ------------------------------------------------
# TRAINING COMPLETE
# ------------------------------------------------
end_time = time.time()
duration = end_time - start_time

# Save results (overwrite old files)
q_table_path = os.path.join(OUTPUT_DIR, "q_table.npy")
np.save(q_table_path, q_table)
plot_path = os.path.join(OUTPUT_DIR, "training_plot.png")
fig.savefig(plot_path)
print(f"\nTraining complete in {duration:.2f} seconds ✅")
print(f"Q-table saved to {q_table_path}")
print(f"Training curve saved to {plot_path}\n")

# ------------------------------------------------
# POLICY VISUALIZATION
# ------------------------------------------------
policy = np.argmax(q_table, axis=1)

def print_policy_grid(policy, n_cols=4):
    print("\nLearned Policy (arrows):")
    for r in range(0, len(policy), n_cols):
        print(" ".join(ACTION_ARROWS[a] for a in policy[r:r + n_cols]))

print_policy_grid(policy)

# ------------------------------------------------
# EVALUATION
# ------------------------------------------------
NUM_EVAL_EPISODES = 100
successes = 0
steps = []

for ep in range(NUM_EVAL_EPISODES):
    state, _ = env.reset()
    for t in range(MAX_STEPS_PER_EPISODE):
        action = np.argmax(q_table[state, :])
        new_state, reward, terminated, truncated, _ = env.step(action)
        if new_state == state:
            reward -= BORDER_PENALTY / 2
        state = new_state
        if terminated or truncated:
            if reward > 0:
                successes += 1
            steps.append(t + 1)
            break

success_rate = successes / NUM_EVAL_EPISODES * 100
avg_steps = np.mean(steps)

print(f"\nEvaluation Results:")
print(f"Success Rate: {success_rate:.2f}% | Avg Steps: {avg_steps:.1f} | Total Time: {duration:.2f}s")

# ------------------------------------------------
# SAVE POLICY IMAGE
# ------------------------------------------------
plt.ioff()
fig2, ax2 = plt.subplots(figsize=(4, 4))
ax2.set_title("Learned Policy (Arrows)")
ax2.set_xticks([])
ax2.set_yticks([])

n = int(math.sqrt(n_states))
for s in range(n_states):
    r, c = divmod(s, n)
    ax2.text(c + 0.5, n - r - 0.5, ACTION_ARROWS[int(policy[s])],
             ha="center", va="center", fontsize=20)
for x in range(n + 1):
    ax2.axvline(x, color="black")
for y in range(n + 1):
    ax2.axhline(y, color="black")

ax2.set_xlim(0, n)
ax2.set_ylim(0, n)
ax2.invert_yaxis()

policy_img_path = os.path.join(OUTPUT_DIR, "policy.png")
fig2.savefig(policy_img_path, bbox_inches="tight")
print(f"Saved policy visualization to {policy_img_path}\n")

plt.show(block=True)
env.close()