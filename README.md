# FrozenLake Q-Learning Mini Project 🎮

## Overview
This project trains a Q-Learning agent on OpenAI Gymnasium's FrozenLake-v1 (4x4) and provides:
- `frozenlake_qlearning.py` — training, live plot, save results
- `frozenlake_visual_play.py` — console visualization of the trained agent playing episodes
- `results/` — outputs (q_table.npy, training_plot.png, policy.png)

## Requirements
- Python 3.8+
- Install required packages:
  pip install -r requirements.txt

## How to run (step-by-step)

1. Open terminal (VS Code Terminal recommended) and navigate to project folder:
   ```bash
   cd /path/to/FrozenLake_Qlearning_Project
(Recommended) Create & activate a virtual environment:

macOS / Linux:

python -m venv venv
source venv/bin/activate


Windows (PowerShell):

python -m venv venv
venv\Scripts\Activate.ps1


Install dependencies:

pip install -r requirements.txt


(Optional) If your machine is slow or you want a quick demo, open frozenlake_qlearning.py and reduce:

NUM_EPISODES = 8000    # reduce to 2000 or 1000 for faster run


Run training (this trains the agent and shows a live matplotlib plot):

python frozenlake_qlearning.py


The script prints progress, saves files to results/:

results/q_table.npy

results/training_plot.png

results/policy.png

It also prints the learned policy (arrows), final success rate and total time taken.

After training finishes, run the visual play demo to watch the agent move:

python frozenlake_visual_play.py