# Plants vs. Zombies RL Project

This project trains Reinforcement Learning agents to play a Plants vs. Zombies clone using modern frameworks (Gymnasium + Stable-Baselines3).

## Current Workspace
* **`pvz_core/`**: The core game engine and configurations (graphics, balancing, entity behavior, FPS).
* **`gym-pvz/`**: The environment wrapper that makes the game engine compatible with the modern `gymnasium` RL API.
* **`train.py`**: Our new baseline training script utilizing `MaskablePPO` to handle invalid action masking (e.g., preventing planting on occupied tiles or without enough sun).
* **`train_a2c.py`**: An A2C baseline with action masking, using the same environment, observation, reward, and timestep budget.

## Setup Instructions

1. **Clone the repository:**
   git clone <your-repo-link>
   cd <your-repo-folder>
   
2. **Install the game engine and environment:**
 Install both local libraries in editable mode so any changes to the game engine take effect immediately:

pip install -e ./pvz_core
pip install -e ./gym-pvz

3. **Install the RL toolchain:**

pip install gymnasium stable-baselines3 sb3-contrib wandb tensorboard tqdm rich

`pygame-ce` (which provides the `pygame` import) is installed as a dependency
of `pvz_core` and is used by `watch.py` to replay the recorded game frames.

4. **Test the environment:**

python test.py

## Training

Start training with:

python train.py

The agent observation includes each plant's remaining cooldown as a continuous
fraction (1 = full cooldown, 0 = ready), in addition to the existing
ready/affordable indicator. It also exposes each potato mine's arming progress
per tile (0 = unarmed, 1 = ready to explode), and the zombie count on each tile
alongside the total zombie HP there. These additions change the observation
shape, so previously trained models must be retrained.

Rewards are normalized to roughly `[-10, 10]`: zombie damage from peas,
type-based kill bonuses, sun production, survival, and plant placement provide
small, distinct signals. Placement rewards favor backline sunflowers, midline
peashooters, and properly positioned frontline defenses. Lawn-mower use and
game over are penalized; each environment reward is clipped to the normalized
range.

During training, press `P` to pause, `R` to resume, or press `Q` followed by
`Y` to stop without saving a resumable checkpoint. These controls require an
interactive terminal.

PPO is evaluated on 40 games every 5,000 training timesteps. Each completed
evaluation records survival rate, mean reward, and mean in-game survival time.
Per-algorithm graphs are saved under `logs/evaluation_metrics/graphs/ppo/`;
graphs comparing the latest PPO, A2C, and A3C runs are saved under
`logs/evaluation_metrics/graphs/combined/`. The underlying per-evaluation
summaries are stored as timestamped CSV files in
`logs/evaluation_metrics/data/`. Training timesteps count agent decisions, not
completed games. Each graph folder contains `survival_rate.png`,
`average_reward.png`, and `average_survival_time.png`. Run all three trainers
to populate the combined graphs with all three algorithms; they update when a
trainer finishes.

Run `python watch.py` to view the best evaluation checkpoint. Use
`python watch.py --model final` to view the final training checkpoint instead.

## A2C comparison

Run `python train_a2c.py` to train the masked A2C baseline. Its checkpoints
and TensorBoard logs are kept separate from PPO under `saved_models/a2c/` and
`logs/a2c/`. Run `python watch_a2c.py` to replay the best evaluation
checkpoint, or `python watch_a2c.py --model final` to replay the final model.
A2C is evaluated on 40 games every 5,000 training timesteps and produces
separate and combined evaluation graphs.

A2C uses its own masking-aware policy, rollout buffer, and environment wrapper;
it does not change the PPO implementation or shared environment code. Both
agents therefore receive the same legal-action mask during training and
evaluation.

## A3C

Run `python train_a3c.py` to train a masked asynchronous A3C agent. It launches
up to four CPU workers by default; configure the run with `--workers`,
`--timesteps`, `--t-max`, and `--seed`. Every 500,000 steps, the training
process evaluates a snapshot on 40 games and saves `best_model.pt` whenever
mean reward improves. It also writes a recoverable
`latest_model.pt` periodically and a final `a3c_pvz_final.pt` checkpoint when
training completes, under `saved_models/a3c/`. Set `--eval-frequency`,
`--eval-episodes`, or `--eval-seed-start` to change evaluation settings.
A3C evaluation summaries include survival rate, mean reward, and mean in-game
survival time, and are included in the same graph output directories.

Run `python watch_a3c.py` to replay the best evaluated checkpoint. Use
`python watch_a3c.py --model latest` or `--model final` to choose another
checkpoint. Actions are deterministic by default; pass `--stochastic` to
sample from the masked policy.

## Comparing trained models

After training both agents, run `python compare_models.py` to evaluate their
best checkpoints on 100 identical environment seeds. Select checkpoints and
evaluation size with `--ppo-checkpoint`, `--a2c-checkpoint`, `--episodes`, and
`--seed-start`. The report includes mean/median reward, survival rate,
bootstrap confidence intervals, paired reward and survival differences, and
invalid-action counts. Per-episode results, summary CSVs, metadata, and a
Markdown report are written to a timestamped directory under
`comparison_results/`. Checkpoints must match the current environment's
observation and action spaces; the script stops with a clear error if a
checkpoint needs to be retrained.

To compare PPO, A2C, and A3C on the same evaluation episodes, run
`python compare_3_models.py`. It writes per-episode results, per-model
summaries, paired comparisons for each model pair, metadata, and a Markdown
report under `comparison_3_results/`. Choose checkpoints with
`--ppo-checkpoint`, `--a2c-checkpoint`, and `--a3c-checkpoint`; use
`--a3c-dir` if the A3C checkpoint is in a custom training directory. For
example:

```powershell
python compare_3_models.py --episodes 100 --seed-start 0 `
  --a3c-dir saved_models/a3c/run_90m_seed0 --a3c-checkpoint best
```

The highest-reward completed training game in each 10,000-timestep window is
replayed in a rolling four-game Pygame grid. Each tile shows the absolute
checkpoint timestep, the window it covers, the actual training game number,
and episode reward. Recordings are displayed in a separate process while
training continues. The entropy coefficient decays linearly from 0.05 to 0.01
over the 1,000,000 training timesteps. Close the window or press `Esc` to
dismiss it.

Credits
The core game engine and the initial environment framework were originally built by inf581-pvz-anonymous. We have heavily refactored the environment to support the modern gymnasium API and are implementing entirely new agents using sb3-contrib and supercomputer batch processing.
