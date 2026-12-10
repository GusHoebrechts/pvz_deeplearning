import argparse
import csv
import multiprocessing as mp
import os
import queue
import time
import traceback
from pathlib import Path

import gymnasium as gym
import gym_pvz
import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

from a2c_masking import A2CMaskWrapper
from a3c_model import (
    MaskedActorCritic,
    masked_categorical,
    save_checkpoint,
    select_action,
)
from evaluation_metrics import (
    create_evaluation_metrics_file,
    record_evaluation_metrics,
    save_evaluation_plots,
)


MAX_MINUTES = 90.0
T_MAX = 128
LEARNING_RATE = 1e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
VALUE_COEF = 0.5
ENTROPY_COEF_START = 0.03
ENTROPY_COEF_END = 0.005
MAX_GRAD_NORM = 0.5
HIDDEN_SIZE = 64
CHECKPOINT_FREQUENCY = 2_000_000
EVAL_FREQUENCY = 500_000
EVAL_EPISODES = 40
EVAL_SEED_START = 10_000
PROGRESS_INTERVAL_SECONDS = 60.0


def create_shared_adam(model, learning_rate):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        eps=1e-5,
    )
    for parameter in model.parameters():
        state = optimizer.state[parameter]
        state["step"] = torch.zeros((), dtype=torch.float32).share_memory_()
        state["exp_avg"] = torch.zeros_like(parameter).share_memory_()
        state["exp_avg_sq"] = torch.zeros_like(parameter).share_memory_()
    return optimizer


def entropy_coefficient(progress_remaining):
    progress_remaining = min(max(progress_remaining, 0.0), 1.0)
    return ENTROPY_COEF_END + (
        ENTROPY_COEF_START - ENTROPY_COEF_END
    ) * progress_remaining


def compute_gae(rewards, values, bootstrap_value, gamma, gae_lambda):
    advantages = torch.zeros_like(values)
    gae = torch.zeros((), dtype=values.dtype, device=values.device)
    next_value = bootstrap_value.squeeze(0)

    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_value - values[step]
        gae = delta + gamma * gae_lambda * gae
        advantages[step] = gae
        next_value = values[step]

    returns = advantages + values
    return advantages, returns


def _reserve_timestep(global_timesteps, limit):
    with global_timesteps.get_lock():
        if limit is not None and global_timesteps.value >= limit:
            return None
        global_timesteps.value += 1
        return global_timesteps.value


def _worker(
    worker_id,
    shared_model,
    optimizer,
    global_timesteps,
    progress_remaining_shared,
    stop_event,
    update_lock,
    episode_queue,
    error_queue,
    config,
):
    env = None
    try:
        torch.set_num_threads(1)
        torch.manual_seed(config["seed"] + worker_id)
        np.random.seed(config["seed"] + worker_id)

        env = A2CMaskWrapper(gym.make("pvz-env-v2"))
        local_model = MaskedActorCritic(
            config["observation_size"],
            config["action_count"],
            hidden_size=config["hidden_size"],
        )
        observation, _ = env.reset(seed=config["seed"] + worker_id)
        episode_return = 0.0
        episode_length = 0

        while not stop_event.is_set():
            with update_lock:
                local_model.load_state_dict(shared_model.state_dict())

            observations = []
            actions = []
            action_masks = []
            rewards = []
            last_terminated = False
            bootstrap_observation = observation

            for _ in range(config["t_max"]):
                if stop_event.is_set():
                    break
                timestep = _reserve_timestep(
                    global_timesteps, config["total_timesteps"]
                )
                if timestep is None:
                    break

                mask = np.asarray(env.action_masks(), dtype=bool)
                if mask.shape != (config["action_count"],):
                    raise ValueError(
                        f"Worker {worker_id} got action mask shape "
                        f"{mask.shape}; expected {(config['action_count'],)}."
                    )

                observation_tensor = torch.as_tensor(
                    observation, dtype=torch.float32
                ).unsqueeze(0)
                with torch.no_grad():
                    logits, _ = local_model(observation_tensor)
                    distribution = masked_categorical(logits[0], mask)
                    action = int(distribution.sample().item())

                observations.append(
                    np.asarray(observation, dtype=np.float32).copy()
                )
                actions.append(action)
                action_masks.append(mask.copy())

                next_observation, reward, terminated, truncated, _ = env.step(
                    action
                )
                rewards.append(float(reward))
                episode_return += float(reward)
                episode_length += 1
                last_terminated = bool(terminated)
                bootstrap_observation = next_observation
                observation = next_observation

                if terminated or truncated:
                    episode_queue.put(
                        (
                            worker_id,
                            episode_return,
                            episode_length,
                            timestep,
                        )
                    )
                    episode_return = 0.0
                    episode_length = 0
                    observation, _ = env.reset()
                    break

            if not rewards:
                return

            if last_terminated:
                bootstrap_value = torch.zeros(1, dtype=torch.float32)
            else:
                with torch.no_grad():
                    _, bootstrap_value = local_model(
                        torch.as_tensor(
                            bootstrap_observation, dtype=torch.float32
                        ).unsqueeze(0)
                    )

            observation_batch = torch.as_tensor(
                np.asarray(observations), dtype=torch.float32
            )
            action_batch = torch.as_tensor(actions, dtype=torch.long)
            mask_batch = torch.as_tensor(
                np.asarray(action_masks), dtype=torch.bool
            )
            logits, values = local_model(observation_batch)
            distribution = masked_categorical(logits, mask_batch)

            raw_advantages, returns = compute_gae(
                rewards=rewards,
                values=values.detach(),
                bootstrap_value=bootstrap_value,
                gamma=config["gamma"],
                gae_lambda=config["gae_lambda"],
            )
            if raw_advantages.numel() > 1:
                policy_advantages = (
                    raw_advantages - raw_advantages.mean()
                ) / (raw_advantages.std(unbiased=False) + 1e-8)
            else:
                policy_advantages = raw_advantages

            progress_remaining = float(progress_remaining_shared.value)
            entropy_coef = entropy_coefficient(progress_remaining)
            policy_loss = -(
                distribution.log_prob(action_batch) * policy_advantages
            ).mean()
            value_loss = (returns - values).pow(2).mean()
            entropy_loss = distribution.entropy().mean()
            loss = (
                policy_loss
                + config["value_coef"] * value_loss
                - entropy_coef * entropy_loss
            )

            local_model.zero_grad(set_to_none=True)
            loss.backward()
            clip_grad_norm_(local_model.parameters(), config["max_grad_norm"])

            with update_lock:
                if config["lr_end"] is not None:
                    current_lr = config["lr_end"] + (
                        config["learning_rate"] - config["lr_end"]
                    ) * progress_remaining
                    for param_group in optimizer.param_groups:
                        param_group["lr"] = current_lr

                for local_parameter, global_parameter in zip(
                    local_model.parameters(), shared_model.parameters()
                ):
                    if local_parameter.grad is None:
                        global_parameter.grad = None
                    else:
                        global_parameter.grad = local_parameter.grad
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    except Exception:
        error_queue.put((worker_id, traceback.format_exc()))
        raise
    finally:
        if env is not None:
            env.close()


def _read_timesteps(global_timesteps):
    with global_timesteps.get_lock():
        return global_timesteps.value


def _drain_queue(input_queue):
    items = []
    while True:
        try:
            items.append(input_queue.get_nowait())
        except queue.Empty:
            return items


def _compute_progress_remaining(elapsed, max_seconds, timesteps, total_timesteps):
    remaining = []
    if max_seconds is not None:
        remaining.append(max(0.0, 1.0 - elapsed / max_seconds))
    if total_timesteps is not None:
        remaining.append(max(0.0, 1.0 - timesteps / total_timesteps))
    return min(remaining) if remaining else 0.0


def evaluate_model(model, episodes, seed_start):
    env = A2CMaskWrapper(gym.make("pvz-env-v2"))
    results = []
    try:
        for episode_index in range(episodes):
            observation, _ = env.reset(seed=seed_start + episode_index)
            episode_return = 0.0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = select_action(
                    model,
                    observation,
                    env.action_masks(),
                    deterministic=True,
                )
                observation, reward, terminated, truncated, info = env.step(
                    action
                )
                episode_return += float(reward)

            if "gameplay_duration_seconds" not in info:
                raise RuntimeError(
                    "Completed evaluation games must report their duration."
                )
            results.append(
                {
                    "return": episode_return,
                    "survived": bool(env.unwrapped._scene.lives > 0),
                    "survival_time_seconds": float(
                        info["gameplay_duration_seconds"]
                    ),
                }
            )
    finally:
        env.close()
    return results


def _snapshot_model(shared_model, update_lock):
    snapshot = MaskedActorCritic(
        shared_model.observation_size,
        shared_model.action_count,
        hidden_size=shared_model.hidden_size,
    )
    with update_lock:
        snapshot.load_state_dict(shared_model.state_dict())
    snapshot.eval()
    return snapshot


def _record_evaluation(
    model,
    model_dir,
    csv_path,
    elapsed_seconds,
    timesteps,
    results,
    metrics_csv,
    best_mean_reward,
):
    returns = np.asarray([result["return"] for result in results], dtype=float)
    survival_rate = float(
        np.mean([result["survived"] for result in results])
    )
    mean_reward = float(returns.mean())
    std_reward = float(returns.std(ddof=1)) if returns.size > 1 else 0.0
    average_survival_seconds = float(
        np.mean([result["survival_time_seconds"] for result in results])
    )
    record_evaluation_metrics(
        metrics_csv,
        timestep=timesteps,
        rewards=[result["return"] for result in results],
        survived=[result["survived"] for result in results],
        survival_seconds=[
            result["survival_time_seconds"] for result in results
        ],
    )
    print(
        f"Evaluation at {timesteps:,} steps ({elapsed_seconds / 60:.1f}m): "
        f"reward {mean_reward:.2f} +/- {std_reward:.2f}; "
        f"survival {survival_rate:.1%}; "
        f"mean survival time {average_survival_seconds:.1f}s."
    )
    with csv_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                f"{elapsed_seconds:.2f}",
                int(timesteps),
                len(results),
                f"{mean_reward:.4f}",
                f"{std_reward:.4f}",
                f"{survival_rate:.4f}",
                f"{average_survival_seconds:.4f}",
            ]
        )

    if mean_reward > best_mean_reward:
        best_path = model_dir / "best_model.pt"
        save_checkpoint(best_path, model, timesteps)
        print(f"New best checkpoint saved: {best_path}")
        return mean_reward
    return best_mean_reward


def train(args):
    context = mp.get_context("spawn")
    probe_env = A2CMaskWrapper(gym.make("pvz-env-v2"))
    try:
        if len(probe_env.observation_space.shape) != 1:
            raise ValueError("A3C requires a flat observation space.")
        if not isinstance(probe_env.action_space, gym.spaces.Discrete):
            raise ValueError("A3C requires a Discrete action space.")
        observation_size = probe_env.observation_space.shape[0]
        action_count = probe_env.action_space.n
    finally:
        probe_env.close()

    shared_model = MaskedActorCritic(
        observation_size, action_count, hidden_size=args.hidden_size
    )
    shared_model.share_memory()
    optimizer = create_shared_adam(shared_model, args.lr)
    global_timesteps = context.Value("q", 0)
    progress_remaining_shared = context.Value("d", 1.0)
    stop_event = context.Event()
    update_lock = context.Lock()
    episode_queue = context.Queue()
    error_queue = context.Queue()

    max_seconds = args.max_minutes * 60.0 if args.max_minutes > 0 else None
    config = {
        "seed": args.seed,
        "total_timesteps": args.timesteps,
        "t_max": args.t_max,
        "learning_rate": args.lr,
        "lr_end": args.lr_end,
        "gamma": GAMMA,
        "gae_lambda": args.gae_lambda,
        "value_coef": VALUE_COEF,
        "max_grad_norm": MAX_GRAD_NORM,
        "hidden_size": args.hidden_size,
        "observation_size": observation_size,
        "action_count": action_count,
    }
    workers = [
        context.Process(
            target=_worker,
            args=(
                worker_id,
                shared_model,
                optimizer,
                global_timesteps,
                progress_remaining_shared,
                stop_event,
                update_lock,
                episode_queue,
                error_queue,
                config,
            ),
            name=f"A3CWorker-{worker_id}",
        )
        for worker_id in range(args.workers)
    ]

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    latest_path = model_dir / "latest_model.pt"
    csv_path = model_dir / "evaluations.csv"
    metrics_csv = create_evaluation_metrics_file("A3C")
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "elapsed_seconds",
                "timesteps",
                "evaluation_games",
                "mean_reward",
                "std_reward",
                "survival_rate",
                "average_survival_seconds",
            ]
        )

    started_at = time.monotonic()
    next_checkpoint = args.checkpoint_frequency
    next_evaluation = args.eval_frequency
    next_progress_time = PROGRESS_INTERVAL_SECONDS
    best_mean_reward = float("-inf")

    started_workers = []
    try:
        for worker in workers:
            worker.start()
            started_workers.append(worker)

        while any(worker.is_alive() for worker in started_workers):
            failures = _drain_queue(error_queue)
            if failures:
                worker_id, details = failures[0]
                raise RuntimeError(
                    f"A3C worker {worker_id} failed:\n{details}"
                )

            _drain_queue(episode_queue)

            elapsed = time.monotonic() - started_at
            timesteps = _read_timesteps(global_timesteps)
            progress_remaining_shared.value = _compute_progress_remaining(
                elapsed, max_seconds, timesteps, args.timesteps
            )

            if max_seconds is not None and elapsed >= max_seconds:
                stop_event.set()
            if args.timesteps is not None and timesteps >= args.timesteps:
                stop_event.set()

            if elapsed >= next_progress_time:
                steps_per_sec = timesteps / max(elapsed, 1e-6)
                budget_str = (
                    f"/{args.max_minutes:.1f}m"
                    if max_seconds is not None
                    else ""
                )
                print(
                    f"A3C progress: {timesteps:,} steps | "
                    f"{elapsed / 60:.1f}m{budget_str} elapsed | "
                    f"{steps_per_sec:,.0f} steps/s | "
                    f"ent_coef {entropy_coefficient(progress_remaining_shared.value):.4f}"
                )
                next_progress_time += PROGRESS_INTERVAL_SECONDS

            if timesteps >= next_checkpoint and not stop_event.is_set():
                with update_lock:
                    save_checkpoint(latest_path, shared_model, timesteps)
                print(f"Checkpoint saved: {latest_path}")
                next_checkpoint = (
                    timesteps // args.checkpoint_frequency + 1
                ) * args.checkpoint_frequency

            if timesteps >= next_evaluation and not stop_event.is_set():
                eval_elapsed = time.monotonic() - started_at
                snapshot = _snapshot_model(shared_model, update_lock)
                results = evaluate_model(
                    snapshot,
                    args.eval_episodes,
                    args.eval_seed_start,
                )
                best_mean_reward = _record_evaluation(
                    snapshot,
                    model_dir,
                    csv_path,
                    eval_elapsed,
                    timesteps,
                    results,
                    metrics_csv,
                    best_mean_reward,
                )
                next_evaluation = (
                    timesteps // args.eval_frequency + 1
                ) * args.eval_frequency

            time.sleep(0.1)

        failures = _drain_queue(error_queue)
        failed_workers = [
            worker
            for worker in started_workers
            if worker.exitcode not in (0, None)
        ]
        if failures or failed_workers:
            if failures:
                worker_id, details = failures[0]
                raise RuntimeError(
                    f"A3C worker {worker_id} failed:\n{details}"
                )
            raise RuntimeError(
                "A3C worker process exited unsuccessfully: "
                + ", ".join(
                    f"{worker.name} (exit code {worker.exitcode})"
                    for worker in failed_workers
                )
            )

        elapsed = time.monotonic() - started_at
        timesteps = _read_timesteps(global_timesteps)
        with update_lock:
            save_checkpoint(latest_path, shared_model, timesteps)
            save_checkpoint(
                model_dir / "a3c_pvz_final.pt", shared_model, timesteps
            )
        final_snapshot = _snapshot_model(shared_model, update_lock)
        final_results = evaluate_model(
            final_snapshot,
            args.eval_episodes,
            args.eval_seed_start,
        )
        _record_evaluation(
            final_snapshot,
            model_dir,
            csv_path,
            elapsed,
            timesteps,
            final_results,
            metrics_csv,
            best_mean_reward,
        )
        for plot_path in save_evaluation_plots(metrics_csv, "A3C"):
            print(f"Evaluation graph saved to: {plot_path}")
        print(
            f"A3C complete: {timesteps:,} steps in {elapsed / 60:.1f}m. "
            f"Final model saved to {model_dir / 'a3c_pvz_final.pt'} "
            f"(metrics logged to {csv_path})."
        )
    finally:
        stop_event.set()
        for worker in started_workers:
            worker.join(timeout=5.0)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        episode_queue.close()
        error_queue.close()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a masked asynchronous A3C PvZ agent."
    )
    parser.add_argument(
        "--max-minutes",
        type=float,
        default=MAX_MINUTES,
        help="Wall-clock training limit in minutes (set 0 to disable).",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Optional hard cap on total environment timesteps.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(4, (os.cpu_count() or 2) - 1)),
    )
    parser.add_argument("--t-max", type=int, default=T_MAX)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--lr-end",
        type=float,
        default=None,
        help="Optional final learning rate for linear decay (omit for constant LR).",
    )
    parser.add_argument("--gae-lambda", type=float, default=GAE_LAMBDA)
    parser.add_argument("--hidden-size", type=int, default=HIDDEN_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-frequency", type=int, default=EVAL_FREQUENCY)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument(
        "--eval-seed-start",
        type=int,
        default=EVAL_SEED_START,
    )
    parser.add_argument(
        "--checkpoint-frequency",
        type=int,
        default=CHECKPOINT_FREQUENCY,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "saved_models" / "a3c",
    )
    args = parser.parse_args()
    if args.max_minutes < 0:
        parser.error("--max-minutes cannot be negative.")
    if args.timesteps is not None and args.timesteps < 1:
        parser.error("--timesteps must be positive.")
    if args.max_minutes == 0 and args.timesteps is None:
        parser.error("Specify a positive --max-minutes or --timesteps.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.t_max < 1:
        parser.error("--t-max must be positive.")
    if args.lr <= 0:
        parser.error("--lr must be positive.")
    if args.lr_end is not None and args.lr_end < 0:
        parser.error("--lr-end cannot be negative.")
    if not (0.0 <= args.gae_lambda <= 1.0):
        parser.error("--gae-lambda must be between 0 and 1.")
    if args.hidden_size < 1:
        parser.error("--hidden-size must be positive.")
    if args.checkpoint_frequency < 1:
        parser.error("--checkpoint-frequency must be positive.")
    if args.eval_frequency < 1:
        parser.error("--eval-frequency must be positive.")
    if args.eval_episodes < 1:
        parser.error("--eval-episodes must be positive.")
    if args.eval_seed_start < 0:
        parser.error("--eval-seed-start cannot be negative.")
    if args.seed < 0:
        parser.error("--seed cannot be negative.")
    return args


def main():
    train(parse_args())


if __name__ == "__main__":
    main()