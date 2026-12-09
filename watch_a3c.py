import argparse
from pathlib import Path

import gymnasium as gym
import gym_pvz
from pvz.display import display_game

from a2c_masking import A2CMaskWrapper
from a3c_model import load_checkpoint, select_action


ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "saved_models" / "a3c" / "tmax64_h128_seed0"


def resolve_model_path(model_dir, model_choice="best"):
    if model_choice not in ("best", "latest", "final"):
        raise ValueError(f"Unsupported A3C model choice: {model_choice}")

    best_path = Path(model_dir) / "best_model.pt"
    latest_path = Path(model_dir) / "latest_model.pt"
    final_path = Path(model_dir) / "a3c_pvz_final.pt"
    candidates = {
        "best": (best_path, latest_path, final_path),
        "latest": (latest_path, final_path),
        "final": (final_path,),
    }[model_choice]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"No {model_choice} A3C model found in {model_dir}. "
        "Train a model first using train_a3c.py."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Watch a trained masked A3C PvZ agent."
    )
    parser.add_argument(
        "--model",
        choices=("best", "latest", "final"),
        default="best",
        help="Choose the best evaluated, latest, or final checkpoint.",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample from the masked policy instead of choosing its best action.",
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive.")

    model_path = resolve_model_path(MODEL_DIR, args.model)
    if args.model == "best" and model_path.name != "best_model.pt":
        print(
            "No evaluated best checkpoint exists yet; falling back to "
            f"{model_path.name}."
        )
    model, trained_timesteps = load_checkpoint(model_path)
    print(
        f"Loaded A3C checkpoint from {model_path} "
        f"({trained_timesteps:,} timesteps)."
    )

    env = A2CMaskWrapper(gym.make("pvz-env-v2"))
    try:
        if model.observation_size != env.observation_space.shape[0]:
            raise ValueError(
                f"Checkpoint expects {model.observation_size} observation "
                f"features; environment provides "
                f"{env.observation_space.shape[0]}."
            )
        if model.action_count != env.action_space.n:
            raise ValueError(
                f"Checkpoint expects {model.action_count} actions; "
                f"environment provides {env.action_space.n}."
            )

        for episode in range(1, args.episodes + 1):
            observation, _ = env.reset()
            total_reward = 0.0
            decision_steps = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action = select_action(
                    model,
                    observation,
                    env.action_masks(),
                    deterministic=not args.stochastic,
                )
                observation, reward, terminated, truncated, _ = env.step(
                    action
                )
                total_reward += float(reward)
                decision_steps += 1

            print(
                f"Episode {episode}: reward {total_reward:.2f} across "
                f"{decision_steps} decisions."
            )
            render_info = env.unwrapped.get_render_info()
            if render_info:
                print(
                    f"Replaying {len(render_info)} animation frames..."
                )
                if not display_game(render_info):
                    break
            else:
                print("Warning: render_info was empty.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
