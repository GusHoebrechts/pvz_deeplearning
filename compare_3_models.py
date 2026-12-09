import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform

import gymnasium as gym
import gym_pvz  # Registers pvz-env-v2.
import numpy as np
from sb3_contrib import MaskablePPO

from a2c_masking import MaskedA2C
from a3c_model import load_checkpoint, select_action
from compare_models import (
    bootstrap_mean_ci,
    resolve_checkpoint as resolve_sb3_checkpoint,
    summarize_model,
    validate_model_spaces,
    write_csv,
)


ROOT_DIR = Path(__file__).resolve().parent
MODEL_NAMES = ("MaskablePPO", "MaskedA2C", "MaskedA3C")
SB3_MODEL_CLASSES = {
    "MaskablePPO": MaskablePPO,
    "MaskedA2C": MaskedA2C,
}
A3C_CHECKPOINTS = {
    "best": "best_model.pt",
    "latest": "latest_model.pt",
    "final": "a3c_pvz_final.pt",
}


def resolve_checkpoint(
    model_name, choice, *, root_dir=ROOT_DIR, a3c_dir=Path("saved_models") / "a3c"
):
    if model_name == "MaskedA3C":
        if choice not in A3C_CHECKPOINTS:
            raise ValueError(f"Unsupported A3C checkpoint choice: {choice}")
        directory = Path(a3c_dir)
        if not directory.is_absolute():
            directory = Path(root_dir) / directory
        path = directory / A3C_CHECKPOINTS[choice]
        if not path.is_file():
            raise FileNotFoundError(
                f"A3C {choice} checkpoint not found at {path}. "
                "Train A3C or select another checkpoint/directory."
            )
        return path

    return resolve_sb3_checkpoint(model_name, choice, root_dir)


def validate_a3c_spaces(model, observation_space, action_space):
    if not isinstance(observation_space, gym.spaces.Box):
        raise ValueError("MaskedA3C and pvz-env-v2 must use Box observations.")
    if model.observation_size != observation_space.shape[0]:
        raise ValueError(
            f"MaskedA3C checkpoint expects {model.observation_size} "
            f"observation features; pvz-env-v2 provides "
            f"{observation_space.shape[0]}. Retrain the checkpoint against "
            "the current environment before comparing it."
        )
    if not isinstance(action_space, gym.spaces.Discrete):
        raise ValueError("MaskedA3C and pvz-env-v2 must use Discrete actions.")
    if model.action_count != action_space.n:
        raise ValueError(
            f"MaskedA3C checkpoint expects {model.action_count} actions; "
            f"pvz-env-v2 provides {action_space.n}. Retrain the checkpoint "
            "against the current environment before comparing it."
        )


def evaluate_model(model_name, model, seeds):
    env = gym.make("pvz-env-v2")
    episode_results = []
    try:
        if model_name == "MaskedA3C":
            validate_a3c_spaces(
                model, env.observation_space, env.action_space
            )
        else:
            validate_model_spaces(
                model_name, model, env.observation_space, env.action_space
            )

        for episode_index, seed in enumerate(seeds, start=1):
            observation, _ = env.reset(seed=seed)
            episode_return = 0.0
            decision_steps = 0
            invalid_actions = 0
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action_mask = np.asarray(
                    env.unwrapped.mask_available_actions(), dtype=bool
                )
                if action_mask.shape != (env.action_space.n,):
                    raise ValueError(
                        f"{model_name} received an action mask with shape "
                        f"{action_mask.shape}; expected "
                        f"{(env.action_space.n,)}."
                    )

                if model_name == "MaskedA3C":
                    action = select_action(
                        model,
                        observation,
                        action_mask,
                        deterministic=True,
                    )
                else:
                    action, _ = model.predict(
                        observation,
                        action_masks=action_mask,
                        deterministic=True,
                    )
                    action = int(action)

                if not 0 <= action < action_mask.size:
                    raise ValueError(
                        f"{model_name} predicted out-of-range action {action}."
                    )
                invalid_actions += int(not action_mask[action])

                (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    _,
                ) = env.step(action)
                episode_return += float(reward)
                decision_steps += 1

            episode_results.append(
                {
                    "model": model_name,
                    "episode": episode_index,
                    "seed": seed,
                    "episode_return": episode_return,
                    "survived": bool(env.unwrapped._scene.lives > 0),
                    "decision_steps": decision_steps,
                    "invalid_actions": invalid_actions,
                    "invalid_action_rate": (
                        invalid_actions / decision_steps
                        if decision_steps
                        else 0.0
                    ),
                }
            )
    finally:
        env.close()

    return episode_results


def compare_paired_results(
    results_by_model, *, seed, n_resamples=10_000
):
    comparisons = []
    model_names = list(results_by_model)
    indexed_results = {}
    for model_name, results in results_by_model.items():
        indexed = {result["seed"]: result for result in results}
        if len(indexed) != len(results):
            raise ValueError(f"{model_name} has duplicate evaluation seeds.")
        indexed_results[model_name] = indexed

    for left_index, model_a in enumerate(model_names):
        for model_b in model_names[left_index + 1 :]:
            results_a = indexed_results[model_a]
            results_b = indexed_results[model_b]
            if results_a.keys() != results_b.keys():
                raise ValueError(
                    "Paired comparisons require identical evaluation seeds."
                )

            paired_seeds = sorted(results_a)
            reward_differences = np.asarray(
                [
                    results_a[item]["episode_return"]
                    - results_b[item]["episode_return"]
                    for item in paired_seeds
                ],
                dtype=float,
            )
            survival_differences = np.asarray(
                [
                    int(results_a[item]["survived"])
                    - int(results_b[item]["survived"])
                    for item in paired_seeds
                ],
                dtype=float,
            )
            reward_ci = bootstrap_mean_ci(
                reward_differences,
                seed=seed + left_index * 100 + model_names.index(model_b),
                n_resamples=n_resamples,
            )
            survival_ci = bootstrap_mean_ci(
                survival_differences,
                seed=(
                    seed
                    + 50_000
                    + left_index * 100
                    + model_names.index(model_b)
                ),
                n_resamples=n_resamples,
            )

            comparisons.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "paired_episodes": len(paired_seeds),
                    "reward_difference_a_minus_b": {
                        "mean": float(reward_differences.mean()),
                        "ci_95_low": reward_ci[0],
                        "ci_95_high": reward_ci[1],
                    },
                    "survival_difference_a_minus_b": {
                        "mean": float(survival_differences.mean()),
                        "ci_95_low": survival_ci[0],
                        "ci_95_high": survival_ci[1],
                    },
                    "model_a_reward_wins": int(
                        np.count_nonzero(reward_differences > 0)
                    ),
                    "model_b_reward_wins": int(
                        np.count_nonzero(reward_differences < 0)
                    ),
                    "reward_ties": int(
                        np.count_nonzero(reward_differences == 0)
                    ),
                }
            )
    return comparisons


def write_report(output_dir, metadata, summaries, paired_comparisons):
    report_lines = [
        "# Three-model evaluation comparison",
        "",
        f"- Episodes per model: {metadata['episodes']}",
        f"- Evaluation seeds: {metadata['seed_start']}–{metadata['seed_end']}",
        "- Policy actions: deterministic",
        "- Action masking: enabled for all models",
        f"- Device: {metadata['device']}",
        f"- Bootstrap resamples: {metadata['bootstrap_samples']:,}",
        "",
        "## Checkpoints",
        "",
    ]
    for model_name, checkpoint in metadata["checkpoints"].items():
        report_lines.append(f"- **{model_name}:** `{checkpoint}`")

    report_lines.extend(
        [
            "",
            "## Per-model results",
            "",
            "| Model | Mean return (95% bootstrap CI) | Median return | "
            "Survival rate (95% bootstrap CI) | Mean decisions | "
            "Invalid actions | Training steps |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        report_lines.append(
            f"| {summary['model']} "
            f"| {summary['mean_return']:.2f} "
            f"({summary['return_ci_95_low']:.2f}, "
            f"{summary['return_ci_95_high']:.2f}) "
            f"| {summary['median_return']:.2f} "
            f"| {summary['survival_rate']:.1%} "
            f"({summary['survival_ci_95_low']:.1%}, "
            f"{summary['survival_ci_95_high']:.1%}) "
            f"| {summary['mean_decision_steps']:.1f} "
            f"| {summary['invalid_actions']} "
            f"| {summary['training_timesteps']:,} |"
        )

    report_lines.extend(["", "## Paired comparisons", ""])
    for comparison in paired_comparisons:
        model_a = comparison["model_a"]
        model_b = comparison["model_b"]
        reward_difference = comparison["reward_difference_a_minus_b"]
        survival_difference = comparison["survival_difference_a_minus_b"]
        report_lines.extend(
            [
                f"### {model_a} − {model_b}",
                "",
                f"- Mean reward difference: {reward_difference['mean']:.2f} "
                f"(95% paired bootstrap CI "
                f"{reward_difference['ci_95_low']:.2f} to "
                f"{reward_difference['ci_95_high']:.2f})",
                f"- Survival-rate difference: "
                f"{survival_difference['mean']:.1%} "
                f"(95% paired bootstrap CI "
                f"{survival_difference['ci_95_low']:.1%} to "
                f"{survival_difference['ci_95_high']:.1%})",
                f"- Per-seed reward outcomes: {model_a} wins "
                f"{comparison['model_a_reward_wins']}, {model_b} wins "
                f"{comparison['model_b_reward_wins']}, ties "
                f"{comparison['reward_ties']}",
                "",
            ]
        )

    report_lines.extend(
        [
            "The confidence intervals describe evaluation variability; they "
            "do not replace evaluations across independently trained model "
            "seeds. Survival means the agent still has lives remaining when "
            "the episode ends.",
            "",
        ]
    )
    (output_dir / "report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare masked PPO, A2C, and A3C checkpoints on identical "
            "seeded PvZ episodes."
        )
    )
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument(
        "--ppo-checkpoint", choices=("best", "final"), default="best"
    )
    parser.add_argument(
        "--a2c-checkpoint", choices=("best", "final"), default="best"
    )
    parser.add_argument(
        "--a3c-checkpoint",
        choices=tuple(A3C_CHECKPOINTS),
        default="best",
    )
    parser.add_argument(
        "--a3c-dir",
        type=Path,
        default=Path("saved_models") / "a3c",
        help=(
            "Directory containing the A3C checkpoint. Relative paths are "
            "resolved from the project root."
        ),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT_DIR
            / "comparison_3_results"
            / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        ),
    )
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1.")
    if args.seed_start < 0:
        parser.error("--seed-start cannot be negative.")
    if args.seed_start + args.episodes - 1 > 2**32 - 1:
        parser.error("Evaluation seeds must be at most 2**32 - 1.")
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive.")
    return args


def main():
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {output_dir}. "
            "Choose a new --output-dir to preserve previous results."
        )

    seeds = list(range(args.seed_start, args.seed_start + args.episodes))
    checkpoint_paths = {
        "MaskablePPO": resolve_checkpoint("MaskablePPO", args.ppo_checkpoint),
        "MaskedA2C": resolve_checkpoint("MaskedA2C", args.a2c_checkpoint),
        "MaskedA3C": resolve_checkpoint(
            "MaskedA3C",
            args.a3c_checkpoint,
            a3c_dir=args.a3c_dir,
        ),
    }

    models = {}
    training_timesteps = {}
    for model_name in MODEL_NAMES:
        checkpoint_path = checkpoint_paths[model_name]
        print(f"Evaluating {model_name}: {checkpoint_path}")
        if model_name == "MaskedA3C":
            models[model_name], training_timesteps[model_name] = load_checkpoint(
                checkpoint_path, device="cpu"
            )
        else:
            models[model_name] = SB3_MODEL_CLASSES[model_name].load(
                str(checkpoint_path), device="cpu"
            )
            training_timesteps[model_name] = int(
                models[model_name].num_timesteps
            )

    all_results = []
    results_by_model = {}
    for model_name in MODEL_NAMES:
        results = evaluate_model(model_name, models[model_name], seeds)
        results_by_model[model_name] = results
        all_results.extend(results)

    summaries = []
    for model_index, model_name in enumerate(MODEL_NAMES):
        summary = summarize_model(
            model_name,
            checkpoint_paths[model_name],
            results_by_model[model_name],
            seed=args.seed_start + 100_000 + model_index * 10,
        )
        summary["training_timesteps"] = training_timesteps[model_name]
        summaries.append(summary)

    paired_comparisons = compare_paired_results(
        results_by_model,
        seed=args.seed_start + 200_000,
        n_resamples=args.bootstrap_samples,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "per_episode.csv", all_results)
    write_csv(output_dir / "summary.csv", summaries)
    (output_dir / "paired_comparison.json").write_text(
        json.dumps(paired_comparisons, indent=2), encoding="utf-8"
    )

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "episodes": args.episodes,
        "seed_start": args.seed_start,
        "seed_end": seeds[-1],
        "device": "cpu",
        "bootstrap_samples": args.bootstrap_samples,
        "deterministic_actions": True,
        "action_masking": True,
        "environment_id": "pvz-env-v2",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "stable_baselines3_version": version("stable-baselines3"),
        "sb3_contrib_version": version("sb3-contrib"),
        "training_timesteps": training_timesteps,
        "checkpoints": {
            name: str(path) for name, path in checkpoint_paths.items()
        },
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    write_report(output_dir, metadata, summaries, paired_comparisons)

    print("\nPer-model summary:")
    for summary in summaries:
        print(
            f"{summary['model']}: mean return {summary['mean_return']:.2f} "
            f"(95% CI {summary['return_ci_95_low']:.2f} to "
            f"{summary['return_ci_95_high']:.2f}), "
            f"survival {summary['survival_rate']:.1%}, "
            f"invalid actions {summary['invalid_actions']}"
        )
    print(f"Results written to: {output_dir}")


if __name__ == "__main__":
    main()
