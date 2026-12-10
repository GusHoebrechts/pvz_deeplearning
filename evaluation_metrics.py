import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
from sb3_contrib.common.maskable.callbacks import MaskableEvalCallback


METRICS_ROOT = Path("logs") / "evaluation_metrics"
METRIC_COLUMNS = (
    "timestep",
    "evaluation_games",
    "mean_reward",
    "survival_rate_percent",
    "average_survival_seconds",
)
ALGORITHMS = ("PPO", "A2C", "A3C")
PLOT_SPECS = (
    (
        "survival_rate",
        "Evaluation survival rate",
        "Survived games (%)",
        "survival_rate_percent",
    ),
    (
        "average_reward",
        "Average evaluation reward",
        "Mean reward",
        "mean_reward",
    ),
    (
        "average_survival_time",
        "Average evaluation survival time",
        "In-game time (seconds)",
        "average_survival_seconds",
    ),
)


def create_evaluation_metrics_file(algorithm, root=METRICS_ROOT):
    root = Path(root)
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = data_dir / f"{algorithm.lower()}_{timestamp}.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=METRIC_COLUMNS).writeheader()
    return path


def record_evaluation_metrics(
    path,
    *,
    timestep,
    rewards,
    survived,
    survival_seconds,
):
    if not rewards:
        raise ValueError("Evaluation metrics require at least one completed game.")
    if not (len(rewards) == len(survived) == len(survival_seconds)):
        raise ValueError("Evaluation metric lists must have equal lengths.")

    count = len(rewards)
    summary = {
        "timestep": int(timestep),
        "evaluation_games": count,
        "mean_reward": sum(rewards) / count,
        "survival_rate_percent": (
            100.0 * sum(bool(value) for value in survived) / count
        ),
        "average_survival_seconds": sum(survival_seconds) / count,
    }
    with Path(path).open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=METRIC_COLUMNS).writerow(summary)
    return summary


def _read_metric_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        return [
            {
                "timestep": int(row["timestep"]),
                "evaluation_games": int(row["evaluation_games"]),
                "mean_reward": float(row["mean_reward"]),
                "survival_rate_percent": float(
                    row["survival_rate_percent"]
                ),
                "average_survival_seconds": float(
                    row["average_survival_seconds"]
                ),
            }
            for row in csv.DictReader(file)
        ]


def _latest_metrics_files(root):
    data_dir = Path(root) / "data"
    latest = {}
    for algorithm in ALGORITHMS:
        candidates = sorted(data_dir.glob(f"{algorithm.lower()}_*.csv"))
        for path in reversed(candidates):
            if _read_metric_rows(path):
                latest[algorithm] = path
                break
    return latest


def _save_plots(datasets, output_dir, *, combined):
    if not datasets or not any(datasets.values()):
        return []

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for filename, title, ylabel, column in PLOT_SPECS:
        figure, axis = plt.subplots(figsize=(11, 6))
        for label, rows in datasets.items():
            game_counts = {row["evaluation_games"] for row in rows}
            game_count_label = (
                f"{next(iter(game_counts))} games/evaluation"
                if len(game_counts) == 1
                else "varying games/evaluation"
            )
            axis.plot(
                [row["timestep"] for row in rows],
                [row[column] for row in rows],
                marker="o",
                label=(
                    f"{label} ({game_count_label})"
                    if combined
                    else None
                ),
            )
        title_suffix = " by algorithm" if combined else ""
        if not combined:
            row_counts = {
                row["evaluation_games"]
                for rows in datasets.values()
                for row in rows
            }
            if len(row_counts) == 1:
                title_suffix = (
                    f" ({next(iter(row_counts))} games per evaluation)"
                )
        axis.set_title(title + title_suffix)
        axis.set_xlabel("Training timesteps")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        if combined:
            axis.legend()
        figure.tight_layout()
        path = output_dir / f"{filename}.png"
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths


def save_evaluation_plots(metrics_csv, algorithm, root=METRICS_ROOT):
    rows = _read_metric_rows(metrics_csv)
    individual_paths = _save_plots(
        {algorithm: rows},
        Path(root) / "graphs" / algorithm.lower(),
        combined=False,
    )
    latest_files = _latest_metrics_files(root)
    combined_rows = {
        name: _read_metric_rows(path)
        for name, path in latest_files.items()
    }
    combined_paths = _save_plots(
        combined_rows,
        Path(root) / "graphs" / "combined",
        combined=True,
    )
    return individual_paths + combined_paths


class EvaluationMetricsCallback(MaskableEvalCallback):
    def __init__(self, eval_env, *, algorithm, metrics_csv, **kwargs):
        self.algorithm = algorithm
        self.metrics_csv = Path(metrics_csv)
        self._evaluation_episodes = []
        super().__init__(eval_env, **kwargs)

    def _log_success_callback(self, locals_, globals_):
        super()._log_success_callback(locals_, globals_)
        if not locals_["done"]:
            return

        info = locals_["info"]
        episode = info.get("episode")
        if episode is None or "r" not in episode:
            raise RuntimeError(
                "Evaluation games must be monitored to record their rewards."
            )
        if "gameplay_died" not in info or "gameplay_duration_seconds" not in info:
            raise RuntimeError(
                "Completed evaluation games must report survival and duration."
            )
        self._evaluation_episodes.append(
            {
                "reward": float(episode["r"]),
                "survived": not bool(info["gameplay_died"]),
                "survival_seconds": float(
                    info["gameplay_duration_seconds"]
                ),
            }
        )

    def _on_step(self):
        evaluation_due = (
            self.eval_freq > 0 and self.n_calls % self.eval_freq == 0
        )
        if evaluation_due:
            self._evaluation_episodes = []

        continue_training = super()._on_step()
        if evaluation_due:
            if len(self._evaluation_episodes) != self.n_eval_episodes:
                raise RuntimeError(
                    f"{self.algorithm} evaluation expected "
                    f"{self.n_eval_episodes} completed games, received "
                    f"{len(self._evaluation_episodes)}."
                )
            summary = record_evaluation_metrics(
                self.metrics_csv,
                timestep=self.num_timesteps,
                rewards=[
                    result["reward"] for result in self._evaluation_episodes
                ],
                survived=[
                    result["survived"]
                    for result in self._evaluation_episodes
                ],
                survival_seconds=[
                    result["survival_seconds"]
                    for result in self._evaluation_episodes
                ],
            )
            print(
                f"{self.algorithm} evaluation at "
                f"{summary['timestep']:,} timesteps "
                f"({summary['evaluation_games']} games): "
                f"survival {summary['survival_rate_percent']:.1f}%, "
                f"mean reward {summary['mean_reward']:.2f}, "
                f"mean survival time "
                f"{summary['average_survival_seconds']:.1f}s."
            )
        return continue_training

    def _on_training_end(self):
        paths = save_evaluation_plots(
            self.metrics_csv,
            self.algorithm,
            root=self.metrics_csv.parent.parent,
        )
        for path in paths:
            print(f"Evaluation graph saved to: {path}")
