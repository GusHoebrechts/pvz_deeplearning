from pathlib import Path

import matplotlib
from stable_baselines3.common.callbacks import BaseCallback


TRAINING_METRICS_INTERVAL = 10_000


class TrainingWindowMetricsCallback(BaseCallback):
    def __init__(
        self,
        interval=TRAINING_METRICS_INTERVAL,
        start_timestep=0,
    ):
        super().__init__()
        if interval <= 0:
            raise ValueError("Training metric interval must be positive.")
        self.interval = interval
        self.window_start = start_timestep
        self.next_window_end = (
            (start_timestep // interval) + 1
        ) * interval
        self._dying_runs = 0
        self._run_durations = []
        self.windows = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            duration = info.get("gameplay_duration_seconds")
            if duration is not None:
                if "gameplay_died" not in info:
                    raise RuntimeError(
                        "Completed episodes must report whether the run ended "
                        "in player death."
                    )
                self._run_durations.append(duration)
                if info["gameplay_died"]:
                    self._dying_runs += 1

        while self.num_timesteps >= self.next_window_end:
            self._finish_window(self.next_window_end)
            self.next_window_end += self.interval
        return True

    def _finish_window(self, window_end):
        average_duration = (
            sum(self._run_durations) / len(self._run_durations)
            if self._run_durations
            else None
        )
        self.windows.append(
            {
                "window_start": self.window_start,
                "window_end": window_end,
                "dying_runs": self._dying_runs,
                "average_duration_seconds": average_duration,
            }
        )
        self.window_start = window_end
        self._dying_runs = 0
        self._run_durations = []

    def _on_training_end(self):
        if self.num_timesteps > self.window_start:
            self._finish_window(self.num_timesteps)


def save_training_plots(windows, output_dir):
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    if not windows:
        raise RuntimeError("No training windows were collected for plotting.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    window_ends = [window["window_end"] for window in windows]
    widths = [
        max((window["window_end"] - window["window_start"]) * 0.8, 1)
        for window in windows
    ]

    death_figure, death_axis = plt.subplots(figsize=(11, 6))
    death_axis.bar(
        window_ends,
        [window["dying_runs"] for window in windows],
        width=widths,
    )
    death_axis.set_title("Dying runs per 10,000 training timesteps")
    death_axis.set_xlabel("Training timesteps (window end)")
    death_axis.set_ylabel("Runs ending in player death")
    death_axis.grid(axis="y", alpha=0.3)
    death_figure.tight_layout()
    death_path = output_dir / "dying_runs_per_10000_timesteps.png"
    death_figure.savefig(death_path, dpi=160)
    plt.close(death_figure)

    durations = [
        (
            window["average_duration_seconds"]
            if window["average_duration_seconds"] is not None
            else float("nan")
        )
        for window in windows
    ]
    duration_figure, duration_axis = plt.subplots(figsize=(11, 6))
    duration_axis.plot(window_ends, durations, marker="o")
    duration_axis.set_title("Average run duration per 10,000 training timesteps")
    duration_axis.set_xlabel("Training timesteps (window end)")
    duration_axis.set_ylabel("Average in-game duration (seconds)")
    duration_axis.grid(True, alpha=0.3)
    duration_figure.tight_layout()
    duration_path = output_dir / "average_run_duration_per_10000_timesteps.png"
    duration_figure.savefig(duration_path, dpi=160)
    plt.close(duration_figure)
    return death_path, duration_path
