import csv
import tempfile
import unittest
from pathlib import Path

from evaluation_metrics import (
    create_evaluation_metrics_file,
    record_evaluation_metrics,
    save_evaluation_plots,
)


class EvaluationMetricsTests(unittest.TestCase):
    def test_summary_records_game_count_and_all_requested_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics_csv = create_evaluation_metrics_file(
                "PPO",
                root=temp_dir,
            )
            summary = record_evaluation_metrics(
                metrics_csv,
                timestep=5_000,
                rewards=[10.0, 0.0, 5.0, -5.0],
                survived=[True, False, True, False],
                survival_seconds=[20.0, 10.0, 30.0, 40.0],
            )

            self.assertEqual(summary["evaluation_games"], 4)
            self.assertEqual(summary["mean_reward"], 2.5)
            self.assertEqual(summary["survival_rate_percent"], 50.0)
            self.assertEqual(summary["average_survival_seconds"], 25.0)
            with metrics_csv.open(newline="", encoding="utf-8") as file:
                row = next(csv.DictReader(file))
            self.assertEqual(int(row["timestep"]), 5_000)

    def test_individual_and_combined_graphs_are_saved_for_all_algorithms(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = {}
            for algorithm, timestep in (
                ("PPO", 5_000),
                ("A2C", 5_000),
                ("A3C", 500_000),
            ):
                path = create_evaluation_metrics_file(
                    algorithm,
                    root=temp_dir,
                )
                record_evaluation_metrics(
                    path,
                    timestep=timestep,
                    rewards=[2.0, 4.0],
                    survived=[True, False],
                    survival_seconds=[12.0, 8.0],
                )
                paths[algorithm] = path

            saved_paths = save_evaluation_plots(
                paths["PPO"],
                "PPO",
                root=temp_dir,
            )

            individual_dir = Path(temp_dir) / "graphs" / "ppo"
            combined_dir = Path(temp_dir) / "graphs" / "combined"
            for filename in (
                "survival_rate.png",
                "average_reward.png",
                "average_survival_time.png",
            ):
                self.assertTrue((individual_dir / filename).is_file())
                self.assertTrue((combined_dir / filename).is_file())
            self.assertEqual(len(saved_paths), 6)

    def test_rejects_mismatched_per_game_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metrics_csv = create_evaluation_metrics_file(
                "PPO",
                root=temp_dir,
            )
            with self.assertRaisesRegex(ValueError, "equal lengths"):
                record_evaluation_metrics(
                    metrics_csv,
                    timestep=5_000,
                    rewards=[1.0, 2.0],
                    survived=[True],
                    survival_seconds=[10.0, 20.0],
                )


if __name__ == "__main__":
    unittest.main()
