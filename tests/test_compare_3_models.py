import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np

from a3c_model import MaskedActorCritic
from compare_3_models import (
    compare_paired_results,
    evaluate_model,
    resolve_checkpoint,
)


class EvaluationToyEnv(gym.Env):
    observation_space = gym.spaces.Box(
        low=0, high=1, shape=(1,), dtype=np.float32
    )
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.steps = 0
        self.reset_seeds = []
        self._scene = SimpleNamespace(lives=3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.reset_seeds.append(seed)
        return np.array([0], dtype=np.float32), {}

    def mask_available_actions(self):
        return np.array([True, False])

    def step(self, action):
        if int(action) != 0:
            raise AssertionError("The evaluator selected an invalid action.")
        self.steps += 1
        terminated = self.steps >= 2
        return np.array([0], dtype=np.float32), 1.0, terminated, False, {}


class MaskedPredictModel:
    observation_space = EvaluationToyEnv.observation_space
    action_space = EvaluationToyEnv.action_space

    def predict(self, observation, *, action_masks, deterministic):
        if not deterministic or not action_masks[0]:
            raise AssertionError("Expected deterministic masked prediction.")
        return 0, None


class ThreeModelComparisonTests(unittest.TestCase):
    def test_a3c_checkpoint_resolver_uses_selected_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "custom_a3c"
            model_dir.mkdir()
            best_path = model_dir / "best_model.pt"
            best_path.touch()

            self.assertEqual(
                resolve_checkpoint(
                    "MaskedA3C",
                    "best",
                    root_dir=temp_dir,
                    a3c_dir=Path("custom_a3c"),
                ),
                best_path,
            )

    def test_all_three_evaluators_use_the_same_seeds_and_masks(self):
        env = EvaluationToyEnv()
        sb3_model = MaskedPredictModel()
        a3c_model = MaskedActorCritic(observation_size=1, action_count=2)
        for parameter in a3c_model.parameters():
            parameter.data.zero_()

        results = {}
        with patch("compare_3_models.gym.make", return_value=env):
            results["MaskablePPO"] = evaluate_model(
                "MaskablePPO", sb3_model, [100, 101]
            )
            results["MaskedA2C"] = evaluate_model(
                "MaskedA2C", sb3_model, [100, 101]
            )
            results["MaskedA3C"] = evaluate_model(
                "MaskedA3C", a3c_model, [100, 101]
            )

        self.assertEqual(env.reset_seeds, [100, 101] * 3)
        for model_results in results.values():
            self.assertEqual(
                [item["episode_return"] for item in model_results],
                [2.0, 2.0],
            )
            self.assertEqual(
                [item["invalid_actions"] for item in model_results],
                [0, 0],
            )

    def test_pairwise_comparisons_cover_all_three_model_pairs(self):
        results = {
            "PPO": [
                {"seed": 1, "episode_return": 10, "survived": True},
                {"seed": 2, "episode_return": 5, "survived": False},
            ],
            "A2C": [
                {"seed": 2, "episode_return": 8, "survived": True},
                {"seed": 1, "episode_return": 8, "survived": True},
            ],
            "A3C": [
                {"seed": 1, "episode_return": 7, "survived": False},
                {"seed": 2, "episode_return": 5, "survived": False},
            ],
        }

        comparisons = compare_paired_results(
            results, seed=10, n_resamples=100
        )

        self.assertEqual(len(comparisons), 3)
        ppo_vs_a2c = comparisons[0]
        self.assertEqual(ppo_vs_a2c["model_a"], "PPO")
        self.assertEqual(ppo_vs_a2c["model_b"], "A2C")
        self.assertEqual(
            ppo_vs_a2c["reward_difference_a_minus_b"]["mean"], -0.5
        )
        self.assertEqual(
            ppo_vs_a2c["survival_difference_a_minus_b"]["mean"], -0.5
        )

    def test_pairwise_comparison_rejects_mismatched_seed_sets(self):
        results = {
            "PPO": [{"seed": 1, "episode_return": 1, "survived": True}],
            "A2C": [{"seed": 2, "episode_return": 1, "survived": True}],
        }

        with self.assertRaisesRegex(ValueError, "identical evaluation seeds"):
            compare_paired_results(results, seed=1, n_resamples=100)


if __name__ == "__main__":
    unittest.main()
