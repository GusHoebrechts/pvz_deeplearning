import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch

from a3c_model import (
    MaskedActorCritic,
    create_shared_adam,
    load_checkpoint,
    masked_categorical,
    save_checkpoint,
    select_action,
)
from train_a3c import evaluate_model
from watch_a3c import resolve_model_path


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
        info = (
            {
                "gameplay_duration_seconds": 2.0,
                "gameplay_died": False,
            }
            if terminated
            else {}
        )
        return np.array([0], dtype=np.float32), 1.0, terminated, False, info


class A3CTests(unittest.TestCase):
    def test_masked_policy_never_selects_an_invalid_action(self):
        model = MaskedActorCritic(observation_size=3, action_count=4)
        observation = [0.0, 0.5, 1.0]
        mask = [False, True, False, True]

        for _ in range(20):
            action = select_action(
                model, observation, mask, deterministic=False
            )
            self.assertIn(action, (1, 3))

        with self.assertRaisesRegex(ValueError, "at least one valid action"):
            masked_categorical(torch.zeros(3), [False, False, False])

    def test_shared_rmsprop_state_is_shared_between_processes(self):
        model = MaskedActorCritic(observation_size=3, action_count=4)
        optimizer = create_shared_adam(model, learning_rate=7e-4)

        for parameter in model.parameters():
            self.assertTrue(optimizer.state[parameter]["step"].is_shared())
            self.assertTrue(
                optimizer.state[parameter]["square_avg"].is_shared()
            )

    def test_checkpoint_round_trip_and_path_resolution(self):
        model = MaskedActorCritic(observation_size=3, action_count=4)
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            latest_path = model_dir / "latest_model.pt"
            final_path = model_dir / "a3c_pvz_final.pt"
            save_checkpoint(latest_path, model, num_timesteps=123)

            loaded_model, timesteps = load_checkpoint(latest_path)
            self.assertEqual(timesteps, 123)
            self.assertEqual(loaded_model.observation_size, 3)
            self.assertEqual(loaded_model.action_count, 4)
            self.assertEqual(resolve_model_path(model_dir), latest_path)

            save_checkpoint(final_path, model, num_timesteps=456)
            self.assertEqual(
                resolve_model_path(model_dir, "final"), final_path
            )

            best_path = model_dir / "best_model.pt"
            save_checkpoint(best_path, model, num_timesteps=789)
            self.assertEqual(resolve_model_path(model_dir), best_path)

    def test_checkpoint_loads_numpy_integer_metadata_from_existing_runs(self):
        model = MaskedActorCritic(observation_size=3, action_count=4)
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "legacy_model.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "observation_size": 3,
                    "action_count": np.int64(4),
                    "hidden_size": 64,
                    "num_timesteps": 123,
                },
                checkpoint_path,
            )

            loaded_model, timesteps = load_checkpoint(checkpoint_path)

        self.assertEqual(loaded_model.action_count, 4)
        self.assertEqual(timesteps, 123)

    def test_evaluation_uses_fixed_seeds_and_respects_masks(self):
        model = MaskedActorCritic(observation_size=1, action_count=2)
        for parameter in model.parameters():
            parameter.data.zero_()
        model.actor_head.bias.data[0] = 1.0
        env = EvaluationToyEnv()

        with patch("train_a3c.gym.make", return_value=env):
            results = evaluate_model(model, episodes=2, seed_start=100)

        self.assertEqual(env.reset_seeds, [100, 101])
        self.assertEqual([result["return"] for result in results], [2.0, 2.0])
        self.assertEqual([result["survived"] for result in results], [True, True])
        self.assertEqual(
            [result["survival_time_seconds"] for result in results],
            [2.0, 2.0],
        )


if __name__ == "__main__":
    unittest.main()
