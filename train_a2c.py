import os

import gymnasium as gym
import gym_pvz
from sb3_contrib.common.maskable.evaluation import evaluate_policy
from sb3_contrib.common.maskable.buffers import MaskableRolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor

from a2c_masking import A2CMaskWrapper, MaskedA2C
from evaluation_metrics import (
    EvaluationMetricsCallback,
    create_evaluation_metrics_file,
)


TOTAL_TIMESTEPS = 1_000_000
EVAL_FREQUENCY = 5_000
EVAL_EPISODES = 40
ENTROPY_COEF_START = 0.03
ENTROPY_COEF_END = 0.005


def entropy_coefficient(progress_remaining):
    progress_remaining = min(max(progress_remaining, 0.0), 1.0)
    return ENTROPY_COEF_END + (
        ENTROPY_COEF_START - ENTROPY_COEF_END
    ) * progress_remaining


class EntropyCoefficientScheduleCallback(BaseCallback):
    def __init__(self, total_timesteps):
        super().__init__()
        self.total_timesteps = total_timesteps

    def _on_step(self):
        progress = min(self.num_timesteps / self.total_timesteps, 1.0)
        self.model.ent_coef = entropy_coefficient(1.0 - progress)
        return True

    def _on_rollout_end(self):
        self.logger.record("train/ent_coef", self.model.ent_coef)


def main():
    log_dir = "./logs/a2c/"
    model_dir = "./saved_models/a2c/"
    eval_log_dir = os.path.join(log_dir, "evaluations")
    os.makedirs(eval_log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    evaluation_metrics_csv = create_evaluation_metrics_file("A2C")

    env = Monitor(A2CMaskWrapper(gym.make("pvz-env-v2")))
    eval_env = Monitor(A2CMaskWrapper(gym.make("pvz-env-v2")))

    try:
        eval_callback = EvaluationMetricsCallback(
            eval_env,
            algorithm="A2C",
            metrics_csv=evaluation_metrics_csv,
            best_model_save_path=model_dir,
            log_path=eval_log_dir,
            eval_freq=EVAL_FREQUENCY,
            n_eval_episodes=EVAL_EPISODES,
            deterministic=True,
        )
        entropy_callback = EntropyCoefficientScheduleCallback(
            TOTAL_TIMESTEPS
        )

        model = MaskedA2C(
            policy="MlpPolicy",
            env=env,
            rollout_buffer_class=MaskableRolloutBuffer,
            learning_rate=1e-4,
            n_steps=2048,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=ENTROPY_COEF_START,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_rms_prop=False,
            normalize_advantage=True,
            verbose=1,
            tensorboard_log=log_dir,
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=CallbackList([eval_callback, entropy_callback]),
            progress_bar=True,
        )

        final_path = os.path.join(model_dir, "a2c_pvz_final")
        model.save(final_path)
        print(f"Final model saved to: {final_path}")

        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=10,
            deterministic=True,
            use_masking=True,
        )
        print(
            f"Mean reward over 10 eval runs: "
            f"{mean_reward:.2f} +/- {std_reward:.2f}"
        )
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
