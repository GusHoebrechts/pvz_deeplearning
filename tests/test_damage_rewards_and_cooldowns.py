import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from gym_pvz.envs.pvz_env_v2 import PVZEnv_V2
from pvz import Scene, config
from a2c_masking import A2CMaskWrapper
from pvz.entities.plants.potatomine import Potatomine
from pvz.entities.plants.peashooter import Peashooter
from pvz.entities.plants.sunflower import Sunflower
from pvz.entities.plants.wallnut import Wallnut
from pvz.entities.zombies.zombie import Zombie
from pvz.entities.zombies.zombie_cone import Zombie_cone
from training_plots import TrainingWindowMetricsCallback, save_training_plots
from train import (
    EntropyCoefficientScheduleCallback,
    RenderTrainingMilestonesCallback,
    TrainingControlCallback,
    entropy_coefficient,
    _training_game_label,
)
from watch import resolve_model_path


class NoopSpawner:
    def spawn(self, scene):
        pass


class DamageProjectile:
    def __init__(self, zombie, damage):
        self.zombie = zombie
        self.damage = damage
        self.hp = 1

    def step(self, scene):
        scene.damage_zombie(self.zombie, self.damage, reward_hit=True)
        self.hp = 0

    def __bool__(self):
        return self.hp > 0


class DamageRewardTests(unittest.TestCase):
    def setUp(self):
        self.scene = Scene({}, NoopSpawner())

    def test_pea_hits_and_kills_receive_separate_bounded_rewards(self):
        zombie = Zombie(lane=1, pos=5)
        self.scene.add_zombie(zombie)
        partial_damage = 50
        self.scene.projectiles.append(DamageProjectile(zombie, partial_damage))

        self.scene.step()

        self.assertAlmostEqual(
            self.scene.score,
            config.DAMAGE_DEALT_PER_HIT + config.STEP_SURVIVAL,
        )

        self.scene.projectiles.append(DamageProjectile(zombie, zombie.MAX_HP * 10))
        self.scene.step()

        self.assertAlmostEqual(
            self.scene.total_score,
            zombie.SCORE
            + 2 * config.DAMAGE_DEALT_PER_HIT
            + 2 * config.STEP_SURVIVAL,
        )

    def test_many_small_hits_accumulate_damage_and_one_kill_reward(self):
        zombie = Zombie(lane=1, pos=5)

        for _ in range(zombie.MAX_HP):
            self.scene.damage_zombie(zombie, 1, reward_hit=True)
            self.assertIsInstance(self.scene._damage_reward, float)

        self.assertAlmostEqual(
            self.scene._damage_reward,
            zombie.MAX_HP * config.DAMAGE_DEALT_PER_HIT + zombie.SCORE,
        )

    def test_reaching_house_does_not_award_damage_score(self):
        zombie = Zombie(lane=0, pos=0)
        zombie._offset = 0
        self.scene.add_zombie(zombie)

        self.scene.step()

        self.assertEqual(self.scene.score, config.GAME_OVER_PENALTY)

    def test_armor_conversion_does_not_award_a_kill_score(self):
        zombie = Zombie_cone(lane=0, pos=5)
        zombie.hp = 189
        self.scene.add_zombie(zombie)

        self.scene.step()

        self.assertEqual(self.scene.score, config.STEP_SURVIVAL)
        self.assertEqual(len(self.scene.zombies), 1)
        self.assertIsInstance(self.scene.zombies[0], Zombie)

    def test_survival_reward_is_awarded_each_step(self):
        self.scene._chrono = config.MAX_FRAMES

        self.scene.step()
        self.scene.step()

        self.assertEqual(self.scene.score, config.STEP_SURVIVAL)
        self.assertEqual(self.scene.total_score, 2 * config.STEP_SURVIVAL)

    def test_dying_on_frame_limit_does_not_award_survival(self):
        zombie = Zombie(lane=0, pos=0)
        zombie._offset = 0
        self.scene.add_zombie(zombie)
        self.scene._chrono = config.MAX_FRAMES

        self.scene.step()

        self.assertEqual(self.scene.score, config.GAME_OVER_PENALTY)

    def test_sun_production_contributes_a_small_reward(self):
        self.scene._timer = 0

        self.scene.step()

        self.assertEqual(self.scene.sun, config.INITIAL_SUN_AMOUNT + config.NATURAL_SUN_PRODUCTION)
        self.assertAlmostEqual(
            self.scene.score,
            config.SUN_COLLECTED + config.STEP_SURVIVAL,
        )

    def test_simulation_step_reward_is_clipped_to_normalized_range(self):
        self.scene.step(additional_reward=50)

        self.assertEqual(self.scene.score, 10.0)

    def test_potato_mine_trigger_awards_bonus_and_kill_score(self):
        mine = Potatomine(lane=0, pos=5)
        mine.attack_cooldown = 0
        zombie = Zombie(lane=0, pos=5)
        self.scene.plants.append(mine)
        self.scene.add_zombie(zombie)

        self.scene.step()

        self.assertAlmostEqual(
            self.scene.score,
            config.POTATO_MINE_TRIGGER
            + zombie.SCORE
            + config.STEP_SURVIVAL,
        )


class PlacementRewardTests(unittest.TestCase):
    def setUp(self):
        self.env = PVZEnv_V2()
        self.env._scene.sun = 1000

    def tearDown(self):
        self.env.close()

    def place(self, plant_name, lane, pos):
        self.env._scene.plant_cooldowns[plant_name] = 0
        plant_index = self.env._plant_names.index(plant_name)
        action = (
            1
            + len(self.env.plant_deck)
            * (lane + config.N_LANES * pos)
            + plant_index
        )
        return self.env._take_action(action)

    def test_sunflower_reward_uses_backline_and_forward_position_modifiers(self):
        backline_reward = self.place("sunflower", lane=0, pos=0)
        forward_reward = self.place("sunflower", lane=1, pos=4)
        second_sunflower_bonus = config.PLANT_SUNFLOWER_BONUS + (
            config.MIN_PLANT_SUNFLOWER_BONUS
            - config.PLANT_SUNFLOWER_BONUS
        ) / (config.SUNFLOWER_BONUS_TAPER_COUNT - 1)

        self.assertAlmostEqual(
            backline_reward,
            config.PLANT_SUNFLOWER_BONUS + config.SUNFLOWER_BACKLINE_BONUS,
        )
        self.assertAlmostEqual(
            forward_reward,
            second_sunflower_bonus + config.SUNFLOWER_FORWARD_PENALTY,
        )

    def test_sunflower_bonus_tapers_to_floor_and_peashooter_bonus_is_lane_gated(self):
        for index in range(config.SUNFLOWER_BONUS_TAPER_COUNT):
            self.env._scene.plants.append(
                Sunflower(lane=index // config.LANE_LENGTH, pos=index % config.LANE_LENGTH)
            )

        floor_reward = self.place("sunflower", lane=2, pos=2)
        self.env._scene.add_zombie(Zombie(lane=3, pos=8))
        peashooter_reward = self.place("peashooter", lane=3, pos=2)

        self.assertAlmostEqual(
            floor_reward,
            config.MIN_PLANT_SUNFLOWER_BONUS,
        )
        self.assertAlmostEqual(
            peashooter_reward,
            config.PEASHOOTER_MIDLINE_BONUS + config.LANE_DEFENSE_BONUS,
        )

    def test_sunflower_bonus_decreases_across_first_eight_placements(self):
        rewards = []
        for index in range(config.SUNFLOWER_BONUS_TAPER_COUNT + 1):
            lane = index % config.N_LANES
            pos = index // config.N_LANES + 2
            rewards.append(self.place("sunflower", lane=lane, pos=pos))

        self.assertEqual(len(rewards), config.SUNFLOWER_BONUS_TAPER_COUNT + 1)
        self.assertTrue(
            all(
                earlier > later
                for earlier, later in zip(
                    rewards[:config.SUNFLOWER_BONUS_TAPER_COUNT],
                    rewards[1:config.SUNFLOWER_BONUS_TAPER_COUNT],
                )
            )
        )
        self.assertAlmostEqual(
            rewards[config.SUNFLOWER_BONUS_TAPER_COUNT - 1],
            config.MIN_PLANT_SUNFLOWER_BONUS,
        )
        self.assertAlmostEqual(
            rewards[config.SUNFLOWER_BONUS_TAPER_COUNT],
            config.MIN_PLANT_SUNFLOWER_BONUS,
        )

    def test_replacing_a_plant_incurs_replacement_penalty(self):
        self.env._scene.plants.append(Peashooter(lane=0, pos=2))

        reward = self.place("sunflower", lane=0, pos=2)

        self.assertAlmostEqual(
            reward,
            config.PLANT_SUNFLOWER_BONUS - config.PLANT_REPLACEMENT_PENALTY,
        )

    def test_frontline_wallnut_and_arming_mine_rewards_require_lane_threats(self):
        self.env._scene.add_zombie(Zombie(lane=0, pos=8))
        wallnut_reward = self.place("wall-nut", lane=0, pos=5)
        empty_lane_wallnut_reward = self.place("wall-nut", lane=1, pos=5)
        self.env._scene.add_zombie(Zombie(lane=2, pos=5))
        mine_reward = self.place("potatomine", lane=2, pos=2)

        self.assertEqual(wallnut_reward, config.WALLNUT_FRONTLINE_BONUS)
        self.assertEqual(
            empty_lane_wallnut_reward,
            config.WALLNUT_EMPTY_LANE_PENALTY,
        )
        self.assertEqual(mine_reward, config.POTATO_MINE_ARMING_BONUS)


class CooldownObservationTests(unittest.TestCase):
    def test_observation_exposes_continuous_cooldown_fraction(self):
        env = PVZEnv_V2()
        try:
            plant_name = "sunflower"
            max_cooldown = (
                env.plant_deck[plant_name].COOLDOWN * config.FPS - 1
            )
            remaining = max_cooldown // 2
            env._scene.plant_cooldowns[plant_name] = remaining
            observation = env._get_obs()

            cooldown_start = 5 * config.N_LANES * config.LANE_LENGTH + 1
            cooldown_index = cooldown_start + env._plant_names.index(plant_name)

            self.assertEqual(observation.shape, env.observation_space.shape)
            self.assertEqual(len(observation), env.num_observations())
            self.assertAlmostEqual(
                observation[cooldown_index], remaining / max_cooldown
            )
            self.assertGreater(observation[cooldown_index], 0)
            self.assertLess(observation[cooldown_index], 1)
        finally:
            env.close()

    def test_observation_exposes_potato_mine_arming_progress(self):
        env = PVZEnv_V2()
        try:
            mine = Potatomine(lane=1, pos=3)
            env._scene.plants.append(mine)
            cell_index = mine.lane * config.LANE_LENGTH + mine.pos
            arming_grid_start = 4 * config.N_LANES * config.LANE_LENGTH
            max_arming_cooldown = (
                Potatomine.ATTACK_COOLDOWN * config.FPS - 1
            )

            observation = env._get_obs()
            arming_index = arming_grid_start + cell_index
            self.assertEqual(observation[arming_index], 0)

            mine.attack_cooldown = max_arming_cooldown // 2
            observation = env._get_obs()
            self.assertAlmostEqual(
                observation[arming_index],
                1 - mine.attack_cooldown / max_arming_cooldown,
            )

            mine.attack_cooldown = 0
            observation = env._get_obs()
            self.assertEqual(observation[arming_index], 1)
            self.assertEqual(observation.shape, env.observation_space.shape)
            self.assertEqual(len(observation), env.num_observations())
            self.assertTrue(env.observation_space.contains(observation))
        finally:
            env.close()


class GameplayDurationTests(unittest.TestCase):
    def test_terminal_step_reports_in_game_duration_in_seconds(self):
        env = PVZEnv_V2()
        try:
            env._scene._chrono = config.MAX_FRAMES

            _, _, terminated, truncated, info = env.step(0)

            self.assertTrue(terminated or truncated)
            self.assertEqual(
                info["gameplay_duration_seconds"],
                (config.MAX_FRAMES + 1) / config.FPS,
            )
            self.assertFalse(info["gameplay_died"])
        finally:
            env.close()

    def test_training_callback_aggregates_deaths_and_duration_per_window(self):
        callback = TrainingWindowMetricsCallback(interval=2)
        callback.num_timesteps = 2
        callback.locals = {
            "infos": [
                {
                    "gameplay_duration_seconds": 12.0,
                    "gameplay_died": True,
                }
            ]
        }

        self.assertTrue(callback._on_step())

        callback.num_timesteps = 3
        callback.locals = {
            "infos": [
                {
                    "gameplay_duration_seconds": 20.0,
                    "gameplay_died": False,
                }
            ]
        }
        self.assertTrue(callback._on_step())
        callback._on_training_end()

        self.assertEqual(
            callback.windows,
            [
                {
                    "window_start": 0,
                    "window_end": 2,
                    "dying_runs": 1,
                    "average_duration_seconds": 12.0,
                },
                {
                    "window_start": 2,
                    "window_end": 3,
                    "dying_runs": 0,
                    "average_duration_seconds": 20.0,
                },
            ],
        )

    def test_training_plots_are_saved_to_separate_files(self):
        with TemporaryDirectory() as temp_dir:
            death_path, duration_path = save_training_plots(
                [
                    {
                        "window_start": 0,
                        "window_end": 10_000,
                        "dying_runs": 3,
                        "average_duration_seconds": 12.5,
                    },
                    {
                        "window_start": 10_000,
                        "window_end": 20_000,
                        "dying_runs": 1,
                        "average_duration_seconds": 25.0,
                    },
                ],
                temp_dir,
            )

            self.assertEqual(
                death_path.name,
                "dying_runs_per_10000_timesteps.png",
            )
            self.assertEqual(
                duration_path.name,
                "average_run_duration_per_10000_timesteps.png",
            )
            for path in (death_path, duration_path):
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 0)


class A2CEnvironmentTests(unittest.TestCase):
    def test_environment_step_reward_is_clipped_after_skipped_frames(self):
        env = PVZEnv_V2()
        try:
            env._take_action = lambda action: 5

            def give_large_step_reward(additional_reward=0):
                env._scene.score = 7
                env._scene._chrono += 1

            env._scene.step = give_large_step_reward
            env._move_available = lambda: False

            _, reward, _, _, _ = env.step(0)

            self.assertEqual(reward, 10.0)
        finally:
            env.close()

    def test_a2c_wrapper_normalizes_pvz_observations(self):
        env = A2CMaskWrapper(PVZEnv_V2())
        try:
            observation, _ = env.reset(seed=0)

            self.assertTrue(env.observation_space.contains(observation))
            sun_index = 5 * config.N_LANES * config.LANE_LENGTH
            self.assertAlmostEqual(
                observation[sun_index],
                np.log1p(config.INITIAL_SUN_AMOUNT) / np.log1p(10_000),
            )
        finally:
            env.close()

    def test_full_board_does_not_hide_legal_replacement_actions(self):
        env = PVZEnv_V2()
        try:
            scene = env._scene
            scene.sun = config.INITIAL_SUN_AMOUNT
            for lane in range(config.N_LANES):
                for pos in range(config.LANE_LENGTH):
                    scene.plants.append(Wallnut(lane, pos))
                    scene.grid.add_obj(lane, pos)

            _, _, terminated, _, _ = env.step(4)

            self.assertFalse(terminated)
            self.assertLess(
                scene._chrono,
                config.FIRST_WAVE_DELAY_SECONDS * config.FPS,
            )
            self.assertTrue(env.mask_available_actions()[1:].any())
        finally:
            env.close()


class TrainingControlTests(unittest.TestCase):
    def test_stop_requires_q_then_y(self):
        callback = TrainingControlCallback()
        callback._interactive = True
        keys = iter(["q", "y"])
        callback._read_key = lambda wait=False: next(keys, None)

        self.assertFalse(callback._on_step())
        self.assertTrue(callback.stop_requested)

    def test_ctrl_q_does_not_stop_training(self):
        callback = TrainingControlCallback()
        callback._interactive = True
        keys = iter(["\x11", None])
        callback._read_key = lambda wait=False: next(keys, None)

        self.assertTrue(callback._on_step())
        self.assertFalse(callback.stop_requested)


class TrainingScheduleTests(unittest.TestCase):
    def test_entropy_coefficient_decays_linearly_and_clamps(self):
        self.assertAlmostEqual(entropy_coefficient(1.0), 0.03)
        self.assertAlmostEqual(entropy_coefficient(0.5), 0.0175)
        self.assertAlmostEqual(entropy_coefficient(0.0), 0.005)
        self.assertAlmostEqual(entropy_coefficient(-1.0), 0.005)

    def test_entropy_callback_updates_from_training_progress(self):
        from types import SimpleNamespace

        callback = EntropyCoefficientScheduleCallback(total_timesteps=1_000_000)
        callback.model = SimpleNamespace(num_timesteps=500_000, ent_coef=0.03)
        callback.num_timesteps = callback.model.num_timesteps

        self.assertTrue(callback._on_step())

        self.assertAlmostEqual(callback.model.ent_coef, 0.0175)

    def test_render_callback_keeps_best_episode_in_each_window(self):
        callback = RenderTrainingMilestonesCallback(interval=10_000)
        lower_reward_frames = [{"frame": 1}]
        higher_reward_frames = [{"frame": 2}]
        callback._record_episode(10, 5, lower_reward_frames)
        callback._record_episode(11, 12, higher_reward_frames)
        callback._finish_window(10_000)

        best_game = callback._milestone_games[-1]
        self.assertEqual(best_game["episode"], 11)
        self.assertEqual(best_game["reward"], 12)
        self.assertEqual(best_game["window_start"], 0)
        self.assertEqual(best_game["window_end"], 10_000)
        self.assertEqual(best_game["frames"], higher_reward_frames)

    def test_renderer_supports_legacy_sample_labels(self):
        label = _training_game_label(
            {"milestone": 10_000, "episode": 42, "frames": []}
        )
        current_label = _training_game_label(
            {
                "window_start": 10_000,
                "window_end": 20_000,
                "episode": 43,
                "reward": 25,
                "frames": [],
            }
        )

        self.assertEqual(label, "Checkpoint 10,000 | Training game #42")
        self.assertEqual(
            current_label,
            "Checkpoint 20,000 | Window 10,000-20,000 "
            "| Training game #43 | Reward 25",
        )

    def test_renderer_failure_does_not_stop_training_callback(self):
        class FailedRenderProcess:
            exitcode = 1

            def is_alive(self):
                return False

            def join(self):
                pass

        callback = RenderTrainingMilestonesCallback()
        callback._render_process = FailedRenderProcess()

        callback._collect_finished_render()

        self.assertIsNone(callback._render_process)


class WatchModelSelectionTests(unittest.TestCase):
    def test_best_checkpoint_is_preferred_and_final_can_be_selected(self):
        with TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            best_model = model_dir / "best_model.zip"
            final_model = model_dir / "maskable_ppo_pvz_final.zip"
            best_model.touch()
            final_model.touch()

            self.assertEqual(resolve_model_path(model_dir), best_model)
            self.assertEqual(
                resolve_model_path(model_dir, "final"), final_model
            )

    def test_missing_best_checkpoint_falls_back_to_final(self):
        with TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            final_model = model_dir / "maskable_ppo_pvz_final.zip"
            final_model.touch()

            self.assertEqual(resolve_model_path(model_dir), final_model)


if __name__ == "__main__":
    unittest.main()
