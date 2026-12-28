"""Regression checks for the environment, policies and experiment measurements."""

import io
import json
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import benchmark
import discount_sweep
import visualize
from DP import DynamicProgramming
from MDP import build_default_balloon_mdp as make
from Qlearning import QLearning
from VI import ValueIteration


def setUpModule():
    torch.set_num_threads(1)


class NavigationTests(unittest.TestCase):
    def test_model_matches_sampler_before_timeout(self):
        env = make(discount=0.9)
        for state in range(env.nStates):
            for action in range(env.nActions):
                env.reset()
                env.current_state = state
                nxt, reward, done = env.step(action)
                expected = torch.zeros(env.nStates)
                expected[nxt] = 1
                self.assertTrue(torch.equal(env.P[state, action], expected))
                self.assertEqual(env.R[state, action].item(), reward)
                self.assertEqual(done, env.is_goal(nxt))

    def test_floor_wind_and_timeout(self):
        env = make(discount=0.9)
        env.reset()
        self.assertEqual(env.step(1), (env.coord_to_state(2, 0), -5, False))
        env.reset()
        for _ in range(49):
            self.assertFalse(env.step(0)[2])
        self.assertEqual(env.step(0)[1:], (-20, True))
        self.assertEqual(env.reset(), env.initial_state)
        self.assertEqual(env.episode_step_count, 0)

    def test_dp_changes_action_at_same_state(self):
        env = make(horizon=7)
        pi, values = DynamicProgramming(env).dynamicProgramming()
        self.assertEqual(pi[:2, env.initial_state].tolist(), [1, 0])
        self.assertEqual(values[0, env.initial_state], 6)
        self.assertEqual(benchmark.rollout(env, pi)["steps"], 7)

    def test_dp_routes(self):
        for h, steps, total in [(5, 5, -5), (9, 7, 6), (15, 14, 7)]:
            env = make(horizon=h)
            pi, v = DynamicProgramming(env).dynamicProgramming()
            row = benchmark.rollout(env, pi)
            self.assertEqual((row["steps"], row["total_return"]), (steps, total))
            self.assertEqual(row["goal"], h >= 7)
            self.assertEqual(v[0, env.initial_state], total)

    def test_vi_differs_at_start_only(self):
        env, _, pi, reach, idx = benchmark.reference(0.9)
        other = benchmark.reference(0.99)[2]
        self.assertEqual((len(reach), len(idx)), (20, 19))
        self.assertEqual([s for s in idx if pi[s] != other[s]], [env.initial_state])
        self.assertEqual(
            [benchmark.rollout(env, p)["steps"] for p in (pi, other)], [7, 14]
        )

    def test_vi_stopping_rule(self):
        for gamma, count in [(0.9, 45), (0.99, 460), (0.999, 4607)]:
            env = make(discount=gamma)
            solver = ValueIteration(env)
            q = torch.zeros_like(env.R)
            reach = visualize._reachable_states(env)
            for k in range(1, 16):
                new = solver.valueIterationStep(q)
                self.assertEqual((new - q)[reach].abs().max() <= 0.01, k == 15)
                q = new
            _, _, updates, change = solver.valueIteration(torch.zeros_like(q))
            self.assertEqual(updates, count)
            self.assertLessEqual(change, 0.01)

    def test_discount_crossings(self):
        paths = discount_sweep.routes()
        roots = discount_sweep.crossings(paths)
        self.assertEqual([round(r, 8) for r in roots], [0.87007407, 0.98511648])
        self.assertEqual(
            [g for g in discount_sweep.GRID if discount_sweep.gap(paths, g) > 0],
            [i / 1000 for i in range(871, 986)],
        )

    def test_bootstrap_only_before_episode_end(self):
        env = make(discount=0.9)
        agent = QLearning(env)
        q = torch.zeros_like(env.R)
        q[1, 1] = 10
        for action, done, expected in [(0, False, 4), (1, True, -0.5)]:
            agent.qLearningUpdate(q, 0, action, -1, 1, done, 0.5)
            self.assertEqual(q[0, action], expected)

    def test_metric_logging_does_not_change_training(self):
        env, target, ref, _, _ = benchmark.reference(0.9)
        initial = torch.zeros_like(env.R)
        q, pi, returns = QLearning(env, seed=13).qLearning(initial, num_episodes=33)
        logged = visualize.train_qlearning_with_metrics(
            env, target, ref, num_episodes=33, log_every=10, seed=13
        )
        self.assertEqual(initial.count_nonzero(), 0)
        self.assertEqual(logged["logged_episodes"], [0, 10, 20, 30, 33])
        self.assertTrue(torch.equal(logged["Q"], q))
        self.assertTrue(torch.equal(logged["pi"], pi))
        self.assertEqual(logged["episode_rewards"], returns)

    def test_all_plots_receive_requested_seed(self):
        with (
            TemporaryDirectory() as folder,
            ExitStack() as stack,
            redirect_stdout(io.StringIO()),
        ):
            for plot in (
                "plot_environment",
                "run_dp_horizon_sweep",
                "run_dp_time_slices",
                "run_vi_propagation",
                "run_vi_discount_sweep",
            ):
                stack.enter_context(patch.object(visualize, plot))
            train = stack.enter_context(
                patch.object(visualize, "run_qlearning_experiments")
            )
            with patch.object(
                sys, "argv", ["visualize.py", "--seed", "42", "--save-dir", folder]
            ):
                visualize.main()
            self.assertEqual(train.call_args.kwargs["seed"], 42)

    def test_archived_settings_and_reuse(self):
        data = json.loads(discount_sweep.ARCHIVE.read_text())
        grid = data[5]["results"]
        self.assertEqual(len(grid), 25)
        self.assertEqual(
            {(r["alpha"], r["strategy"]) for r in grid},
            {(a, e) for a in benchmark.ALPHAS for e in benchmark.EPS},
        )
        self.assertEqual(data[3]["results"], data[6]["results"][:3])
        for row in data[3]["results"]:
            self.assertIn(row, grid)

    def test_benchmark_rejects_existing_output(self):
        with TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            (Path(folder) / "dp").mkdir()
            with self.assertRaises(SystemExit) as error:
                benchmark.main(["planning", "--output", folder])
            self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
