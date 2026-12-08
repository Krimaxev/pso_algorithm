"""Проверки бюджета, воспроизводимости, состояния и контракта задания.

Запуск: python -m unittest -v test_optimizer
"""

import math
import unittest

import numpy as np

from functions import BOUNDS, easom
from optimizer import optimize
from pso_optimizer import PSOOptimizer


class OptimizerTests(unittest.TestCase):
    def test_easom_minimum(self):
        self.assertEqual(easom([math.pi, math.pi]), -1.0)

    def test_exact_budget_and_history_for_all_modes(self):
        # Неполные рой и последняя итерация — важные пограничные случаи.
        for mode in ("pso", "mutation", "hybrid"):
            for limit in (1, 2, 29, 30, 31, 59, 60, 61, 10000):
                with self.subTest(mode=mode, limit=limit):
                    values = []
                    positions = []

                    def function(x):
                        self.assertIsInstance(x, np.ndarray)
                        self.assertEqual(x.shape, (2,))
                        self.assertTrue(np.all(x >= -100) and np.all(x <= 100))
                        value = easom(x)
                        values.append(value)
                        positions.append(list(x))
                        return value

                    result = optimize(function, BOUNDS, limit, 42, method=mode)
                    self.assertEqual(len(values), limit)
                    self.assertEqual(result["nfe"], limit)
                    self.assertEqual(len(result["history"]), limit)
                    self.assertEqual(sum(result["allocation"].values()), limit)
                    running_minimum = math.inf
                    for index, value in enumerate(values):
                        running_minimum = min(running_minimum, value)
                        self.assertEqual(result["history"][index], running_minimum)
                        self.assertAlmostEqual(easom(result["best_positions"][index]), running_minimum)
                    self.assertEqual(result["f"], min(values))
                    self.assertIn(result["x"], positions)

    def test_reproducibility_including_trajectories(self):
        for mode in ("pso", "mutation", "hybrid"):
            self.assertEqual(
                optimize(easom, BOUNDS, 170, 4, method=mode),
                optimize(easom, BOUNDS, 170, 4, method=mode),
            )

    def test_same_initial_population_for_all_modes(self):
        results = [optimize(easom, BOUNDS, 60, 6, method=mode) for mode in ("pso", "mutation", "hybrid")]
        self.assertEqual(results[0]["snapshots"][0], results[1]["snapshots"][0])
        self.assertEqual(results[0]["snapshots"][0], results[2]["snapshots"][0])

    def test_default_entry_point_is_hybrid(self):
        self.assertEqual(optimize(easom, BOUNDS, 31, 42)["method"], "hybrid")

    def test_snapshot_copies_and_records_are_consistent(self):
        instance = PSOOptimizer(easom, BOUNDS, max_nfe=100, mutation_enabled=True)
        original = [p.position.copy() for p in instance.particles]
        instance.optimize()
        self.assertEqual(instance.snapshots[0]["positions"], original)
        for frame in instance.snapshots:
            self.assertEqual(frame["best_value"], instance.budget.history[frame["nfe"] - 1])
        result = instance.result()
        before = instance.global_best_position.copy()
        result["x"][0] += 1
        self.assertEqual(instance.global_best_position, before)
        self.assertTrue(all(p.position is not p.best_position for p in instance.particles))

    def test_no_evaluations_after_exhaustion(self):
        calls = []
        instance = PSOOptimizer(lambda x: calls.append(list(x)) or easom(x), BOUNDS, max_nfe=31)
        instance.optimize()
        self.assertFalse(instance.step())
        instance.optimize()
        self.assertEqual(len(calls), 31)

    def test_sync_global_best_within_step(self):
        instance = PSOOptimizer(easom, BOUNDS, max_nfe=60)
        original = instance.global_best_position.copy()
        calculate = instance.calculate_velocity
        observed = []

        def checked(particle):
            observed.append(instance.global_best_position.copy())
            return calculate(particle)

        instance.calculate_velocity = checked
        instance.step()
        self.assertEqual(observed, [original] * 30)

    def test_mutation_does_not_consume_pso_random_stream(self):
        a = PSOOptimizer(easom, BOUNDS, seed=5, max_nfe=60)
        b = PSOOptimizer(easom, BOUNDS, seed=5, max_nfe=60, mutation_enabled=True, speed_threshold=1e6)
        a.step()
        b.step()
        self.assertEqual(a.rng.getstate(), b.rng.getstate())
        self.assertEqual(b.mutation_count, 30)
        self.assertEqual(len(b.switches), 30)

    def test_mutation_preserves_personal_record(self):
        instance = PSOOptimizer(easom, BOUNDS, mutation_enabled=True)
        p = instance.particles[0]
        p.position = [3.0, 3.0]
        p.velocity = [0.03, 0.04]  # Длина 0.05 < порога 0.08.
        p.best_position = [math.pi, math.pi]
        p.best_value = -1.0
        instance.gaussian_random = lambda: 2.0
        self.assertTrue(instance.mutate(p))
        self.assertEqual(p.position, [5.0, 5.0])
        self.assertEqual(p.velocity, [0.0, 0.0])
        self.assertEqual(p.best_position, [math.pi, math.pi])
        self.assertEqual(p.best_value, -1.0)

    def test_bounds_zero_only_violating_velocity(self):
        instance = PSOOptimizer(easom, BOUNDS)
        p = instance.particles[0]
        p.position, p.velocity = [101.0, 4.0], [2.0, -1.0]
        instance.apply_bounds(p)
        self.assertEqual(p.position, [100.0, 4.0])
        self.assertEqual(p.velocity, [0.0, -1.0])

    def test_invalid_inputs(self):
        for limit in (0, -1, True, 1.5, 10001):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                optimize(easom, BOUNDS, limit, 1)
        for parameters in ({"swarm_size": 0}, {"mutation_strength": -1}, {"inertia": math.nan}):
            with self.assertRaises(ValueError):
                optimize(easom, BOUNDS, 31, 1, **parameters)
        with self.assertRaises(NotImplementedError):
            optimize(easom, BOUNDS, 31, 1, constraints=[lambda x: x[0]])
        with self.assertRaises(ValueError):
            optimize(lambda x: math.nan, BOUNDS, 31, 1)


if __name__ == "__main__":
    unittest.main()

