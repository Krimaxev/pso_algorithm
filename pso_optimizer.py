"""PSO, PSO с мутацией и отдельный популяционный поиск мутациями."""

import math
import numbers
import random

from evaluation_budget import EvaluationBudget
from particle import Particle


class PSOOptimizer:
    """Знакомые методы сохранены; все оценки идут через общий бюджет."""

    def __init__(
        self, objective_function, bounds, swarm_size=30,
        inertia=0.7, cognitive=1.5, social=1.5, seed=42,
        mutation_enabled=False, speed_threshold=0.08, mutation_strength=1.0,
        max_nfe=10000, method=None,
    ):
        if not callable(objective_function):
            raise TypeError("objective_function должна быть вызываемой")
        self.bounds = [tuple(map(float, pair)) for pair in bounds]
        if len(self.bounds) != 2 or any(
            len(pair) != 2 or not all(map(math.isfinite, pair)) or pair[0] >= pair[1]
            for pair in self.bounds
        ):
            raise ValueError("Нужны две пары конечных границ lower < upper")
        if isinstance(swarm_size, bool) or not isinstance(swarm_size, numbers.Integral) or swarm_size < 1:
            raise ValueError("swarm_size должен быть целым положительным числом")
        for name, value in (
            ("inertia", inertia), ("cognitive", cognitive), ("social", social),
            ("speed_threshold", speed_threshold), ("mutation_strength", mutation_strength),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} должен быть конечным неотрицательным числом")
        self.method = method or ("hybrid" if mutation_enabled else "pso")
        if self.method not in ("pso", "hybrid", "mutation"):
            raise ValueError("method: pso, hybrid или mutation")
        self.objective_function = objective_function
        self.budget = EvaluationBudget(objective_function, max_nfe)
        self.swarm_size = int(swarm_size)
        self.inertia, self.cognitive, self.social = inertia, cognitive, social
        self.mutation_enabled = self.method == "hybrid"
        self.speed_threshold = speed_threshold
        self.mutation_strength = mutation_strength
        # Раздельные потоки: мутация не расходует r1/r2 для движения PSO.
        self.rng = random.Random(seed)
        self.mutation_rng = random.Random(seed)
        self.particles = []
        self.global_best_position = None
        self.global_best_value = math.inf
        self.mutation_count = 0
        self.switches = []
        self.snapshots = []
        self.iterations_completed = 0
        self.initialize_swarm()

    def initialize_swarm(self):
        """Создаёт до swarm_size частиц, не превышая даже маленький бюджет."""
        if self.particles:
            raise RuntimeError("Для нового эксперимента создайте новый оптимизатор")
        for _ in range(min(self.swarm_size, self.budget.remaining)):
            position, velocity = [], []
            for lower, upper in self.bounds:
                position.append(self.rng.uniform(lower, upper))
                limit = 0.1 * (upper - lower)
                velocity.append(self.rng.uniform(-limit, limit))
            particle = Particle(position, velocity, self.budget.evaluate)
            self.particles.append(particle)
        self._sync_global_best()
        self._save_snapshot([])

    def calculate_velocity(self, particle):
        new_velocity = []
        for coordinate in range(len(particle.position)):
            r1, r2 = self.rng.random(), self.rng.random()
            inertia_part = self.inertia * particle.velocity[coordinate]
            cognitive_part = self.cognitive * r1 * (
                particle.best_position[coordinate] - particle.position[coordinate]
            )
            social_part = self.social * r2 * (
                self.global_best_position[coordinate] - particle.position[coordinate]
            )
            new_velocity.append(inertia_part + cognitive_part + social_part)
        return new_velocity

    def move_particle(self, particle, new_velocity):
        particle.velocity = new_velocity.copy()
        for coordinate in range(len(particle.position)):
            particle.position[coordinate] += particle.velocity[coordinate]

    def apply_bounds(self, particle):
        for coordinate, (lower, upper) in enumerate(self.bounds):
            if particle.position[coordinate] < lower:
                particle.position[coordinate] = lower
                particle.velocity[coordinate] = 0.0
            elif particle.position[coordinate] > upper:
                particle.position[coordinate] = upper
                particle.velocity[coordinate] = 0.0

    def gaussian_random(self):
        """Бокс — Мюллер: равномерные числа -> N(0, 1), без random.gauss."""
        u1 = 1.0 - self.mutation_rng.random()
        u2 = self.mutation_rng.random()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def mutate(self, particle):
        """Порог проверяется по новой скорости ДО обработки границ."""
        speed = math.sqrt(sum(value ** 2 for value in particle.velocity))
        if not self.mutation_enabled or speed >= self.speed_threshold:
            return False
        for coordinate in range(len(particle.position)):
            particle.position[coordinate] += self.mutation_strength * self.gaussian_random()
            particle.velocity[coordinate] = 0.0
        self.mutation_count += 1
        return True

    def update_bests(self, particle, current_value):
        """Оценка уже вычислена: повторного вызова f здесь нет."""
        if current_value < particle.best_value:
            particle.best_value = current_value
            particle.best_position = particle.position.copy()

    def _sync_global_best(self):
        self.global_best_position = self.budget.best_position.copy()
        self.global_best_value = self.budget.best_value

    def _save_snapshot(self, mutated_indices):
        self.snapshots.append({
            "iteration": self.iterations_completed,
            "nfe": self.budget.nfe,
            "positions": [p.position.copy() for p in self.particles],
            "best_position": self.global_best_position.copy(),
            "best_value": self.global_best_value,
            "mutations": self.mutation_count,
            "mutated_indices": list(mutated_indices),
        })

    def _mutation_step(self, count):
        """Отдельная база: гауссова мутация + жадное сохранение улучшений.

        Нет инерции и притяжения к pbest/gbest. Это самостоятельное
        применение оператора мутации, а не полный генетический алгоритм.
        """
        indices = []
        for index, particle in enumerate(self.particles[:count]):
            previous_position = particle.position.copy()
            for coordinate in range(2):
                particle.position[coordinate] += self.mutation_strength * self.gaussian_random()
            particle.velocity = [0.0, 0.0]
            self.apply_bounds(particle)
            value = self.budget.evaluate(particle.position, stage="mutation")
            if value < particle.best_value:
                self.update_bests(particle, value)
            else:
                particle.position = previous_position
            self.mutation_count += 1
            indices.append(index)
        return indices

    def step(self):
        """Один полный либо последний неполный шаг, строго в пределах NFE."""
        count = min(len(self.particles), self.budget.remaining)
        if count == 0:
            return False
        mutated_indices = []
        if self.method == "mutation":
            mutated_indices = self._mutation_step(count)
        else:
            # Все скорости используют один gbest, сохранённый в начале шага.
            velocities = [self.calculate_velocity(p) for p in self.particles[:count]]
            for index, (particle, velocity) in enumerate(zip(self.particles, velocities)):
                self.move_particle(particle, velocity)
                mutated = self.mutate(particle)
                if mutated:
                    mutated_indices.append(index)
                    self.switches.append({
                        "nfe": self.budget.nfe + 1,
                        "particle": index,
                        "from": "pso",
                        "to": "mutation",
                    })
                self.apply_bounds(particle)
                stage = "mutation" if mutated else "pso"
                value = self.budget.evaluate(particle.position, stage=stage)
                self.update_bests(particle, value)
        self._sync_global_best()
        self.iterations_completed += 1
        self._save_snapshot(mutated_indices)
        return True

    def optimize(self, iterations=None):
        """Расходует бюджет; времени/рисунков нет. iterations — учебный режим."""
        if iterations is not None and (
            isinstance(iterations, bool) or not isinstance(iterations, numbers.Integral)
            or iterations < 0
        ):
            raise ValueError("iterations должен быть целым неотрицательным числом")
        completed = 0
        while self.budget.remaining and (iterations is None or completed < iterations):
            self.step()
            completed += 1
        # Прежние атрибуты оставлены для понимания и совместимости.
        self.best_value_history = [frame["best_value"] for frame in self.snapshots]
        self.position_history = [frame["positions"] for frame in self.snapshots]
        self.global_best_history = [frame["best_position"] for frame in self.snapshots]
        self.mutation_count_history = [frame["mutations"] for frame in self.snapshots]
        return self.global_best_position.copy(), self.global_best_value

    def result(self):
        return {
            "x": self.global_best_position.copy(),
            "f": self.global_best_value,
            "nfe": self.budget.nfe,
            "history": self.budget.history.copy(),
            "best_positions": [p.copy() for p in self.budget.best_position_history],
            "switches": list(self.switches),
            "snapshots": list(self.snapshots),
            "mutation_count": self.mutation_count,
            "allocation": self.budget.stage_counts.copy(),
            "method": self.method,
        }

