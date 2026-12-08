"""Единственное место, в котором алгоритм вызывает целевую функцию."""

import math
import numbers

import numpy as np


class EvaluationBudget:
    def __init__(self, function, max_nfe):
        if isinstance(max_nfe, bool) or not isinstance(max_nfe, numbers.Integral):
            raise ValueError("max_nfe должен быть целым положительным числом")
        if not 1 <= max_nfe <= 10000:
            raise ValueError("По заданию max_nfe должен быть в пределах 1..10000")
        self.function = function
        self.max_nfe = int(max_nfe)
        self.nfe = 0
        self.best_position = None
        self.best_value = math.inf
        self.history = []
        self.best_position_history = []
        self.stage_counts = {"initialization": 0, "pso": 0, "mutation": 0}

    @property
    def remaining(self):
        return self.max_nfe - self.nfe

    def evaluate(self, position, stage="initialization"):
        if self.remaining == 0:
            raise RuntimeError("Бюджет вычислений исчерпан")
        # NumPy нужен только для интерфейса f(np.ndarray shape (2,)).
        # Сам поиск, скорости и мутации реализованы списками и циклами.
        argument = np.array(position, dtype=float, copy=True)
        self.nfe += 1
        self.stage_counts[stage] += 1
        value = float(self.function(argument))
        if not math.isfinite(value):
            raise ValueError("Целевая функция должна возвращать конечное число")
        if self.best_position is None or value < self.best_value:
            self.best_value = value
            self.best_position = list(position)
        # Одна запись на КАЖДОЕ вычисление, включая начальную популяцию.
        self.history.append(self.best_value)
        self.best_position_history.append(self.best_position.copy())
        return value

