"""Состояние одной частицы; оптимизацию этот класс не выполняет."""


class Particle:
    def __init__(self, position, velocity, objective_function):
        self.position = list(position)
        self.velocity = list(velocity)
        self.best_position = self.position.copy()
        self.best_value = objective_function(self.position)

