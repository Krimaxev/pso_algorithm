"""Функция варианта 15; точный минимум нужен только для проверки."""

import math

BOUNDS = [(-100.0, 100.0), (-100.0, 100.0)]
EXACT_MINIMUM = [math.pi, math.pi]
EXACT_VALUE = -1.0


def easom(position):
    x, y = position
    distance_squared = (x - math.pi) ** 2 + (y - math.pi) ** 2
    return -math.cos(x) * math.cos(y) * math.exp(-distance_squared)

