"""Интерфейс по заданию. Импорт не запускает эксперименты и графики."""

from pso_optimizer import PSOOptimizer


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Возвращает dict(x, f, nfe, history, switches, snapshots, ...).

    f получает numpy.ndarray формы (2,). Счётчик включает инициализацию.
    history[k] — лучший результат после k+1 вычислений функции.
    Вариант 15 не имеет ограничений g(x) <= 0.
    """
    if constraints is not None and len(constraints) > 0:
        raise NotImplementedError("Вариант 15 не обрабатывает дополнительные ограничения")
    method = params.pop("method", None)
    # optimize без явного method запускает именно гибрид варианта 15.
    if method is None:
        method = "hybrid" if params.pop("mutation_enabled", True) else "pso"
    else:
        params.pop("mutation_enabled", None)
    optimizer = PSOOptimizer(
        f, bounds, max_nfe=max_nfe, seed=seed, method=method, **params
    )
    optimizer.optimize()
    return optimizer.result()

