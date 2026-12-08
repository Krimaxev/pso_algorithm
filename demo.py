"""Графики и анимация. Эти вычисления не входят в поисковый бюджет NFE."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from experiments import LABELS, METHODS, TOLERANCE
from functions import BOUNDS, EXACT_MINIMUM, easom

COLORS = {"pso": "tab:blue", "mutation": "tab:green", "hybrid": "tab:orange"}
STYLES = {"pso": "-", "mutation": ":", "hybrid": "--"}
DISPLAY_FLOOR = 1e-16


def _grid(bounds, size=201):
    xs = [bounds[0][0] + (bounds[0][1] - bounds[0][0]) * i / (size - 1) for i in range(size)]
    ys = [bounds[1][0] + (bounds[1][1] - bounds[1][0]) * i / (size - 1) for i in range(size)]
    return xs, ys, [[easom([x, y]) for x in xs] for y in ys]


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def plot_comparison(records, output_dir="results", show=False):
    """Сходимость по NFE, ошибки, боксплоты, траектории и события мутации."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    fig, ax = plt.subplots(figsize=(9, 5))
    figures.append(fig)
    for method in METHODS:
        group = [row for row in records if row["method"] == method]
        nfe = len(group[0]["result"]["history"])
        errors = [
            max(DISPLAY_FLOOR, sum(abs(row["result"]["history"][i] + 1) for row in group) / len(group))
            for i in range(nfe)
        ]
        ax.plot(range(1, nfe + 1), errors, label=LABELS[method], color=COLORS[method], linestyle=STYLES[method])
    ax.set(xlabel="Вычисления функции, NFE", ylabel="Средняя ошибка |f + 1|", title="Сходимость: среднее по запускам")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    _finish(fig, output_dir / "convergence.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    figures.append(fig)
    for method, marker in zip(METHODS, ("o", "^", "s")):
        group = [row for row in records if row["method"] == method]
        ax.scatter([row["seed"] for row in group], [max(DISPLAY_FLOOR, row["error"]) for row in group],
                   color=COLORS[method], marker=marker, label=LABELS[method])
    ax.axhline(TOLERANCE, color="gray", linestyle=":", label="Порог успеха 0.0001")
    ax.set(xlabel="Seed", ylabel="Итоговая ошибка |f + 1|", title="Точность отдельных запусков")
    ax.set_yscale("log")
    ax.grid(alpha=0.25)
    ax.legend()
    _finish(fig, output_dir / "final_errors.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    figures.append(fig)
    # Нули заменены ТОЛЬКО в изображении: в таблицах остаются точные ошибки.
    data = [[max(DISPLAY_FLOOR, row["error"]) for row in records if row["method"] == method] for method in METHODS]
    boxes = ax.boxplot(data, patch_artist=True)
    for patch, method in zip(boxes["boxes"], METHODS):
        patch.set_facecolor(COLORS[method])
        patch.set_alpha(0.35)
    ax.set_xticks([1, 2, 3], [LABELS[m] for m in METHODS])
    ax.set_yscale("log")
    ax.axhline(TOLERANCE, color="gray", linestyle=":")
    ax.set(ylabel="Итоговая ошибка |f + 1|", title="Распределение ошибок (нули показаны как 1e−16)")
    ax.grid(axis="y", alpha=0.25)
    _finish(fig, output_dir / "boxplots.png")

    # Берём один заранее определённый seed для траекторий и переключений.
    selected_seed = min(row["seed"] for row in records)
    xs, ys, surface = _grid(BOUNDS)
    zoom_bounds = [(-2.0, 8.0), (-2.0, 8.0)]
    zoom_xs, zoom_ys, zoom_surface = _grid(zoom_bounds)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    figures.append(fig)
    for column, method in enumerate(METHODS):
        row = next(row for row in records if row["method"] == method and row["seed"] == selected_seed)
        result = row["result"]
        path = []
        for point in result["best_positions"]:
            if not path or point != path[-1]:
                path.append(point)
        for row_index, (grid_x, grid_y, grid_z, limits) in enumerate((
            (xs, ys, surface, BOUNDS),
            (zoom_xs, zoom_ys, zoom_surface, zoom_bounds),
        )):
            ax = axes[row_index, column]
            ax.contourf(grid_x, grid_y, grid_z, levels=[-1, -0.5, -0.1, -0.01, 0, 0.01, 0.1, 1], cmap="viridis")
            ax.plot([p[0] for p in path], [p[1] for p in path], "o-", color="white", markersize=2, linewidth=1)
            ax.scatter(*EXACT_MINIMUM, marker="x", color="red", s=55, label="Точный минимум")
            ax.scatter(*result["x"], marker="*", color="orange", edgecolors="black", s=100, label="Найденная точка")
            title = f"{LABELS[method]}\nseed={selected_seed}, ошибка={row['error']:.2e}" if row_index == 0 else "Увеличение области минимума"
            ax.set(xlim=limits[0], ylim=limits[1], xlabel="x", ylabel="y", title=title)
            ax.set_aspect("equal")
            if row_index == 0:
                ax.legend(loc="lower left")
    _finish(fig, output_dir / "trajectories.png")

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    figures.append(fig)
    for method in METHODS:
        row = next(row for row in records if row["method"] == method and row["seed"] == selected_seed)
        history = row["result"]["history"]
        axes[0].plot(range(1, len(history) + 1), [max(DISPLAY_FLOOR, abs(v + 1)) for v in history],
                     label=LABELS[method], color=COLORS[method], linestyle=STYLES[method])
        if method == "hybrid":
            events = [event["nfe"] for event in row["result"]["switches"]]
            axes[1].vlines(events, 0, 1, color=COLORS[method], alpha=0.25, linewidth=0.5)
    axes[0].set_yscale("log")
    axes[0].set(ylabel="Ошибка |f + 1|", title=f"Сходимость и моменты мутации в гибриде: seed={selected_seed}")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].set(xlabel="Вычисления функции, NFE", ylabel="Мутации", yticks=[])
    _finish(fig, output_dir / "mutation_events.png")
    if show:
        plt.show(block=True)
    else:
        for fig in figures:
            plt.close(fig)


def animate_swarm(result, interval=100):
    """Воспроизводит snapshots, не перезапуская оптимизацию."""
    fig, ax = plt.subplots(figsize=(8, 7))
    xs, ys, surface = _grid(BOUNDS)
    background = ax.imshow(surface, extent=(*BOUNDS[0], *BOUNDS[1]), origin="lower", cmap="viridis", vmin=-1, vmax=1)
    fig.colorbar(background, ax=ax, label="f(x, y)", shrink=0.8)
    particles = ax.scatter([], [], color="white", edgecolors="black", s=32, label="Частицы", zorder=3)
    mutated = ax.scatter([], [], color="magenta", marker="D", s=45, label="Мутация в этом кадре", zorder=4)
    leader = ax.scatter([], [], color="orange", marker="*", edgecolors="black", s=160, label="Рекорд роя", zorder=5)
    ax.scatter(*EXACT_MINIMUM, color="red", marker="x", s=75, label="Точный минимум", zorder=6)
    ax.set(xlim=BOUNDS[0], ylim=BOUNDS[1], xlabel="x", ylabel="y", aspect="equal")
    ax.legend(loc="upper left")
    title = ax.set_title("")
    fig.tight_layout()

    def update(index):
        frame = result["snapshots"][index]
        particles.set_offsets(frame["positions"])
        leader.set_offsets([frame["best_position"]])
        marked = [frame["positions"][i] for i in frame["mutated_indices"]]
        # Список [(nan, nan)] сохраняет требуемую форму и скрывает маркер.
        mutated.set_offsets(marked if marked else [[math.nan, math.nan]])
        title.set_text(
            f"{LABELS[result['method']]} · шаг {frame['iteration']} · NFE {frame['nfe']}\n"
            f"Лучшее f = {frame['best_value']:.8f} · мутаций {frame['mutations']}"
        )
        return particles, mutated, leader, title

    return FuncAnimation(fig, update, frames=len(result["snapshots"]), init_func=lambda: update(0),
                         interval=interval, repeat=False, blit=False)

