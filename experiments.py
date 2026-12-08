"""Серии запусков, время и таблицы. В оптимизаторе этих действий нет."""

import csv
import json
import math
import platform
import statistics
import time
from pathlib import Path

from functions import BOUNDS, EXACT_MINIMUM, EXACT_VALUE, easom
from optimizer import optimize

METHODS = ("pso", "mutation", "hybrid")
LABELS = {
    "pso": "PSO без мутации",
    "mutation": "Только гауссовы мутации",
    "hybrid": "PSO с мутацией",
}
PARAMETERS = {
    "swarm_size": 30, "inertia": 0.7, "cognitive": 1.5, "social": 1.5,
    "speed_threshold": 0.08, "mutation_strength": 1.0,
}
TOLERANCE = 1e-4


def run_one(method="hybrid", seed=42, max_nfe=10000):
    # Измеряем весь вызов optimize, включая создание роя, без графиков/файлов.
    start = time.perf_counter()
    result = optimize(easom, BOUNDS, max_nfe, seed, method=method, **PARAMETERS)
    elapsed = time.perf_counter() - start
    return {
        "method": method,
        "seed": seed,
        "x1": result["x"][0],
        "x2": result["x"][1],
        "f": result["f"],
        "error": abs(result["f"] - EXACT_VALUE),
        "distance": math.dist(result["x"], EXACT_MINIMUM),
        "nfe": result["nfe"],
        "seconds": elapsed,
        "mutations": result["mutation_count"],
        "success": abs(result["f"] - EXACT_VALUE) <= TOLERANCE,
        "result": result,
    }


def summarize(records):
    rows = []
    for method in METHODS:
        selected = [row for row in records if row["method"] == method]
        rows.append({
            "method": method,
            "runs": len(selected),
            "best_f": min(row["f"] for row in selected),
            "worst_f": max(row["f"] for row in selected),
            "mean_error": statistics.mean(row["error"] for row in selected),
            "median_error": statistics.median(row["error"] for row in selected),
            "successes": sum(row["success"] for row in selected),
            "success_rate": statistics.mean(row["success"] for row in selected),
            "mean_seconds": statistics.mean(row["seconds"] for row in selected),
            "mean_nfe": statistics.mean(row["nfe"] for row in selected),
            "mean_mutations": statistics.mean(row["mutations"] for row in selected),
        })
    return rows


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(records, summary, output_dir, max_nfe):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ("seed", "x1", "x2", "f", "error", "distance", "nfe", "seconds", "mutations", "success")
    for method in METHODS:
        rows = [{key: row[key] for key in columns} for row in records if row["method"] == method]
        _write_csv(output_dir / f"runs_{method}.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    data = {
        "metadata": {
            "bounds": BOUNDS, "max_nfe": max_nfe, "tolerance": TOLERANCE,
            "parameters": PARAMETERS, "seeds": sorted({row["seed"] for row in records}),
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor(), "timer": "perf_counter around optimize",
        },
        "summary": summary,
        "runs": records,
    }
    (output_dir / "results.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )

    lines = [
        "# Результаты варианта 15", "",
        f"Область: {BOUNDS}; общий бюджет каждого запуска: {max_nfe} NFE.",
        f"Успех: |f(x) + 1| <= {TOLERANCE}. Время включает инициализацию и поиск.", "",
        "Третий метод — самостоятельный поиск гауссовыми мутациями с жадным",
        "сохранением улучшений, а не полный генетический алгоритм.", "",
    ]
    metrics = [
        ("Лучшее f", "best_f"), ("Худшее f", "worst_f"),
        ("Средняя ошибка", "mean_error"), ("Медианная ошибка", "median_error"),
        ("Доля успехов", "success_rate"), ("Среднее время, с", "mean_seconds"),
        ("Среднее NFE", "mean_nfe"), ("Среднее число мутаций", "mean_mutations"),
    ]
    lines += ["## Сравнение", "", "| Метрика | " + " | ".join(LABELS[m] for m in METHODS) + " |",
              "|---|---:|---:|---:|"]
    for label, key in metrics:
        lines.append("| " + label + " | " + " | ".join(f"{row[key]:.8g}" for row in summary) + " |")
    for method in METHODS:
        lines += ["", f"## {LABELS[method]}", "",
                  "| Seed | x1 | x2 | f | Ошибка | NFE | Время, с |",
                  "|---:|---:|---:|---:|---:|---:|---:|"]
        for row in records:
            if row["method"] == method:
                lines.append(
                    f"| {row['seed']} | {row['x1']:.10g} | {row['x2']:.10g} | "
                    f"{row['f']:.12g} | {row['error']:.6g} | {row['nfe']} | {row['seconds']:.6g} |"
                )
    (output_dir / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def compare_algorithms(runs=30, max_nfe=10000, output_dir="results"):
    if not isinstance(runs, int) or runs < 1:
        raise ValueError("runs должен быть целым положительным числом")
    records = []
    for seed in range(runs):
        for method in METHODS:
            row = run_one(method, seed, max_nfe)
            records.append(row)
            print(f"seed={seed:2} {method:8} error={row['error']:.6e} NFE={row['nfe']}")
    summary = summarize(records)
    save_results(records, summary, output_dir, max_nfe)
    for row in summary:
        print(
            f"{LABELS[row['method']]}: {row['successes']}/{row['runs']}, "
            f"средняя ошибка={row['mean_error']:.6e}, "
            f"NFE={row['mean_nfe']:.0f}, время={row['mean_seconds']:.4f} с"
        )
    return records

