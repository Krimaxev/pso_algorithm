"""Запуск сравнения, одиночного поиска или анимации из PyCharm/терминала."""

import argparse
import json
from pathlib import Path

from experiments import compare_algorithms, run_one
from functions import easom  # Оставлен доступным как main.easom для старых примеров.


def main():
    parser = argparse.ArgumentParser(description="Вариант 15: PSO + гауссова мутация")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--max-nfe", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--method", choices=("pso", "mutation", "hybrid"), default="hybrid")
    parser.add_argument("--single", action="store_true", help="один поиск без графиков")
    parser.add_argument("--animate", action="store_true", help="один поиск и анимация")
    parser.add_argument("--show", action="store_true", help="открыть графики сравнения")
    parser.add_argument("--no-plots", action="store_true", help="только расчёты и таблицы")
    parser.add_argument("--output", default=str(Path(__file__).parent / "results"))
    args = parser.parse_args()
    if args.single or args.animate:
        row = run_one(args.method, args.seed, args.max_nfe)
        print(json.dumps({key: value for key, value in row.items() if key != "result"}, ensure_ascii=False, indent=2))
        if args.animate:
            import matplotlib.pyplot as plt
            from demo import animate_swarm
            animation = animate_swarm(row["result"])
            plt.show(block=True)
            return animation  # Ссылка живёт до закрытия окна.
    else:
        records = compare_algorithms(args.runs, args.max_nfe, args.output)
        if not args.no_plots:
            from demo import plot_comparison
            plot_comparison(records, args.output, show=args.show)
        print(f"Таблицы и результаты: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

