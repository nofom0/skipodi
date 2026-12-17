"""Сводка журналов cuda-bench для итогового отчёта."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


CONFIGS = {
    ("seq", 1, 1, 0): "Последовательная",
    ("omp", 1, 160, 0): "OpenMP 160",
    ("mpi", 20, 1, 0): "MPI 20",
    ("hyb", 20, 8, 0): "MPI+OpenMP 20×8",
    ("mpi_cuda", 1, 1, 1): "MPI+CUDA 1 GPU",
    ("mpi_cuda", 2, 1, 2): "MPI+CUDA 2 GPU",
}
PHASES = (
    "setup", "init", "apply", "update", "direction", "pack", "reduce", "d2h",
    "h2d", "halo", "collective", "norms", "cleanup", "mpi_finalize",
)


def fields(line):
    return dict(field.split("=", 1) for field in line.split() if "=" in field)


def read_log(path):
    metadata = summary = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("benchmark_group="):
            metadata = fields(line)
        elif line.startswith(("threads=", "procs=")) and " normE=" in line:
            if summary is not None:
                raise ValueError(f"{path}: нет профиля для предыдущего запуска")
            summary = fields(line)
        elif line.startswith("profile="):
            profile = fields(line)
            if not metadata or not summary or any(profile[k] != summary[k] for k in ("M", "N")):
                raise ValueError(f"{path}: профиль без соответствующего результата")
            key = (profile["profile"], *(int(profile[k]) for k in ("procs", "threads", "gpus")))
            if key not in CONFIGS or metadata["benchmark_group"] != ("gpu" if key[3] else "cpu"):
                raise ValueError(f"{path}: неизвестная конфигурация {key}")
            if int(summary["iters"]) != int(profile["limit"]):
                raise ValueError(f"{path}: выполнено {summary['iters']} итераций вместо {profile['limit']}")
            if any(not math.isfinite(float(profile[k])) or float(profile[k]) < 0 for k in ("total", *PHASES)):
                raise ValueError(f"{path}: некорректное время в профиле")
            if not all(math.isfinite(float(summary[k])) for k in ("normE", "normC")):
                raise ValueError(f"{path}: нечисловая норма")
            yield (int(profile["M"]), int(profile["N"])), key, {**metadata, **summary, **profile}
            summary = None
    if summary is not None:
        raise ValueError(f"{path}: отсутствует профиль последнего результата")


def collect(paths, repeats):
    grids = defaultdict(lambda: defaultdict(list))
    for path in paths:
        log = list(read_log(path))
        if not log:
            raise ValueError(f"{path}: отсутствуют результаты")
        for grid, config, run in log:
            grids[grid][config].append(run)
    best = {}
    for grid, configs in sorted(grids.items()):
        for config in CONFIGS:
            if len(configs[config]) != repeats:
                raise ValueError(f"{grid} {CONFIGS[config]}: нужно {repeats} повтора(ов), есть {len(configs[config])}")
        all_runs = [run for runs in configs.values() for run in runs]
        for key in ("host", "iters", "limit"):
            if len({run[key] for run in all_runs}) != 1:
                raise ValueError(f"{grid}: различается {key}")
        for key in ("normE", "normC"):
            values = [float(run[key]) for run in all_runs]
            if not math.isclose(min(values), max(values), rel_tol=1e-7, abs_tol=5e-9):
                raise ValueError(f"{grid}: расхождение {key} от {min(values):.10f} до {max(values):.10f}")
        baseline = min(float(run["total"]) for run in configs["seq", 1, 1, 0])
        if baseline <= 0:
            raise ValueError(f"{grid}: последовательное время должно быть положительным")
        best[grid] = []
        for config, label in CONFIGS.items():
            run = min(configs[config], key=lambda item: float(item["total"]))
            total = float(run["total"])
            if total <= 0:
                raise ValueError(f"{grid} {label}: время должно быть положительным")
            speedup = baseline / total
            units = config[3] or config[1] * config[2]
            best[grid].append({**run, "mode": label, "speedup": speedup, "efficiency": speedup / units})
    return grids, best


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, grids, best):
    def table(stream, header, rows, caption, style=r"\small"):
        stream.write(f"\\begin{{table}}[H]\n\\centering{style}\n")
        stream.write(f"\\begin{{tabular}}{{l{'r' * (len(header) - 1)}}}\n\\toprule\n")
        stream.write(" & ".join(header) + r" \\" + "\n\\midrule\n")
        for row in rows:
            stream.write(" & ".join(row) + r" \\" + "\n")
        stream.write(f"\\bottomrule\n\\end{{tabular}}\n\\caption{{{caption}}}\n\\end{{table}}\n")

    with path.open("w", encoding="utf-8") as stream:
        for (m, n), rows in best.items():
            grid = rf"${m}\times{n}$"
            modes = [row["mode"].replace("×", r"$\times$") for row in rows]
            configs = grids[m, n]
            repeats = len(configs["seq", 1, 1, 0])
            table(stream, ("Режим", *(f"Запуск {index + 1}" for index in range(repeats))),
                  [(mode, *(f"{float(run['total']):.4f}" for run in configs[config]))
                   for mode, config in zip(modes, CONFIGS)],
                  f"Полные времена всех повторов для сетки {grid}, с")
            table(stream, ("Режим", "Итераций", "Полное время, с", "S", "E"),
                  [(mode, row["iters"], f"{float(row['total']):.4f}", f"{row['speedup']:.2f}",
                    f"{row['efficiency']:.3f}") for mode, row in zip(modes, rows)],
                  f"Время, ускорение и эффективность для сетки {grid}")
        stream.write(r"""
\begin{figure}[H]
  \centering
  \includegraphics[width=0.88\textwidth]{mpi_cuda_speedup.png}
  \caption{Ускорение и эффективность относительно последовательной версии. Вертикальные оси логарифмические}
\end{figure}
""")
        stream.write("\n\\clearpage\n\\subsection{Фазовые времена всех запусков}\n")
        for (m, n), configs in sorted(grids.items()):
            grid = rf"${m}\times{n}$"
            for caption, keys, labels in (
                ("Вычислительные фазы", ("setup", "init", "apply", "update", "direction", "norms", "cleanup"),
                 ("Старт", "Коэф.", "Ap", "w, r, z", "p", "Нормы", "Конец")),
                ("Передачи, редукции и обмены", ("pack", "reduce", "d2h", "h2d", "halo", "collective", "mpi_finalize"),
                 ("Упак.", "Ред. GPU", "D2H", "H2D", "Границы", "Колл.", "Фин.")),
            ):
                table(stream, ("Режим", "№", "Полное", *labels),
                      [(mode.replace("×", r"\texttimes{}"), str(index),
                        *(f"{float(run[key]):.6f}" for key in ("total", *keys)))
                       for config, mode in CONFIGS.items()
                       for index, run in enumerate(configs[config], start=1)],
                      f"{caption} всех повторов для сетки {grid}, с",
                      style=r"\small\setlength{\tabcolsep}{2pt}")
            stream.write("\\clearpage\n")


def plot(path, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title in zip(axes, ("speedup", "efficiency"), ("Ускорение", "Эффективность")):
        for (m, n), rows in best.items():
            ax.plot(range(len(rows)), [row[key] for row in rows], marker="o", label=f"{m}×{n}")
        ax.set_xticks(range(len(CONFIGS)), CONFIGS.values(), rotation=28, ha="right")
        ax.set_ylabel(title)
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.35)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    try:
        grids, best = collect(args.logs, args.repeats)
    except (KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    columns = ("host", "job", "M", "N", "mode", "profile", "procs", "threads", "gpus",
               "limit", "iters", "normE", "normC", "time", "total", *PHASES)
    write_csv(Path("mpi_cuda_runs.csv"),
              ({**run, "mode": CONFIGS[config]} for configs in grids.values()
               for config, runs in configs.items() for run in runs), columns)
    write_csv(Path("mpi_cuda_best.csv"), (row for rows in best.values() for row in rows),
              (*columns, "speedup", "efficiency"))
    write_report(Path("cuda_results.tex"), grids, best)
    plot(Path("mpi_cuda_speedup.png"), best)


if __name__ == "__main__":
    main()
