"""Таблицы 1–3 и графики ускорения по результатам с Polus.

    python tables.py [results/polus.txt]   -> таблицы в stdout (markdown) и графики
    python tables.py --lsf tables.<JobID>.out mpi32.<JobID>.out
        -> polus.txt, tables.md и графики в текущем каталоге

Графики: speedup.png, speedup_omp.png, speedup_mpi.png и speedup_hyb.png.

Файл результатов — строки вывода программ, разбитые на разделы [seq] [omp] [mpi] [hyb].
Каждая конфигурация запускалась трижды, в таблицу идёт наименьшее время;
ускорение — относительно последовательной версии на той же сетке.
"""
import re
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GRIDS = [(400, 600), (800, 1200)]
SECTIONS = ("[seq]", "[omp]", "[mpi]", "[hyb]")
COLORS = {(400, 600): "#2a78d6", (800, 1200): "#eb6834"}  # категориальные слоты 1 и 2
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def read_lsf(tables_path, mpi32_path):
    sections = {name: [] for name in SECTIONS}
    section = None
    for line in tables_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line in sections:
            section = line
        elif section is not None and line.startswith(("threads=", "procs=")):
            sections[section].append(line)
    mpi32 = [line.strip() for line in mpi32_path.read_text(encoding="utf-8", errors="replace").splitlines()
             if line.lstrip().startswith("procs=32 ")]
    if len(mpi32) != 3:
        raise ValueError(f"{mpi32_path}: ожидаются 3 замера MPI-32, получено {len(mpi32)}")
    sections["[mpi]"].extend(mpi32)
    lines = [f"# Журналы LSF: {tables_path.name}, {mpi32_path.name}"]
    for name, rows in sections.items():
        lines.extend([name, *rows])
    return lines


def summarize(lines, verify_lsf=False):
    runs = defaultdict(list)  # (раздел, процессы, нити, M, N) -> [(время, итерации, нормы)]
    section = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        kv = dict(re.findall(r"(\w+)=([\d.]+)", line))
        key = (section, int(kv.get("procs", 1)), int(kv["threads"]), int(kv["M"]), int(kv["N"]))
        norms = (kv["normE"], kv["normC"]) if verify_lsf else (kv["normE"],)
        runs[key].append((float(kv["time"]), int(kv["iters"]), norms))
    if verify_lsf:
        expected = set()
        for grid, counts, hybrid in zip(GRIDS, ((2, 4, 8, 16), (4, 8, 16, 32)), (2, 4)):
            expected.add(("seq", 1, 1, *grid))
            expected.update(("omp", 1, t, *grid) for t in counts)
            expected.update(("mpi", p, 1, *grid) for p in counts)
            expected.update(("hyb", hybrid, t, *grid) for t in (1, 2, 4, 8))
        missing = sorted(expected - runs.keys())
        unexpected = sorted(runs.keys() - expected)
        incomplete = {key: len(rows) for key, rows in runs.items() if len(rows) != 3}
        if missing or unexpected or incomplete:
            raise ValueError(f"Набор замеров LSF: отсутствуют {missing}, лишние {unexpected}, число повторов {incomplete}")
    # все версии на одной сетке должны дать одно и то же решение
    for grid in GRIDS:
        found = {(it, norms) for k, v in runs.items() if k[3:] == grid for _, it, norms in v}
        assert len(found) == 1, f"{grid}: разные итерации/нормы {found}"
    return {k: (min(t for t, _, _ in v), v[0][1]) for k, v in runs.items()}


def load(path):
    with open(path, encoding="utf-8") as lines:
        return summarize(lines)


def table(best, section, title, header, cells):
    rows = [k for k in best if k[0] == section]
    rows.sort(key=lambda k: (k[3], k[1], k[2]))
    print(f"\n{title}\n")
    print("| " + " | ".join(header + ["Число точек сетки (M×N)", "Число итераций",
                                       "Время решения, с", "Ускорение"]) + " |")
    print("|" + "---|" * (len(header) + 4))
    for k in rows:
        t, it = best[k]
        seq = best[("seq", 1, 1) + k[3:]][0]
        print("| " + " | ".join(cells(k) + [f"{k[3]}×{k[4]}", str(it), f"{t:.4f}", f"{seq / t:.2f}"]) + " |")


PANELS = [("omp", "OpenMP", "число нитей"), ("mpi", "MPI", "число процессов"),
          ("hyb", "MPI + OpenMP", "процессы × нити")]


def plot(best, panels, path):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels) + 2 * (len(panels) == 1), 4.2),
                             sharey=True, squeeze=False, facecolor=SURFACE)
    axes = axes[0]
    ticks = [1, 2, 4, 8, 16, 32]
    sections = {section for section, _, _ in panels}
    min_speedup = min(best[("seq", 1, 1) + key[3:]][0] / time
                     for key, (time, _) in best.items() if key[0] in sections)
    for ax, (section, title, xlabel) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.plot([1, 32], [1, 32], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), label="идеальное")
        for grid in GRIDS:
            pts = sorted((k[1] * k[2], best[("seq", 1, 1) + grid][0] / best[k][0])
                         for k in best if k[0] == section and k[3:] == grid)
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=COLORS[grid], linewidth=2, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=f"сетка {grid[0]}×{grid[1]}")
            ax.annotate(f"{grid[0]}×{grid[1]}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticks)
        ax.set_yticks(ticks)
        ax.set_yticklabels(ticks)
        ax.set_xlim(1.6, 48)
        ax.set_ylim(min(1.6, 0.8 * min_speedup), 40)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.set_title(title, color=INK, fontsize=11)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel("ускорение относительно последовательной версии")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200, facecolor=SURFACE)


def print_tables(best):
    for grid in GRIDS:
        t, it = best[("seq", 1, 1) + grid]
        print(f"Последовательная версия, {grid[0]}×{grid[1]}: {it} итераций, {t:.4f} с")
    table(best, "omp", "Таблица 1. OpenMP", ["Количество OpenMP-нитей"], lambda k: [str(k[2])])
    table(best, "mpi", "Таблица 2. MPI", ["Количество процессов MPI"], lambda k: [str(k[1])])
    table(best, "hyb", "Таблица 3. MPI+OpenMP", ["Количество процессов MPI", "Количество OpenMP-нитей в процессе"],
          lambda k: [str(k[1]), str(k[2])])


def main():
    if sys.argv[1:2] == ["--lsf"]:
        if len(sys.argv) != 4:
            raise SystemExit("Использование: python tables.py --lsf tables.<JobID>.out mpi32.<JobID>.out")
        lines = read_lsf(Path(sys.argv[2]), Path(sys.argv[3]))
        best = summarize(lines, verify_lsf=True)
        Path("polus.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        with open("tables.md", "w", encoding="utf-8") as output, redirect_stdout(output):
            print_tables(best)
    else:
        best = load(sys.argv[1] if len(sys.argv) > 1 else "results/polus.txt")
        print_tables(best)
    plot(best, PANELS, "speedup.png")
    for panel in PANELS:
        plot(best, [panel], f"speedup_{panel[0]}.png")


if __name__ == "__main__":
    main()
