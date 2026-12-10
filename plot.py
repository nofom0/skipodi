"""Рисунок приближённого решения для отчёта.

    python plot.py sol.txt          -> solution.png

sol.txt пишет poisson.cpp (4-й аргумент): строка "M N", затем (M+1)(N+1)
значений u(x_i, y_j) по строкам i.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# последовательная шкала: один синий тон от светлого к тёмному
BLUES = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
         "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "sol.txt"
    with open(path) as fh:
        M, N = map(int, fh.readline().split())
    u = np.loadtxt(path, skiprows=1).reshape(M + 1, N + 1)
    x = np.linspace(-1, 1, M + 1)
    y = np.linspace(-1, 1, N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    # фиктивная область [0,1]^2 — не часть решения
    u = np.ma.masked_where((X > 0) & (Y > 0), u)

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    levels = np.round(np.arange(np.floor(u.min() * 10), np.ceil(u.max() * 10) + 1) / 10, 1)
    cf = ax.contourf(X, Y, u, levels=levels, cmap=LinearSegmentedColormap.from_list("blues", BLUES))
    ax.contour(X, Y, u, levels=levels[::2], colors=INK2, linewidths=0.4, alpha=0.6,
               linestyles="solid")
    # граница области-сапожка
    ax.plot([-1, 1, 1, 0, 0, -1, -1], [-1, -1, 0, 0, 1, 1, -1], color=INK2, linewidth=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(f"Приближённое решение u(x, y), сетка {M}×{N}", color=INK, fontsize=11)
    cb = fig.colorbar(cf, ax=ax, shrink=0.85, ticks=levels[::2])
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED)
    cb.set_label("u", color=INK2)
    fig.tight_layout()
    fig.savefig("solution.png", dpi=200, facecolor=SURFACE)
    print(f"solution.png: M={M} N={N}, u в D от {u.min():.4f} до {u.max():.4f}")


if __name__ == "__main__":
    main()
