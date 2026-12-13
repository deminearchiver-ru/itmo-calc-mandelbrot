from pathlib import Path
import sys
import time

from matplotlib.colors import PowerNorm
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

WIDTH, HEIGHT, MAX_ITER = 600, 480, 100
X_MIN, X_MAX = -2.0, 0.5
Y_MIN, Y_MAX = -1.25, 1.25
BENCH_RUNS = 3
FIG_DIR = Path("figures")
PILL = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85}


# --- Базовые функции ---


def mandelbrot_step(x: float, y: float, cx: float, cy: float) -> tuple[float, float]:
    """Один шаг z_{n+1} = z_n^2 + c через вещественную и мнимую части."""
    return x * x - y * y + cx, 2.0 * x * y + cy


def compute_orbit(c: complex, steps: int) -> list[complex]:
    """Строит z_0, ..., z_steps по вещественным формулам и сверяет с complex."""
    x = y = 0.0
    z_ref = 0j
    pts = [0j]
    for _ in range(steps):
        x, y = mandelbrot_step(x, y, c.real, c.imag)
        z_ref = z_ref * z_ref + c
        z_cur = complex(x, y)
        if abs(z_cur - z_ref) > 1e-12:
            raise ValueError("Расхождение вещественной и комплексной форм")
        pts.append(z_cur)
    return pts


def find_escape_step(c: complex, max_iter: int = MAX_ITER) -> int:
    """Возвращает первый номер n с |z_n| > 2 или 0, если точка не вышла."""
    x = y = 0.0
    for n in range(1, max_iter + 1):
        x, y = mandelbrot_step(x, y, c.real, c.imag)
        if x * x + y * y > 4.0:
            return n
    return 0


def mandelbrot_python(
    width: int = WIDTH, height: int = HEIGHT, max_iter: int = MAX_ITER
) -> np.ndarray:
    """Вычисление шагов выхода обычными циклами Python."""
    xs = np.linspace(X_MIN, X_MAX, width).tolist()
    ys = np.linspace(Y_MIN, Y_MAX, height).tolist()
    grid = np.zeros((height, width), dtype=np.int32)
    for row, cy in enumerate(ys):
        for col, cx in enumerate(xs):
            x = y = 0.0
            for n in range(1, max_iter + 1):
                x, y = x * x - y * y + cx, 2.0 * x * y + cy
                if x * x + y * y > 4.0:
                    grid[row, col] = n
                    break
    return grid


def mandelbrot_numpy(
    width: int = WIDTH, height: int = HEIGHT, max_iter: int = MAX_ITER
) -> np.ndarray:
    """Векторизованное вычисление шагов выхода на NumPy."""
    xs = np.linspace(X_MIN, X_MAX, width)
    ys = np.linspace(Y_MIN, Y_MAX, height)
    c = xs[None, :] + 1j * ys[:, None]
    z = np.zeros_like(c)
    grid = np.zeros(c.shape, dtype=np.int32)
    active = np.ones(c.shape, dtype=bool)
    for n in range(1, max_iter + 1):
        z[active] = z[active] * z[active] + c[active]
        escaped = active & (z.real * z.real + z.imag * z.imag > 4.0)
        grid[escaped] = n
        active &= ~escaped
        if not active.any():
            break
    return grid


def fmt_c(z: complex) -> str:
    re, im = z.real, z.imag
    if abs(im) < 1e-12:
        return f"{re:.6g}"
    if abs(re) < 1e-12:
        return (
            "i"
            if abs(im - 1) < 1e-12
            else ("-i" if abs(im + 1) < 1e-12 else f"{im:.6g}i")
        )
    sign = "+" if im >= 0 else "-"
    im_s = "" if abs(abs(im) - 1) < 1e-12 else f"{abs(im):.6g}"
    return f"{re:.6g}{sign}{im_s}i"


# --- Расчёты и эксперименты ---


def run_calculations() -> tuple[np.ndarray, dict[str, list[complex]]]:
    print("=== 1. Первые члены последовательности (z_0 .. z_5) ===")
    for label, c in [("0", 0j), ("-1", -1 + 0j), ("i", 1j), ("1", 1 + 0j)]:
        pts, esc = compute_orbit(c, 5), find_escape_step(c)
        st = "принадлежит M" if esc == 0 else f"не принадлежит M (выход на n={esc})"
        print(f"c = {label:>2}: [{', '.join(fmt_c(z) for z in pts)}] -> {st}")

    print("\n=== 2. Поиск шага выхода для c = 0.5 ===")
    for n, z in enumerate(compute_orbit(0.5 + 0j, 5)):
        mark = "  <-- |z_n| > 2" if abs(z) > 2.0 else ""
        print(f"n = {n}: z_{n} = {z.real:.8f}, |z_{n}| = {abs(z):.8f}{mark}")
    print(f"Первый шаг с |z_n| > 2: n = {find_escape_step(0.5 + 0j)}")

    print("\n=== 3. Траектории z_0 .. z_10 для визуализации ===")
    cases = [("-1", -1 + 0j), ("i", 1j), ("0.3", 0.3 + 0j)]
    trajs = {lbl: compute_orbit(c, 10) for lbl, c in cases}
    for lbl, c in cases:
        esc, z10 = find_escape_step(c), trajs[lbl][-1]
        info = "ограничена (в M)" if esc == 0 else f"выходит на шаге n = {esc}"
        print(f"c = {lbl:>3}: z_10 = {fmt_c(z10)}, |z_10| = {abs(z10):.6f} ({info})")

    print(f"\n=== 4. Бенчмарк Python vs NumPy ({WIDTH}x{HEIGHT}, {MAX_ITER} ит.) ===")
    mandelbrot_numpy()  # прогрев перед замерами
    t_py_runs, t_np_runs = [], []
    grid_py = grid_np = np.empty((0, 0), dtype=np.int32)
    for _ in range(BENCH_RUNS):
        t0 = time.perf_counter()
        grid_py = mandelbrot_python()
        t_py_runs.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        grid_np = mandelbrot_numpy()
        t_np_runs.append(time.perf_counter() - t0)

    t_py, t_np = float(np.mean(t_py_runs)), float(np.mean(t_np_runs))
    diff = int(np.count_nonzero(grid_py != grid_np))
    inside, total = int(np.count_nonzero(grid_np == 0)), WIDTH * HEIGHT
    print(f"Чистые циклы Python: {t_py:.4f} с (мин. {min(t_py_runs):.4f} с)")
    print(f"Векторизация NumPy:  {t_np:.4f} с (мин. {min(t_np_runs):.4f} с)")
    print(f"Ускорение NumPy:     {t_py / t_np:.1f}x")
    print(f"Совпадение матриц:   расхождений {diff} из {total}")
    print(f"Точек в M (чёрных):  {inside} из {total} ({100.0 * inside / total:.2f}%)")
    return grid_np, trajs


# --- Визуализация ---


def add_label(
    ax: plt.Axes,
    pt: tuple[float, float],
    text: str,
    off: tuple[int, int],
    color: str = "black",
    weight: str = "normal",
) -> None:
    kw = {"xytext": off, "textcoords": "offset points", "fontsize": 9, "bbox": PILL}
    ax.annotate(text, pt, color=color, weight=weight, zorder=6, **kw)


def draw_arrow(
    ax: plt.Axes, p1: complex, p2: complex, color: str, rad: float = 0.0
) -> None:
    props = {
        "arrowstyle": "->,head_width=0.22,head_length=0.32",
        "color": color,
        "lw": 1.6,
        "shrinkA": 6,
        "shrinkB": 6,
        "connectionstyle": f"arc3,rad={rad}",
    }
    ax.annotate("", xy=(p2.real, p2.imag), xytext=(p1.real, p1.imag), arrowprops=props)


def plot_mandelbrot(grid: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    cmap = plt.get_cmap("plasma").copy()
    cmap.set_bad("black")
    norm = PowerNorm(gamma=0.45, vmin=1, vmax=MAX_ITER)
    ext = (X_MIN, X_MAX, Y_MIN, Y_MAX)
    im = ax.imshow(
        np.ma.masked_equal(grid, 0),
        extent=ext,
        origin="lower",
        aspect="equal",
        cmap=cmap,
        norm=norm,
    )
    ax.axhline(0.0, color="white", lw=0.6, ls="--", alpha=0.45)
    ax.axvline(0.0, color="white", lw=0.6, ls="--", alpha=0.45)

    in_pts = [
        (0, 0, r"$0$", (8, -14)),
        (-1, 0, r"$-1$", (-24, 10)),
        (0, 1, r"$i$", (8, 4)),
    ]
    out_pts = [(0.3, 0, r"$0.3$", (-18, 12)), (0.5, 0, r"$0.5$", (-16, -20))]
    dot_kw = {"s": 46, "ec": "black", "lw": 0.8, "zorder": 5, "clip_on": False}
    for pts, marker, color in [(in_pts, "o", "#38bdf8"), (out_pts, "^", "#facc15")]:
        ax.scatter(
            [p[0] for p in pts], [p[1] for p in pts], c=color, marker=marker, **dot_kw
        )
        for px, py, txt, off in pts:
            add_label(ax, (px, py), txt, off)

    def leg_dot(marker: str, color: str, label: str) -> plt.Line2D:
        return plt.Line2D(
            [], [], marker=marker, ls="", color=color, mec="black", label=label
        )

    handles = [
        Patch(
            facecolor="black",
            edgecolor="gray",
            label=r"$c \in M$ ($|z_n| \leq 2$ за 100 шагов)",
        ),
        leg_dot("o", "#38bdf8", r"Контрольные $c \in M$ ($0, -1, i$)"),
        leg_dot("^", "#facc15", r"Контрольные $c \notin M$ ($0.3,\ 0.5$)"),
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8.8, framealpha=0.92)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Шаг выхода $n$ ($|z_n| > 2$)")
    cbar.set_ticks([1, 5, 10, 20, 40, 60, 80, 100])
    ax.set_xlabel(r"$\mathrm{Re}\,c$")
    ax.set_ylabel(r"$\mathrm{Im}\,c$")
    ax.set_title(r"Множество Мандельброта ($600 \times 480$, максимум $100$ итераций)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mandelbrot.png", dpi=240)


def plot_trajectories(trajs: dict[str, list[complex]]) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ax.axhline(0.0, color="#94a3b8", lw=0.9, zorder=1)
    ax.axvline(0.0, color="#94a3b8", lw=0.9, zorder=1)
    ax.grid(True, ls=":", alpha=0.55)

    c1, c2, c3 = "#2563eb", "#16a34a", "#dc2626"
    lbl1 = r"$c = -1$: цикл $0 \leftrightarrow -1$ ($c \in M$)"
    ax.scatter([0.0, -1.0], [0.0, 0.0], s=55, color=c1, zorder=4, label=lbl1)
    draw_arrow(ax, 0j, -1 + 0j, c1, rad=0.24)
    draw_arrow(ax, -1 + 0j, 0j, c1, rad=0.24)
    add_label(ax, (-1.0, 0.0), r"$z_1 = z_3 = \dots = -1$", (-34, -26), color=c1)

    pts_i = trajs["i"]
    lbl2 = r"$c = i$: цикл $-1+i \leftrightarrow -i$ ($c \in M$)"
    xs_i, ys_i = [z.real for z in pts_i[:4]], [z.imag for z in pts_i[:4]]
    ax.scatter(xs_i, ys_i, s=55, marker="s", color=c2, zorder=4, label=lbl2)
    for a, b, rad in [(0, 1, 0.0), (1, 2, 0.0), (2, 3, 0.14), (3, 2, 0.14)]:
        draw_arrow(ax, pts_i[a], pts_i[b], c2, rad=rad)
    i_labels = [
        (1, r"$z_1 = i$", (10, 4)),
        (2, r"$z_2 = z_4 = \dots = -1+i$", (-24, 12)),
        (3, r"$z_3 = z_5 = \dots = -i$", (10, -4)),
    ]
    for idx, txt, off in i_labels:
        add_label(ax, (pts_i[idx].real, pts_i[idx].imag), txt, off, color=c2)

    pts_r = trajs["0.3"]
    lbl3 = r"$c = 0.3$: рост к $z_{10} \approx 1.037$ ($c \notin M$, выход на $n=12$)"
    xs_r, ys_r = [z.real for z in pts_r], [z.imag for z in pts_r]
    ax.plot(xs_r, ys_r, "-o", color=c3, ms=5.5, lw=1.6, zorder=5, label=lbl3)
    for idx, off in [(1, (-6, 12)), (3, (-6, -18)), (7, (-6, 12)), (10, (-18, -20))]:
        add_label(ax, (pts_r[idx].real, 0.0), rf"$z_{{{idx}}}$", off, color=c3)

    ax.scatter([0.0], [0.0], s=70, color="black", zorder=6)
    add_label(ax, (0.0, 0.0), r"$z_0 = 0$", (8, -18), weight="bold")
    ax.set_xlim(-1.35, 1.32)
    ax.set_ylim(-1.25, 1.35)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\mathrm{Re}\,z$")
    ax.set_ylabel(r"$\mathrm{Im}\,z$")
    ax.set_title(r"Траектории $z_0, z_1, \dots, z_{10}$ на комплексной плоскости")
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=9, framealpha=0.95
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "trajectories.png", dpi=240, bbox_inches="tight")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    grid, trajs = run_calculations()
    plot_mandelbrot(grid)
    plot_trajectories(trajs)
    plt.show() if "--show" in sys.argv else plt.close("all")


if __name__ == "__main__":
    main()
