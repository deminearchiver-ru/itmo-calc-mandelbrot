from pathlib import Path
import sys
import time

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


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True)
    grid, trajs = run_calculations()
    plt.show() if "--show" in sys.argv else plt.close("all")


if __name__ == "__main__":
    main()
