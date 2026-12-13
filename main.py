from pathlib import Path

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
