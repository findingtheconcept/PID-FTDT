"""Собственные частоты прямоугольной комнаты с жёсткими стенами, в Гц."""

import argparse
import math


def time_step(h, sound_speed=343.0, cfl_fraction=0.9):
    """Шаг времени в секундах для кубической сетки и заданной доли предела CFL."""
    return cfl_fraction * h / (sound_speed * math.sqrt(3))


def _check_room(lengths, mode, c):
    if len(lengths) != 3 or len(mode) != 3:
        raise ValueError("Нужны три размера комнаты и три индекса моды.")
    if not all(math.isfinite(x) and x > 0 for x in (*lengths, c)):
        raise ValueError("Размеры комнаты и скорость звука должны быть положительными и конечными.")
    if any(type(n) is not int or n < 0 for n in mode):
        raise ValueError("Индексы моды должны быть целыми неотрицательными числами.")


def analytical_frequency(lengths, mode, c=343.0):
    """Частота непрерывной модели. Размеры в метрах, скорость звука в м/с."""
    _check_room(lengths, mode, c)
    return c / 2 * math.hypot(*(n / length for n, length in zip(mode, lengths)))


def fdtd_frequency(lengths, mode, h, dt, c=343.0):
    """Частота семиточечной FDTD-схемы. Давление в центрах кубических ячеек."""
    _check_room(lengths, mode, c)
    if not all(math.isfinite(x) and x > 0 for x in (h, dt)):
        raise ValueError("Шаг сетки h (м) и шаг времени dt (с) должны быть положительными и конечными.")
    sigma = c * dt / h
    if sigma > (1 + 1e-14) / math.sqrt(3):
        raise ValueError("Нарушено условие устойчивости: c * dt / h должно быть ≤ 1/√3.")

    terms = []
    for length, n in zip(lengths, mode):
        ratio = length / h
        cells = round(ratio)
        if cells < 1 or not math.isclose(ratio, cells, rel_tol=0, abs_tol=1e-9):
            raise ValueError("Вдоль каждой оси должно помещаться целое число ячеек.")
        if n >= cells:
            raise ValueError("По каждой оси индекс моды должен быть меньше числа ячеек.")
        terms.append(math.sin(math.pi * n / (2 * cells)))

    argument = sigma * math.hypot(*terms)
    return math.asin(min(1.0, argument)) / (math.pi * dt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", nargs=3, type=float, metavar="L", help="Lx Ly Lz в метрах")
    parser.add_argument("mode", nargs=3, type=int, metavar="n", help="nx ny nz")
    parser.add_argument("--c", type=float, default=343.0, help="скорость звука в м/с (по умолчанию 343)")
    parser.add_argument("--h", type=float, help="шаг кубической сетки в метрах для расчёта FDTD")
    parser.add_argument("--dt", type=float, help="шаг времени в секундах (по умолчанию 0.9*h/(c*√3))")
    args = parser.parse_args()
    if args.dt is not None and args.h is None:
        parser.error("Для расчёта с --dt укажите также --h.")
    try:
        exact = analytical_frequency(args.lengths, args.mode, args.c)
        if args.h is not None:
            dt = args.dt if args.dt is not None else time_step(args.h, args.c)
            discrete = fdtd_frequency(args.lengths, args.mode, args.h, dt, args.c)
    except ValueError as error:
        parser.error(str(error))

    print(f"Аналитическая частота: {exact:.6f} Гц")
    if args.h is not None:
        print(f"Частота FDTD: {discrete:.6f} Гц (dt = {dt:.9g} с)")


if __name__ == "__main__":
    main()
