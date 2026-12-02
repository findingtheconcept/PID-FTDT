"""Запускает 3D FDTD, проверяет сигналы и строит графики исследования."""

import argparse
import csv
import math
import platform
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analyze import (
    C, CFL, DURATION, LENGTHS, MODES, STEPS,
    load_signal, plot_errors, run_experiments, signal_name,
)
from .room_modes import fdtd_frequency, time_step


def run_solver(executable, h, mode, output):
    command = [str(executable), str(h), *map(str, mode), str(output)]
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    elapsed = float(result.stdout)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError(f"{output.name}: некорректное время расчёта")
    return elapsed


def check_signal(path, h, mode):
    dt = time_step(h, C, CFL)
    expected_times = np.arange(math.floor(DURATION / dt) + 1) * dt
    time, pressure = load_signal(path)
    if time.shape != expected_times.shape or not np.allclose(time, expected_times, rtol=0, atol=1e-14):
        raise ValueError(f"{path.name}: неверные отсчёты времени")

    p0 = math.prod(math.cos(math.pi * n * h / (2 * length)) for n, length in zip(mode, LENGTHS))
    frequency = fdtd_frequency(LENGTHS, mode, h, dt, C)
    expected_pressure = p0 * np.cos(2 * np.pi * frequency * time)
    deviation = float(np.max(np.abs(pressure - expected_pressure)))
    if not deviation < 1e-8:
        raise ValueError(f"{path.name}: расхождение с дискретным сигналом {deviation:g} Па")
    return deviation


def benchmark(executable, output, build):
    rows = []
    with TemporaryDirectory() as temporary:
        signal = Path(temporary) / "benchmark.csv"
        for h in STEPS:
            run_solver(executable, h, MODES[0], signal)
            samples = [run_solver(executable, h, MODES[0], signal) for _ in range(3)]
            cells = math.prod(round(length / h) for length in LENGTHS)
            dt = time_step(h, C, CFL)
            steps = math.floor(DURATION / dt)
            rows.append(dict(h_m=h, cells=cells, steps=steps, updates=cells * steps,
                             pressure_arrays_bytes=cells * 3 * 8,
                             run_1_s=samples[0], run_2_s=samples[1], run_3_s=samples[2],
                             median_s=statistics.median(samples),
                             min_s=min(samples), max_s=max(samples)))
    with (output / "benchmark.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    cpu = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        cpu_info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True)
        if cpu_info.returncode == 0:
            cpu = cpu_info.stdout.strip()
    (output / "benchmark_environment.txt").write_text(
        f"Система: {platform.platform()}\nПроцессор: {cpu}\n{build}"
        "Один поток, мода (1, 0, 0), один прогрев и три замера на сетку.\n",
        encoding="utf-8",
    )
    return rows


def plot_runtime(rows, output):
    x = [100 * row["h_m"] for row in rows]
    median = np.array([row["median_s"] for row in rows])
    lower = median - [row["min_s"] for row in rows]
    upper = [row["max_s"] for row in rows] - median
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(x, median, yerr=[lower, upper], fmt="o-", capsize=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(x), labels=[f"{step:g}" for step in sorted(x)])
    ax.set_yscale("log")
    for step, seconds in zip(x, median):
        ax.annotate(f"{seconds * 1000:.3g} мс", (step, seconds), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.margins(x=0.1, y=0.10)
    ax.set_xlabel("Шаг сетки, см")
    ax.set_ylabel("Время расчёта, с")
    ax.set_title("Время расчёта FDTD\nМедиана и диапазон трёх замеров")
    ax.grid(True, which="major", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "runtime.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="исполняемый файл fdtd из сборки Release")
    parser.add_argument("--output-dir", type=Path, default=Path("build/results"))
    args = parser.parse_args()
    executable = args.executable.resolve()
    build_info = executable.with_name("fdtd-build.txt")
    if not executable.is_file() or not build_info.is_file():
        parser.error("Нужен исполняемый файл fdtd с файлом fdtd-build.txt из сборки CMake.")
    build = build_info.read_text(encoding="utf-8")
    if "Сборка: Release" not in build.splitlines():
        parser.error("Для замеров требуется сборка Release.")

    signals = args.output_dir / "signals"
    signals.mkdir(parents=True, exist_ok=True)
    waveform_errors = []
    for mode in MODES:
        for h in STEPS:
            path = signals / signal_name(mode, h)
            run_solver(executable, h, mode, path)
            waveform_errors.append(check_signal(path, h, mode))

    rows = run_experiments(args.output_dir, input_dir=signals)
    max_frequency_error = max(abs(row["f_estimated_hz"] - row["f_discrete_hz"]) for row in rows)
    if not max_frequency_error < 1e-5:
        raise ValueError(f"Расхождение с дискретной частотой {max_frequency_error:g} Гц")
    plot_errors(rows, args.output_dir)
    timings = benchmark(executable, args.output_dir, build)
    plot_runtime(timings, args.output_dir)
    print(f"Проверено сигналов: {len(rows)}")
    print(f"Максимальная ошибка сигнала: {max(waveform_errors):.3g} Па")
    print(f"Максимальная ошибка относительно дискретной частоты: {max_frequency_error:.3g} Гц")
    print(f"Результаты: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
