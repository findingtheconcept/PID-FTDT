"""Анализ частоты одной акустической моды и сеточной сходимости FDTD."""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from .room_modes import analytical_frequency, fdtd_frequency, time_step

LENGTHS = (3.0, 2.0, 2.0)
MODES = ((1, 0, 0), (2, 2, 1))
STEPS = (0.20, 0.10, 0.05)
C = 343.0
CFL = 0.9
DURATION = 0.5


def synthetic_signal(f, dt, duration=DURATION, amplitude=1.0, phase=0.37,
                     offset=0.0):
    """Синусоида известной частоты, отсчёты через dt секунд."""
    t = np.arange(int(np.floor(duration / dt)) + 1) * dt
    return t, amplitude * np.sin(2 * np.pi * f * t + phase) + offset


def estimate_frequency(t, p):
    """Возвращает (частота FFT, уточнённая частота, относительная норма остатков).

    Предполагается одна доминирующая незатухающая гармоника, равномерная сетка.
    Эталонная частота не передаётся оценивателю.
    """
    t, p = np.asarray(t, dtype=float), np.asarray(p, dtype=float)
    if t.ndim != 1 or p.shape != t.shape or len(t) < 16:
        raise ValueError('Нужны одномерные ряды одинаковой длины (не менее 16 точек).')
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(p)):
        raise ValueError('Сигнал содержит NaN или Inf.')
    dt = (t[-1] - t[0]) / (len(t) - 1)
    if dt <= 0 or np.any(np.diff(t) <= 0) or not np.allclose(np.diff(t), dt, rtol=2e-4, atol=1e-12):
        raise ValueError('Временная сетка должна быть равномерной и возрастающей.')
    # Нормирование и центрирование улучшают обусловленность задачи МНК.
    x = t - t.mean()
    y = p - p.mean()
    scale = np.max(np.abs(y))
    if scale <= 0:
        raise ValueError('Постоянный сигнал: ненулевую частоту определить нельзя.')
    y = y / scale
    spectrum = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    frequencies = np.fft.rfftfreq(len(y), d=dt)
    k = int(np.argmax(spectrum[1:])) + 1
    f_fft = frequencies[k]
    df = frequencies[1]
    if k < 2 or k == len(frequencies) - 1:
        raise ValueError('Недостаточно периодов в записи или частота слишком близка к Найквисту.')

    def basis(f):
        w = 2 * np.pi * f * x
        return np.column_stack((np.cos(w), np.sin(w), np.ones_like(x)))

    a, b, d = np.linalg.lstsq(basis(f_fft), y, rcond=None)[0]

    def residual(q):
        f, a, b, d = q
        return basis(f) @ np.array([a, b, d]) - y

    def jacobian(q):
        f, a, b, _ = q
        w = 2 * np.pi * f * x
        derivative = 2 * np.pi * x * (-a * np.sin(w) + b * np.cos(w))
        return np.column_stack((derivative, np.cos(w), np.sin(w), np.ones_like(x)))

    fit = least_squares(residual, [f_fft, a, b, d], jac=jacobian,
                        bounds=([max(df / 10, f_fft - df), -np.inf, -np.inf, -np.inf],
                                [min(0.5 / dt, f_fft + df), np.inf, np.inf, np.inf]),
                        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=100)
    if not fit.success:
        raise RuntimeError(f'Аппроксимация не сошлась: {fit.message}')
    return float(f_fft), float(fit.x[0]), float(np.linalg.norm(fit.fun) / np.linalg.norm(y))


def relative_error(f, reference):
    """Модуль относительной погрешности в процентах."""
    if reference == 0:
        raise ValueError('Относительная погрешность для нулевой частоты не определена.')
    return abs(f - reference) / abs(reference) * 100


def signal_name(mode, h):
    return f'mode_{"_".join(map(str, mode))}_h_{h:.2f}.csv'


def save_signal(path, t, p):
    np.savetxt(path, np.column_stack((t, p)), delimiter=',',
               header='time_s,pressure_pa', comments='', fmt='%.17g')


def load_signal(path):
    data = np.genfromtxt(path, delimiter=',', names=True, dtype=float, encoding='utf-8-sig')
    if not data.dtype.names or not {'time_s', 'pressure_pa'}.issubset(data.dtype.names):
        raise ValueError(f'{path}: ожидаются столбцы time_s,pressure_pa')
    return np.atleast_1d(data['time_s']), np.atleast_1d(data['pressure_pa'])


def run_experiments(output_dir, input_dir=None):
    """Шесть экспериментов. Без input_dir — синтетические данные, иначе CSV решателя."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    synthetic = input_dir is None
    signals_dir = output_dir / 'signals' if synthetic else Path(input_dir)
    if synthetic:
        signals_dir.mkdir(exist_ok=True)
    rows = []
    for mode in MODES:
        f_exact = analytical_frequency(LENGTHS, mode, C)
        for h in STEPS:
            path = signals_dir / signal_name(mode, h)
            expected_dt = time_step(h, C, CFL)
            dt = expected_dt
            if not synthetic:
                t, p = load_signal(path)
                if len(t) < 16:
                    raise ValueError('Слишком короткий сигнал.')
                dt = (t[-1] - t[0]) / (len(t) - 1)
                if not np.isclose(dt, expected_dt, rtol=2e-5, atol=1e-12):
                    raise ValueError(f'{path.name}: dt={dt:g}, ожидалось {expected_dt:g}. '
                                     'Нужны отсчёты каждого шага и согласованный CFL.')
            f_discrete = fdtd_frequency(LENGTHS, mode, h, dt, C)
            if synthetic:
                t, p = synthetic_signal(f_discrete, dt)
                save_signal(path, t, p)
            f_fft, f_est, residual = estimate_frequency(t, p)
            rows.append(dict(source='synthetic' if synthetic else 'solver',
                             mode=str(mode), h_m=h, dt_s=dt, samples=len(t),
                             f_exact_hz=f_exact, f_discrete_hz=f_discrete,
                             f_fft_hz=f_fft, f_estimated_hz=f_est,
                             abs_total_hz=abs(f_est-f_exact),
                             relative_total_pct=relative_error(f_est, f_exact),
                             relative_discrete_pct=relative_error(f_discrete, f_exact),
                             relative_reproduction_pct=relative_error(f_est, f_discrete),
                             fit_residual=residual))
    with (output_dir / 'frequency_errors.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot_errors(rows, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for mode in MODES:
        group = sorted((r for r in rows if r['mode'] == str(mode)), key=lambda r: r['h_m'])
        h = np.array([r['h_m'] for r in group])
        measured = np.array([r['relative_total_pct'] for r in group])
        theory = np.array([r['relative_discrete_pct'] for r in group])
        line, = ax.loglog(h, theory, '--', label=f'{mode} — теория FDTD')
        ax.loglog(h, measured, 'o', fillstyle='none', markersize=8, color=line.get_color(),
                  label=f'{mode} — по сигналу')
    ax.set_xticks(sorted(STEPS), labels=[f'{h:.2f}' for h in sorted(STEPS)])
    ax.tick_params(axis='x', which='minor', labelbottom=False)
    ax.set_xlabel('Пространственный шаг h, м')
    ax.set_ylabel('Относительная погрешность частоты, %')
    title = 'Синтетические сигналы (не результаты решателя)' if rows[0]['source']=='synthetic' else 'Результаты FDTD-решателя'
    ax.set_title(title)
    ax.grid(True, which='both', alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(output_dir) / 'convergence.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, help='Каталог с шестью CSV решателя; без него используется синтетика')
    parser.add_argument('--output-dir', type=Path, help='Каталог результатов')
    args = parser.parse_args()
    output = args.output_dir or Path('build') / ('analysis' if args.input_dir else 'synthetic_results')
    rows = run_experiments(output, args.input_dir)
    plot_errors(rows, output)
    print('Источник:', rows[0]['source'])
    print(f'{"mode":>12} {"h, m":>6} {"f_exact":>12} {"f_discrete":>12} {"f_estimated":>13} {"err, %":>12} {"reprod, %":>12}')
    for r in rows:
        print(f'{r["mode"]:>12} {r["h_m"]:6.2f} {r["f_exact_hz"]:12.6f} '
              f'{r["f_discrete_hz"]:12.6f} {r["f_estimated_hz"]:13.6f} '
              f'{r["relative_total_pct"]:12.6f} {r["relative_reproduction_pct"]:12.3e}')
    for mode in MODES:
        group = [r for r in rows if r['mode'] == str(mode)]
        for coarse, fine in zip(group, group[1:]):
            coarse_error = coarse['relative_total_pct']
            fine_error = fine['relative_total_pct']
            if coarse_error > 0 and fine_error > 0:
                grid_ratio = coarse['h_m'] / fine['h_m']
                order = np.log(coarse_error / fine_error) / np.log(grid_ratio)
                print(f'Мода {mode}, h={coarse["h_m"]:.2f} -> {fine["h_m"]:.2f}: порядок {order:.4f}')
    print(f'Результаты: {output.resolve()}')


if __name__ == '__main__':
    main()
