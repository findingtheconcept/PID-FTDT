#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::array<double, 3> room{3.0, 2.0, 2.0};
constexpr double sound_speed = 343.0;
constexpr double cfl_fraction = 0.9;
constexpr double duration = 0.5;

struct Grid {
    std::size_t nx, ny, nz;
    std::size_t plane() const { return nx * ny; }
    std::size_t index(std::size_t x, std::size_t y, std::size_t z) const {
        return x + nx * y + plane() * z;
    }
};

std::size_t count_cells(double length, double h) {
    const double ratio = length / h;
    const double rounded = std::round(ratio);
    if (rounded < 1 || rounded > std::numeric_limits<int>::max() ||
        std::abs(ratio - rounded) > 1e-9) {
        throw std::invalid_argument("Размер комнаты должен содержать целое число ячеек.");
    }
    return static_cast<std::size_t>(rounded);
}

int parse_mode(const std::string& value, std::size_t cells) {
    std::size_t end;
    const int mode = std::stoi(value, &end);
    if (end != value.size() || mode < 0 || static_cast<std::size_t>(mode) >= cells) {
        throw std::invalid_argument("Индекс моды должен быть целым числом от 0 до N−1.");
    }
    return mode;
}

// У жёсткой стены зеркальное значение равно давлению этой ячейки.
double neighbor_difference(const Grid& grid, const std::vector<double>& pressure,
                           std::size_t x, std::size_t y, std::size_t z) {
    const auto i = grid.index(x, y, z);
    const double center = pressure[i];
    double sum = 0.0;
    if (x > 0) sum += pressure[i - 1] - center;
    if (x + 1 < grid.nx) sum += pressure[i + 1] - center;
    if (y > 0) sum += pressure[i - grid.nx] - center;
    if (y + 1 < grid.ny) sum += pressure[i + grid.nx] - center;
    if (z > 0) sum += pressure[i - grid.plane()] - center;
    if (z + 1 < grid.nz) sum += pressure[i + grid.plane()] - center;
    return sum;
}

void advance(const Grid& grid, const std::vector<double>& previous,
             const std::vector<double>& current, std::vector<double>& next,
             double sigma_squared) {
    for (std::size_t z = 0; z < grid.nz; ++z) {
        for (std::size_t y = 0; y < grid.ny; ++y) {
            for (std::size_t x = 0; x < grid.nx; ++x) {
                const auto i = grid.index(x, y, z);
                next[i] = 2 * current[i] - previous[i]
                    + sigma_squared * neighbor_difference(grid, current, x, y, z);
            }
        }
    }
}

double mode_shape(int mode, std::size_t cell, std::size_t cells) {
    const double pi = std::acos(-1.0);
    return std::cos(pi * mode * (cell + 0.5) / cells);
}

void initialize_mode(const Grid& grid, const std::array<int, 3>& mode,
                     std::vector<double>& pressure) {
    for (std::size_t z = 0; z < grid.nz; ++z) {
        for (std::size_t y = 0; y < grid.ny; ++y) {
            for (std::size_t x = 0; x < grid.nx; ++x) {
                pressure[grid.index(x, y, z)] = mode_shape(mode[0], x, grid.nx)
                    * mode_shape(mode[1], y, grid.ny) * mode_shape(mode[2], z, grid.nz);
            }
        }
    }
}

void write_signal(const std::string& path, const std::vector<double>& signal, double dt) {
    std::ofstream csv(path);
    if (!csv) throw std::runtime_error("Не удалось открыть CSV: " + path);
    csv << "time_s,pressure_pa\n" << std::setprecision(17);
    for (std::size_t step = 0; step < signal.size(); ++step) {
        csv << step * dt << ',' << signal[step] << '\n';
    }
    csv.close();
    if (!csv) throw std::runtime_error("Не удалось записать CSV: " + path);
}

void simulate(double h, const Grid& grid, const std::array<int, 3>& mode,
              const std::string& csv_path) {
    const auto max_cells = std::vector<double>{}.max_size();
    if (grid.nx > max_cells / grid.ny / grid.nz) {
        throw std::invalid_argument("Слишком большая сетка.");
    }
    const auto cells = grid.plane() * grid.nz;
    const double dt = cfl_fraction * h / (sound_speed * std::sqrt(3.0));
    const double sigma = sound_speed * dt / h;
    const double sigma_squared = sigma * sigma;
    const auto steps = static_cast<std::size_t>(std::floor(duration / dt));

    std::vector<double> previous(cells), current(cells), next(cells);
    std::vector<double> signal(steps + 1);
    initialize_mode(grid, mode, previous);
    signal[0] = previous[0];

    const auto start = std::chrono::steady_clock::now();
    // При p_t(0) = 0 первый шаг равен p⁰ + ½σ²S(p⁰).
    advance(grid, previous, previous, current, 0.5 * sigma_squared);
    signal[1] = current[0];
    for (std::size_t step = 2; step <= steps; ++step) {
        advance(grid, previous, current, next, sigma_squared);
        signal[step] = next[0];
        previous.swap(current);
        current.swap(next);
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

    write_signal(csv_path, signal, dt);
    std::cout << std::setprecision(17) << elapsed.count() << '\n';
}

void self_test() {
    const Grid grid{3, 3, 3};
    std::vector<double> pressure(27, 1.0), next(27);
    advance(grid, pressure, pressure, next, 0.25);
    if (next != pressure) throw std::runtime_error("Постоянное поле изменилось.");

    for (std::size_t i = 0; i < pressure.size(); ++i) {
        pressure[i] = static_cast<double>(i);
    }
    advance(grid, pressure, pressure, next, 0.25);
    // Линейное поле x + 3y + 9z: вклады на границе составляют 1, 1+3 и 1+3+9.
    if (next[13] != 13 || next[12] != 12.25 || next[9] != 10 ||
        next[0] != 3.25 || next[26] != 22.75) {
        throw std::runtime_error("Ошибка обновления внутри комнаты или на её границе.");
    }
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        if (argc != 6) {
            throw std::invalid_argument("Использование: fdtd <h> <nx> <ny> <nz> <output.csv>");
        }
        std::size_t end;
        const std::string step = argv[1];
        const double h = std::stod(step, &end);
        if (end != step.size() || !std::isfinite(h) || h <= 0) {
            throw std::invalid_argument("Шаг сетки должен быть положительным и конечным.");
        }
        const Grid grid{count_cells(room[0], h), count_cells(room[1], h), count_cells(room[2], h)};
        const std::array<int, 3> mode{
            parse_mode(argv[2], grid.nx), parse_mode(argv[3], grid.ny), parse_mode(argv[4], grid.nz)
        };
        simulate(h, grid, mode, argv[5]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
