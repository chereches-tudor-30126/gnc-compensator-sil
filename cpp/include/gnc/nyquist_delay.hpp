#pragma once

/**
 * @file nyquist_delay.hpp
 * @brief Generalized Nyquist analysis with exact transport delay e^{-j*omega*tau_m},
 *        diagonal Pade approximants, numerical critical gain/delay solvers,
 *        M/N circles geometry, and O(N) Thomas-algorithm Cubic Spline interpolation.
 *
 * Units: SI throughout (rad/s, s, deg, dB).
 */

#include "gnc/types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Diagonal Pade Approximation of Pure Transport Delay e^{-s * tau_m}
// -----------------------------------------------------------------------------

/**
 * @brief Generates the [order / order] diagonal Pade rational approximation of exp(-s * tau_m).
 *
 * Uses the exact coefficient recurrence:
 *   c_0 = 1,  c_k = c_{k-1} * (N - k + 1) / (k * (2*N - k + 1))
 *   P_N(s) = (sum_{k=0}^N (-1)^k * c_k * (tau_m*s)^k) / (sum_{k=0}^N c_k * (tau_m*s)^k)
 *
 * @param tau_m Transport delay [s], must be >= 0.
 * @param order Approximation order N >= 1 (typically 1 or 2).
 */
[[nodiscard]] inline TransferFunction pade_approx(double tau_m, int order = 1) {
    if (tau_m < 0.0 || !std::isfinite(tau_m)) {
        throw std::invalid_argument("pade_approx() requires finite tau_m >= 0.");
    }
    if (order < 1 || order > 10) {
        throw std::invalid_argument("pade_approx() requires order in [1, 10].");
    }
    if (tau_m == 0.0) {
        return TransferFunction(Polynomial({1.0}), Polynomial({1.0}), 0.0);
    }

    const std::size_t n = static_cast<std::size_t>(order);
    std::vector<double> den_desc(n + 1, 0.0);
    std::vector<double> num_desc(n + 1, 0.0);

    double c_k = 1.0;
    double tau_pow = 1.0;
    // Ascending index k corresponds to descending array index (n - k)
    den_desc[n] = 1.0;
    num_desc[n] = 1.0;

    for (std::size_t k = 1; k <= n; ++k) {
        const double kd = static_cast<double>(k);
        const double nd = static_cast<double>(n);
        c_k *= (nd - kd + 1.0) / (kd * (2.0 * nd - kd + 1.0));
        tau_pow *= tau_m;
        const double term = c_k * tau_pow;
        const double sign = (k % 2U == 0U) ? 1.0 : -1.0;
        den_desc[n - k] = term;
        num_desc[n - k] = sign * term;
    }

    return TransferFunction(Polynomial(std::move(num_desc)), Polynomial(std::move(den_desc)), 0.0);
}

// -----------------------------------------------------------------------------
// Unwrapped Rational Phase & Frequency Sweep
// -----------------------------------------------------------------------------

namespace detail {

/**
 * @brief Estimates the low-frequency phase sheet offset (-type * pi / 2 + gain sign)
 *        for a rational transfer function as omega -> 0+.
 */
[[nodiscard]] inline double initial_rational_phase_rad(const TransferFunction& tf, double omega_min) {
    // Count poles at origin (trailing near-zero coeffs in den) minus zeros at origin
    const auto& nc = tf.num.coeffs();
    const auto& dc = tf.den.coeffs();

    int num_zeros_at_origin = 0;
    for (std::size_t i = nc.size(); i-- > 0;) {
        if (std::abs(nc[i]) <= kDefaultTolerance) {
            ++num_zeros_at_origin;
        } else {
            break;
        }
    }

    int den_poles_at_origin = 0;
    for (std::size_t i = dc.size(); i-- > 0;) {
        if (std::abs(dc[i]) <= kDefaultTolerance) {
            ++den_poles_at_origin;
        } else {
            break;
        }
    }

    const int system_type = den_poles_at_origin - num_zeros_at_origin;
    const double num_low = nc[nc.size() - 1U - static_cast<std::size_t>(num_zeros_at_origin)];
    const double den_low = dc[dc.size() - 1U - static_cast<std::size_t>(den_poles_at_origin)];
    const double sign_offset = ((num_low / den_low) < 0.0) ? -kPi : 0.0;
    const double approx_phase = sign_offset - static_cast<double>(system_type) * (0.5 * kPi);

    // Align exact std::arg(rational(j*omega_min)) to the nearest 2*pi multiple of approx_phase
    const TransferFunction rational(tf.num, tf.den, 0.0);
    const double raw = std::arg(rational.eval_freq(omega_min));
    const double k_shift = std::round((approx_phase - raw) / kTwoPi);
    return raw + k_shift * kTwoPi;
}

[[nodiscard]] inline std::vector<double> build_frequency_grid(
    double omega_min,
    double omega_max,
    std::size_t num_points,
    bool log_spaced
) {
    if (omega_min <= 0.0 || omega_max <= omega_min || !std::isfinite(omega_min) || !std::isfinite(omega_max)) {
        throw std::invalid_argument("Frequency grid requires 0 < omega_min < omega_max.");
    }
    if (num_points < 2) {
        throw std::invalid_argument("Frequency grid requires at least 2 points.");
    }

    std::vector<double> grid(num_points);
    if (log_spaced) {
        const double log_min = std::log10(omega_min);
        const double log_max = std::log10(omega_max);
        const double step = (log_max - log_min) / static_cast<double>(num_points - 1U);
        for (std::size_t i = 0; i < num_points; ++i) {
            grid[i] = std::pow(10.0, log_min + static_cast<double>(i) * step);
        }
    } else {
        const double step = (omega_max - omega_min) / static_cast<double>(num_points - 1U);
        for (std::size_t i = 0; i < num_points; ++i) {
            grid[i] = omega_min + static_cast<double>(i) * step;
        }
    }
    return grid;
}

}  // namespace detail

/**
 * @brief Samples the frequency response H(j*omega) = G(j*omega)*exp(-j*omega*tau_m)
 *        with continuous unwrapped phase [deg].
 */
[[nodiscard]] inline std::vector<FrequencyPoint> sample_nyquist(
    const TransferFunction& tf,
    double omega_min = 1e-3,
    double omega_max = 1e3,
    std::size_t num_points = 1000,
    bool log_spaced = true
) {
    tf.validate();
    const std::vector<double> omegas = detail::build_frequency_grid(omega_min, omega_max, num_points, log_spaced);
    const TransferFunction rational(tf.num, tf.den, 0.0);

    std::vector<FrequencyPoint> pts;
    pts.reserve(num_points);

    double prev_rat_phase = detail::initial_rational_phase_rad(tf, omegas[0]);
    for (std::size_t i = 0; i < num_points; ++i) {
        const double w = omegas[i];
        const std::complex<double> g_rat = rational.eval_freq(w);
        double rat_phase = std::arg(g_rat);

        if (i == 0) {
            rat_phase = prev_rat_phase;
        } else {
            const double delta = wrap_phase_rad(rat_phase - prev_rat_phase);
            rat_phase = prev_rat_phase + delta;
            prev_rat_phase = rat_phase;
        }

        const std::complex<double> resp =
            (tf.time_delay == 0.0) ? g_rat : (g_rat * std::exp(std::complex<double>(0.0, -w * tf.time_delay)));
        const double total_phase_rad = rat_phase - w * tf.time_delay;

        pts.push_back(FrequencyPoint{
            .omega_rad_s = w,
            .response = resp,
            .magnitude_db = mag_to_db(std::abs(resp)),
            .phase_deg = rad_to_deg(total_phase_rad)
        });
    }

    return pts;
}

// -----------------------------------------------------------------------------
// Numerical Solvers: Phase Crossover, Gain Crossover, Critical Gain & Delay
// -----------------------------------------------------------------------------

struct CrossoverPoint {
    double omega_rad_s{0.0};    ///< Crossover angular frequency [rad/s]
    double magnitude{0.0};      ///< |H(j*omega)| at crossover [-]
    double phase_deg{0.0};      ///< Unwrapped phase at crossover [deg]
};

/**
 * @brief Finds the first phase crossover frequency omega_cr where unwrapped phase crosses -180 deg.
 */
[[nodiscard]] inline std::optional<CrossoverPoint> find_phase_crossover(
    const TransferFunction& tf,
    double omega_min = 1e-4,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    const auto pts = sample_nyquist(tf, omega_min, omega_max, grid_points, true);
    const TransferFunction rational(tf.num, tf.den, 0.0);

    for (std::size_t i = 0; i + 1U < pts.size(); ++i) {
        const double p0 = pts[i].phase_deg;
        const double p1 = pts[i + 1U].phase_deg;

        if ((p0 >= -180.0 && p1 <= -180.0) || (p0 <= -180.0 && p1 >= -180.0)) {
            double lo = pts[i].omega_rad_s;
            double hi = pts[i + 1U].omega_rad_s;
            double f_lo = p0 + 180.0;
            double rat_lo = deg_to_rad(p0) + lo * tf.time_delay;

            for (int iter = 0; iter < 80; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double raw_mid = std::arg(rational.eval_freq(mid));
                const double rat_mid = rat_lo + wrap_phase_rad(raw_mid - rat_lo);
                const double total_deg = rad_to_deg(rat_mid - mid * tf.time_delay);
                const double f_mid = total_deg + 180.0;

                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }

                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                    rat_lo = rat_mid;
                } else {
                    hi = mid;
                }
            }

            const double w_cr = 0.5 * (lo + hi);
            const double mag = std::abs(tf.eval_freq(w_cr));
            return CrossoverPoint{
                .omega_rad_s = w_cr,
                .magnitude = mag,
                .phase_deg = -180.0
            };
        }
    }

    return std::nullopt;
}

/**
 * @brief Finds the gain crossover frequency omega_gc where |H(j*omega)| crosses 1.0 (0 dB).
 */
[[nodiscard]] inline std::optional<CrossoverPoint> find_gain_crossover(
    const TransferFunction& tf,
    double omega_min = 1e-4,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    const auto pts = sample_nyquist(tf, omega_min, omega_max, grid_points, true);
    const TransferFunction rational(tf.num, tf.den, 0.0);

    for (std::size_t i = 0; i + 1U < pts.size(); ++i) {
        const double m0 = std::abs(pts[i].response) - 1.0;
        const double m1 = std::abs(pts[i + 1U].response) - 1.0;

        if ((m0 >= 0.0 && m1 <= 0.0) || (m0 <= 0.0 && m1 >= 0.0)) {
            double lo = pts[i].omega_rad_s;
            double hi = pts[i + 1U].omega_rad_s;
            double f_lo = m0;
            double rat_lo = deg_to_rad(pts[i].phase_deg) + lo * tf.time_delay;

            for (int iter = 0; iter < 80; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double f_mid = std::abs(tf.eval_freq(mid)) - 1.0;
                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                    const double raw_mid = std::arg(rational.eval_freq(mid));
                    rat_lo = rat_lo + wrap_phase_rad(raw_mid - rat_lo);
                } else {
                    hi = mid;
                }
            }

            const double w_gc = 0.5 * (lo + hi);
            const double raw_gc = std::arg(rational.eval_freq(w_gc));
            const double rat_gc = rat_lo + wrap_phase_rad(raw_gc - rat_lo);
            const double phase_deg = rad_to_deg(rat_gc - w_gc * tf.time_delay);

            return CrossoverPoint{
                .omega_rad_s = w_gc,
                .magnitude = 1.0,
                .phase_deg = phase_deg
            };
        }
    }

    return std::nullopt;
}

/**
 * @brief Computes the critical transport delay tau_m* [s] for a rational plant L(s) = k * G(s)
 *        at which the closed-loop system crosses the stability boundary (-180 deg, 0 dB).
 *
 * Returns +infinity if |k * G(j*omega)| < 1 for all omega, and 0.0 if already non-positive margin.
 */
[[nodiscard]] inline double find_critical_delay(
    const TransferFunction& plant,
    double k_gain = 1.0,
    double omega_min = 1e-4,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    if (k_gain <= 0.0 || !std::isfinite(k_gain)) {
        throw std::invalid_argument("find_critical_delay() requires finite k_gain > 0.");
    }
    const TransferFunction scaled(plant.num * k_gain, plant.den, 0.0);
    const auto gc = find_gain_crossover(scaled, omega_min, omega_max, grid_points);
    if (!gc.has_value()) {
        return std::numeric_limits<double>::infinity();
    }
    const double pm_rad = deg_to_rad(180.0 + gc->phase_deg);
    if (pm_rad <= 0.0) {
        return 0.0;
    }
    return pm_rad / gc->omega_rad_s;
}

/**
 * @brief Computes complete classical and delay-aware stability margins for L(s) = k_gain * tf(s).
 */
[[nodiscard]] inline MarginResult analyze_margins_with_delay(
    const TransferFunction& tf,
    double k_gain = 1.0,
    double omega_min = 1e-4,
    double omega_max = 1e3
) {
    if (k_gain <= 0.0 || !std::isfinite(k_gain)) {
        throw std::invalid_argument("analyze_margins_with_delay() requires finite k_gain > 0.");
    }
    const TransferFunction loop(tf.num * k_gain, tf.den, tf.time_delay);
    const auto pc = find_phase_crossover(loop, omega_min, omega_max);
    const auto gc = find_gain_crossover(loop, omega_min, omega_max);

    MarginResult res;
    if (pc.has_value() && pc->magnitude > kMinMagnitude) {
        res.omega_pc_rad_s = pc->omega_rad_s;
        res.gain_margin_linear = 1.0 / pc->magnitude;
        res.gain_margin_db = mag_to_db(res.gain_margin_linear);
        res.critical_gain = k_gain * res.gain_margin_linear;
    } else {
        res.gain_margin_linear = std::numeric_limits<double>::infinity();
        res.gain_margin_db = std::numeric_limits<double>::infinity();
        res.critical_gain = std::numeric_limits<double>::infinity();
    }

    if (gc.has_value()) {
        res.omega_gc_rad_s = gc->omega_rad_s;
        res.phase_margin_deg = 180.0 + gc->phase_deg;
    } else {
        res.phase_margin_deg = std::numeric_limits<double>::infinity();
    }

    res.critical_delay_s = find_critical_delay(tf, k_gain, omega_min, omega_max);
    res.is_stable = (res.gain_margin_linear > 1.0) && (res.phase_margin_deg > 0.0);
    return res;
}

// -----------------------------------------------------------------------------
// Natural Cubic Spline Interpolation via O(N) Thomas Algorithm (TemaTS1_11)
// -----------------------------------------------------------------------------

/**
 * @brief Natural cubic spline interpolant (second derivative = 0 at endpoints),
 *        solving the tridiagonal spline system in O(N) time with the Thomas algorithm.
 */
class CubicSpline {
public:
    CubicSpline() = default;

    CubicSpline(std::vector<double> x, std::vector<double> y)
        : x_(std::move(x)), y_(std::move(y)) {
        build();
    }

    /**
     * @brief Evaluates the cubic spline S(xq) at query point xq.
     *        Clamps smoothly via endpoint polynomials if xq is slightly outside [x_0, x_{N-1}].
     */
    [[nodiscard]] double eval(double xq) const {
        if (x_.size() < 2U) {
            throw std::logic_error("CubicSpline is uninitialized.");
        }
        const std::size_t n = x_.size();
        std::size_t idx = 0;
        if (xq <= x_.front()) {
            idx = 0;
        } else if (xq >= x_.back()) {
            idx = n - 2U;
        } else {
            const auto it = std::upper_bound(x_.begin(), x_.end(), xq);
            idx = static_cast<std::size_t>(std::distance(x_.begin(), it)) - 1U;
            if (idx >= n - 1U) {
                idx = n - 2U;
            }
        }

        const double dx = xq - x_[idx];
        return a_[idx] + dx * (b_[idx] + dx * (c_[idx] + dx * d_[idx]));
    }

    [[nodiscard]] std::size_t size() const noexcept { return x_.size(); }

private:
    std::vector<double> x_;
    std::vector<double> y_;
    std::vector<double> a_, b_, c_, d_;

    void build() {
        const std::size_t n = x_.size();
        if (n < 2U || y_.size() != n) {
            throw std::invalid_argument("CubicSpline requires matching x, y vectors of length >= 2.");
        }
        for (std::size_t i = 0; i + 1U < n; ++i) {
            if (!(x_[i + 1U] > x_[i]) || !std::isfinite(x_[i]) || !std::isfinite(y_[i])) {
                throw std::invalid_argument("CubicSpline requires strictly increasing finite x values.");
            }
        }
        if (!std::isfinite(x_.back()) || !std::isfinite(y_.back())) {
            throw std::invalid_argument("CubicSpline endpoints must be finite.");
        }

        const std::size_t segs = n - 1U;
        std::vector<double> h(segs);
        for (std::size_t i = 0; i < segs; ++i) {
            h[i] = x_[i + 1U] - x_[i];
        }

        std::vector<double> m(n, 0.0);  // second derivatives / 2 (c_i coefficients)
        if (n > 2U) {
            const std::size_t m_sys = n - 2U;
            std::vector<double> sub(m_sys, 0.0);
            std::vector<double> diag(m_sys, 0.0);
            std::vector<double> sup(m_sys, 0.0);
            std::vector<double> rhs(m_sys, 0.0);

            for (std::size_t i = 0; i < m_sys; ++i) {
                const std::size_t k = i + 1U;
                sub[i] = h[k - 1U];
                diag[i] = 2.0 * (h[k - 1U] + h[k]);
                sup[i] = h[k];
                rhs[i] = 3.0 * ((y_[k + 1U] - y_[k]) / h[k] - (y_[k] - y_[k - 1U]) / h[k - 1U]);
            }

            // Thomas algorithm O(N)
            for (std::size_t i = 1U; i < m_sys; ++i) {
                const double factor = sub[i] / diag[i - 1U];
                diag[i] -= factor * sup[i - 1U];
                rhs[i] -= factor * rhs[i - 1U];
            }

            m[n - 2U] = rhs[m_sys - 1U] / diag[m_sys - 1U];
            for (std::size_t i = m_sys - 1U; i-- > 0;) {
                m[i + 1U] = (rhs[i] - sup[i] * m[i + 2U]) / diag[i];
            }
        }

        a_.resize(segs);
        b_.resize(segs);
        c_.resize(segs);
        d_.resize(segs);

        for (std::size_t i = 0; i < segs; ++i) {
            a_[i] = y_[i];
            c_[i] = m[i];
            d_[i] = (m[i + 1U] - m[i]) / (3.0 * h[i]);
            b_[i] = (y_[i + 1U] - y_[i]) / h[i] - (h[i] / 3.0) * (2.0 * m[i] + m[i + 1U]);
        }
    }
};

// -----------------------------------------------------------------------------
// Constant-M and Constant-N Circles & Hodograph Intersections (TemaTS1_11)
// -----------------------------------------------------------------------------

struct CircleGeometry {
    double center_x{0.0};
    double center_y{0.0};
    double radius{0.0};
    bool is_line{false};  ///< True for degenerate M = 1 (line X = -0.5) or N = 0 (line Y = 0)
};

/**
 * @brief Returns the center and radius of a constant closed-loop magnitude circle |T| = M.
 */
[[nodiscard]] inline CircleGeometry compute_m_circle(double M_linear) {
    if (M_linear <= 0.0 || !std::isfinite(M_linear)) {
        throw std::invalid_argument("compute_m_circle() requires finite M > 0.");
    }
    const double m2 = M_linear * M_linear;
    if (std::abs(m2 - 1.0) <= kDefaultTolerance) {
        return CircleGeometry{.center_x = -0.5, .center_y = 0.0, .radius = 0.0, .is_line = true};
    }
    return CircleGeometry{
        .center_x = -m2 / (m2 - 1.0),
        .center_y = 0.0,
        .radius = M_linear / std::abs(m2 - 1.0),
        .is_line = false
    };
}

/**
 * @brief Returns the center and radius of a constant closed-loop phase circle tan(alpha) = N.
 */
[[nodiscard]] inline CircleGeometry compute_n_circle(double N_val) {
    if (!std::isfinite(N_val)) {
        throw std::invalid_argument("compute_n_circle() requires finite N.");
    }
    if (std::abs(N_val) <= kDefaultTolerance) {
        return CircleGeometry{.center_x = -0.5, .center_y = 0.0, .radius = 0.0, .is_line = true};
    }
    return CircleGeometry{
        .center_x = -0.5,
        .center_y = 1.0 / (2.0 * N_val),
        .radius = std::sqrt(N_val * N_val + 1.0) / (2.0 * std::abs(N_val)),
        .is_line = false
    };
}

/**
 * @brief Finds all frequencies omega in [omega_min, omega_max] where the open-loop hodograph
 *        L(j*omega) intersects the constant-M circle |L/(1+L)| = M_linear.
 */
[[nodiscard]] inline std::vector<FrequencyPoint> find_m_circle_intersections(
    const TransferFunction& open_loop,
    double M_linear,
    double omega_min = 1e-3,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    if (M_linear <= 0.0 || !std::isfinite(M_linear)) {
        throw std::invalid_argument("find_m_circle_intersections() requires finite M > 0.");
    }
    const auto pts = sample_nyquist(open_loop, omega_min, omega_max, grid_points, true);
    auto closed_loop_mag_err = [&](double w) {
        const std::complex<double> L = open_loop.eval_freq(w);
        const std::complex<double> T = L / (std::complex<double>(1.0, 0.0) + L);
        return std::abs(T) - M_linear;
    };

    std::vector<FrequencyPoint> intersections;
    double prev_f = closed_loop_mag_err(pts[0].omega_rad_s);
    for (std::size_t i = 0; i + 1U < pts.size(); ++i) {
        const double next_f = closed_loop_mag_err(pts[i + 1U].omega_rad_s);
        if ((prev_f >= 0.0 && next_f <= 0.0) || (prev_f <= 0.0 && next_f >= 0.0)) {
            double lo = pts[i].omega_rad_s;
            double hi = pts[i + 1U].omega_rad_s;
            double f_lo = prev_f;
            for (int iter = 0; iter < 70; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double f_mid = closed_loop_mag_err(mid);
                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                } else {
                    hi = mid;
                }
            }
            const double w_hit = 0.5 * (lo + hi);
            const std::complex<double> L_hit = open_loop.eval_freq(w_hit);
            const std::complex<double> T_hit = L_hit / (std::complex<double>(1.0, 0.0) + L_hit);
            intersections.push_back(FrequencyPoint{
                .omega_rad_s = w_hit,
                .response = T_hit,
                .magnitude_db = mag_to_db(std::abs(T_hit)),
                .phase_deg = rad_to_deg(std::arg(T_hit))
            });
        }
        prev_f = next_f;
    }
    return intersections;
}

/**
 * @brief Finds all frequencies omega in [omega_min, omega_max] where the open-loop hodograph
 *        L(j*omega) intersects the constant-N circle Im(T)/Re(T) = N_val.
 */
[[nodiscard]] inline std::vector<FrequencyPoint> find_n_circle_intersections(
    const TransferFunction& open_loop,
    double N_val,
    double omega_min = 1e-3,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    if (!std::isfinite(N_val)) {
        throw std::invalid_argument("find_n_circle_intersections() requires finite N_val.");
    }
    const auto pts = sample_nyquist(open_loop, omega_min, omega_max, grid_points, true);
    auto n_circle_residual = [&](double w) {
        const std::complex<double> L = open_loop.eval_freq(w);
        const std::complex<double> T = L / (std::complex<double>(1.0, 0.0) + L);
        return T.imag() - N_val * T.real();
    };

    std::vector<FrequencyPoint> intersections;
    double prev_f = n_circle_residual(pts[0].omega_rad_s);
    for (std::size_t i = 0; i + 1U < pts.size(); ++i) {
        const double next_f = n_circle_residual(pts[i + 1U].omega_rad_s);
        if ((prev_f >= 0.0 && next_f <= 0.0) || (prev_f <= 0.0 && next_f >= 0.0)) {
            double lo = pts[i].omega_rad_s;
            double hi = pts[i + 1U].omega_rad_s;
            double f_lo = prev_f;
            for (int iter = 0; iter < 70; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double f_mid = n_circle_residual(mid);
                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                } else {
                    hi = mid;
                }
            }
            const double w_hit = 0.5 * (lo + hi);
            const std::complex<double> L_hit = open_loop.eval_freq(w_hit);
            const std::complex<double> T_hit = L_hit / (std::complex<double>(1.0, 0.0) + L_hit);
            intersections.push_back(FrequencyPoint{
                .omega_rad_s = w_hit,
                .response = T_hit,
                .magnitude_db = mag_to_db(std::abs(T_hit)),
                .phase_deg = rad_to_deg(std::arg(T_hit))
            });
        }
        prev_f = next_f;
    }
    return intersections;
}

}  // namespace gnc
