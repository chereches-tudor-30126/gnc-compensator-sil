#pragma once

/**
 * @file nichols.hpp
 * @brief Nichols chart mapping (constant-M contours in phase-dB coordinates) and
 *        automatic closed-loop resonant peak (M_r) & bandwidth (omega_BW) extraction.
 *
 * Units: SI throughout (rad/s, deg, dB).
 */

#include "gnc/nyquist_delay.hpp"
#include "gnc/types.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Nichols Chart Coordinates & Constant-M Contours (TemaTS2_3)
// -----------------------------------------------------------------------------

struct NicholsPoint {
    double omega_rad_s{0.0};            ///< Angular frequency [rad/s]
    double open_loop_phase_deg{0.0};    ///< Unwrapped open-loop phase angle(L(j*w)) [deg]
    double open_loop_mag_db{0.0};       ///< Open-loop magnitude |L(j*w)| [dB]
    double closed_loop_mag_db{0.0};     ///< Closed-loop magnitude |T(j*w)| [dB]
    double closed_loop_phase_deg{0.0};  ///< Closed-loop phase angle(T(j*w)) [deg]
};

struct NicholsContourPoint {
    double phase_deg{0.0};   ///< Open-loop phase mapped into [-360, 0] [deg]
    double mag_db{0.0};      ///< Open-loop magnitude [dB]
};

/**
 * @brief Generates a constant closed-loop magnitude contour (M_dB = const)
 *        in Nichols coordinates (phase [deg], open-loop magnitude [dB]).
 *
 * @param m_db       Closed-loop magnitude level in dB (cannot be 0 dB for closed loop circle).
 * @param num_points Number of points along the contour.
 */
[[nodiscard]] inline std::vector<NicholsContourPoint> nichols_m_contour(
    double m_db,
    std::size_t num_points = 361
) {
    if (!std::isfinite(m_db)) {
        throw std::invalid_argument("nichols_m_contour() requires finite m_db.");
    }
    if (num_points < 8) {
        throw std::invalid_argument("nichols_m_contour() requires at least 8 points.");
    }

    const double M = db_to_mag(m_db);
    const CircleGeometry circle = compute_m_circle(M);

    std::vector<NicholsContourPoint> contour;
    contour.reserve(num_points);

    if (circle.is_line) {
        // M = 0 dB (M = 1): X = -0.5, Y swept symmetrically
        for (std::size_t i = 0; i < num_points; ++i) {
            const double t = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(num_points - 1U);
            const double y = 10.0 * t;
            const double x = -0.5;
            double ph = rad_to_deg(std::atan2(y, x));
            if (ph > 0.0) {
                ph -= 360.0;
            }
            contour.push_back(NicholsContourPoint{
                .phase_deg = ph,
                .mag_db = mag_to_db(std::hypot(x, y))
            });
        }
        return contour;
    }

    for (std::size_t i = 0; i < num_points; ++i) {
        const double theta = kTwoPi * static_cast<double>(i) / static_cast<double>(num_points - 1U);
        const double x = circle.center_x + circle.radius * std::cos(theta);
        const double y = circle.center_y + circle.radius * std::sin(theta);
        double ph = rad_to_deg(std::atan2(y, x));
        if (ph > 0.0) {
            ph -= 360.0;
        }
        contour.push_back(NicholsContourPoint{
            .phase_deg = ph,
            .mag_db = mag_to_db(std::hypot(x, y))
        });
    }

    return contour;
}

// -----------------------------------------------------------------------------
// Closed-Loop Resonance M_r & Bandwidth omega_BW Extraction
// -----------------------------------------------------------------------------

struct NicholsAnalysisResult {
    double resonant_peak_mr_db{0.0};         ///< Resonant peak M_r [dB] (+inf at critical point)
    double resonant_peak_mr_linear{0.0};     ///< Resonant peak M_r linear (+inf at critical point)
    double resonant_freq_omega_r{0.0};       ///< Frequency where M_r occurs [rad/s]
    double dc_closed_loop_db{0.0};           ///< M(0)_dB = |T(0)| [dB]
    double bandwidth_omega_bw{0.0};          ///< -3 dB bandwidth where |T(jw)| = M(0)_dB - 3 dB [rad/s]
    bool passes_through_critical_point{false}; ///< True when L(jw) hits (-180 deg, 0 dB) => M_r -> inf
    std::vector<NicholsPoint> curve;         ///< Evaluated Nichols trajectory
};

namespace detail {

[[nodiscard]] inline double closed_loop_mag(const TransferFunction& open_loop, double omega) {
    const std::complex<double> L = open_loop.eval_freq(omega);
    const std::complex<double> denom = std::complex<double>(1.0, 0.0) + L;
    const double denom_abs = std::abs(denom);
    if (denom_abs <= 1e-12) {
        return std::numeric_limits<double>::infinity();
    }
    return std::abs(L) / denom_abs;
}

[[nodiscard]] inline double compute_dc_closed_loop_mag(const TransferFunction& open_loop) {
    // Check if open_loop has poles at s = 0 (integrator -> |L(0)| = inf => T(0) = 1)
    const auto& dc = open_loop.den.coeffs();
    if (!dc.empty() && std::abs(dc.back()) <= kDefaultTolerance) {
        return 1.0;
    }
    const double k0 = open_loop.dc_gain();
    const double denom = 1.0 + k0;
    if (std::abs(denom) <= kMinMagnitude) {
        return std::numeric_limits<double>::infinity();
    }
    return std::abs(k0 / denom);
}

}  // namespace detail

/**
 * @brief Analyzes an open-loop TransferFunction on the Nichols chart, extracting:
 *        - Resonant peak M_r [dB] and resonant frequency omega_r [rad/s]
 *        - Critical point singularity detection (-180 deg, 0 dB -> M_r = +inf)
 *        - Closed-loop -3 dB bandwidth omega_BW relative to M(0)_dB
 */
[[nodiscard]] inline NicholsAnalysisResult analyze_nichols(
    const TransferFunction& open_loop,
    double omega_min = 1e-3,
    double omega_max = 1e3,
    std::size_t num_points = 1500
) {
    const auto ol_pts = sample_nyquist(open_loop, omega_min, omega_max, num_points, true);

    std::vector<NicholsPoint> curve;
    curve.reserve(ol_pts.size());

    double max_t_mag = 0.0;
    std::size_t peak_idx = 0;
    double min_dist_to_minus1 = std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < ol_pts.size(); ++i) {
        const std::complex<double> L = ol_pts[i].response;
        const std::complex<double> one_plus_L = std::complex<double>(1.0, 0.0) + L;
        const double dist = std::abs(one_plus_L);
        if (dist < min_dist_to_minus1) {
            min_dist_to_minus1 = dist;
        }

        double t_mag = 0.0;
        double t_db = 0.0;
        double t_ph = 0.0;
        if (dist <= 1e-12) {
            t_mag = std::numeric_limits<double>::infinity();
            t_db = std::numeric_limits<double>::infinity();
            t_ph = -90.0;
        } else {
            const std::complex<double> T = L / one_plus_L;
            t_mag = std::abs(T);
            t_db = mag_to_db(t_mag);
            t_ph = rad_to_deg(std::arg(T));
        }

        if (t_mag > max_t_mag) {
            max_t_mag = t_mag;
            peak_idx = i;
        }

        curve.push_back(NicholsPoint{
            .omega_rad_s = ol_pts[i].omega_rad_s,
            .open_loop_phase_deg = ol_pts[i].phase_deg,
            .open_loop_mag_db = ol_pts[i].magnitude_db,
            .closed_loop_mag_db = t_db,
            .closed_loop_phase_deg = t_ph
        });
    }

    // Refine peak via golden-section search around peak_idx
    double w_r = curve[peak_idx].omega_rad_s;
    double mr_lin = max_t_mag;
    if (peak_idx > 0 && peak_idx + 1U < curve.size() && std::isfinite(mr_lin)) {
        double a = curve[peak_idx - 1U].omega_rad_s;
        double b = curve[peak_idx + 1U].omega_rad_s;
        constexpr double kInvPhi = 0.6180339887498949;
        double c = b - kInvPhi * (b - a);
        double d = a + kInvPhi * (b - a);
        double fc = detail::closed_loop_mag(open_loop, c);
        double fd = detail::closed_loop_mag(open_loop, d);

        for (int iter = 0; iter < 80; ++iter) {
            if (!std::isfinite(fc) || !std::isfinite(fd) || (b - a) <= 1e-12 * std::max(1.0, c)) {
                break;
            }
            if (fc < fd) {
                a = c;
                c = d;
                fc = fd;
                d = a + kInvPhi * (b - a);
                fd = detail::closed_loop_mag(open_loop, d);
            } else {
                b = d;
                d = c;
                fd = fc;
                c = b - kInvPhi * (b - a);
                fc = detail::closed_loop_mag(open_loop, c);
            }
        }
        w_r = 0.5 * (a + b);
        mr_lin = detail::closed_loop_mag(open_loop, w_r);
    }

    // Check if hodograph crosses (-180 deg, 0 dB) closely
    bool hits_critical = !std::isfinite(mr_lin) || (min_dist_to_minus1 < 1e-4) || (mr_lin > 1e4);
    if (!hits_critical) {
        // Also check bracketed gain crossover for exact critical point passage
        const auto gc = find_gain_crossover(open_loop, omega_min, omega_max, num_points);
        if (gc.has_value() && std::abs(wrap_phase_deg(gc->phase_deg) - (-180.0)) < 0.05) {
            // Very near -180 deg at |L| = 1 -> check |1 + L(j*w_gc)|
            const double dist_gc = std::abs(std::complex<double>(1.0, 0.0) + open_loop.eval_freq(gc->omega_rad_s));
            if (dist_gc < 1e-3) {
                hits_critical = true;
                w_r = gc->omega_rad_s;
            }
        }
    }

    const double mr_db = hits_critical
        ? std::numeric_limits<double>::infinity()
        : mag_to_db(mr_lin);
    if (hits_critical) {
        mr_lin = std::numeric_limits<double>::infinity();
    }

    const double dc_mag = detail::compute_dc_closed_loop_mag(open_loop);
    const double dc_db = std::isfinite(dc_mag) ? mag_to_db(dc_mag) : std::numeric_limits<double>::infinity();
    const double bw_target_db = dc_db - 3.0;

    // Find bandwidth omega_BW: first downward crossing of (M(0)_dB - 3 dB) after peak_idx
    double w_bw = 0.0;
    const std::size_t start_search = (peak_idx < curve.size()) ? peak_idx : 0U;
    for (std::size_t i = start_search; i + 1U < curve.size(); ++i) {
        const double m0 = curve[i].closed_loop_mag_db - bw_target_db;
        const double m1 = curve[i + 1U].closed_loop_mag_db - bw_target_db;
        if (m0 >= 0.0 && m1 <= 0.0) {
            double lo = curve[i].omega_rad_s;
            double hi = curve[i + 1U].omega_rad_s;
            double f_lo = m0;
            for (int iter = 0; iter < 70; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double f_mid = mag_to_db(detail::closed_loop_mag(open_loop, mid)) - bw_target_db;
                if (std::abs(f_mid) <= 1e-11 || (hi - lo) <= 1e-12 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if (f_lo >= 0.0 && f_mid >= 0.0) {
                    lo = mid;
                    f_lo = f_mid;
                } else {
                    hi = mid;
                }
            }
            w_bw = 0.5 * (lo + hi);
            break;
        }
    }

    return NicholsAnalysisResult{
        .resonant_peak_mr_db = mr_db,
        .resonant_peak_mr_linear = mr_lin,
        .resonant_freq_omega_r = w_r,
        .dc_closed_loop_db = dc_db,
        .bandwidth_omega_bw = w_bw,
        .passes_through_critical_point = hits_critical,
        .curve = std::move(curve)
    };
}

}  // namespace gnc
