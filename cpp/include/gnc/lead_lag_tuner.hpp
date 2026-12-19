#pragma once

/**
 * @file lead_lag_tuner.hpp
 * @brief Analytical lead-lag compensator analysis, gain/phase-margin synthesis,
 *        unity-gain physical feasibility check, and 6-method c2d discretization
 *        (ZOH, FOH, Forward Euler, Backward Euler, Tustin, Pre-warped Tustin).
 *
 * Units: SI throughout (rad/s, s, deg, dB).
 */

#include "gnc/nyquist_delay.hpp"
#include "gnc/state_space.hpp"
#include "gnc/types.hpp"

#include <Eigen/Dense>
#include <unsupported/Eigen/MatrixFunctions>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Lead-Lag Compensator Analysis (TemaTS2_1)
// -----------------------------------------------------------------------------

/**
 * @brief Parameters and frequency-domain characteristics of a first-order lead/lag cell:
 *        K(s) = kc * (T1 * s + 1) / (T2 * s + 1)
 */
struct LeadLagParams {
    double kc{1.0};               ///< Static gain k_c [-]
    double T1{1.0};               ///< Zero time constant T_1 [s]
    double T2{1.0};               ///< Pole time constant T_2 [s]
    double alpha{1.0};            ///< Pole-zero ratio T_1 / T_2 (> 1 lead, < 1 lag)
    double omega_m_rad_s{1.0};    ///< Center frequency omega_m = 1 / sqrt(T_1 * T_2) [rad/s]
    double phi_m_rad{0.0};        ///< Extremal phase shift phi_m [rad]
    double phi_m_deg{0.0};        ///< Extremal phase shift phi_m [deg]
    double mag_at_wm_linear{1.0}; ///< |K(j*omega_m)| = kc * sqrt(T_1 / T_2) [-]
    double mag_at_wm_db{0.0};     ///< 20 * log10(|K(j*omega_m)|) [dB]
    TransferFunction tf;          ///< Continuous-time TransferFunction K(s)
};

/**
 * @brief Analytically evaluates a lead/lag compensator K(s) = kc * (T1*s + 1) / (T2*s + 1).
 * @throws std::invalid_argument if kc <= 0, T1 <= 0, or T2 <= 0.
 */
[[nodiscard]] inline LeadLagParams analyze_lead_lag(double kc, double T1, double T2) {
    if (kc <= 0.0 || !std::isfinite(kc)) {
        throw std::invalid_argument("analyze_lead_lag() requires finite kc > 0.");
    }
    if (T1 <= 0.0 || !std::isfinite(T1) || T2 <= 0.0 || !std::isfinite(T2)) {
        throw std::invalid_argument("analyze_lead_lag() requires finite T1 > 0 and T2 > 0.");
    }

    const double alpha = T1 / T2;
    const double omega_m = 1.0 / std::sqrt(T1 * T2);
    const double phi_m_rad = std::asin((T1 - T2) / (T1 + T2));
    const double mag_wm = kc * std::sqrt(alpha);

    return LeadLagParams{
        .kc = kc,
        .T1 = T1,
        .T2 = T2,
        .alpha = alpha,
        .omega_m_rad_s = omega_m,
        .phi_m_rad = phi_m_rad,
        .phi_m_deg = rad_to_deg(phi_m_rad),
        .mag_at_wm_linear = mag_wm,
        .mag_at_wm_db = mag_to_db(mag_wm),
        .tf = TransferFunction(Polynomial({kc * T1, kc}), Polynomial({T2, 1.0}), 0.0)
    };
}

// -----------------------------------------------------------------------------
// Gain-Margin Synthesis & Physical Feasibility Check (TemaTS2_2)
// -----------------------------------------------------------------------------

/**
 * @brief Synthesizes a unity-gain (kc = 1) lead/lag cell centered at the plant's
 *        phase crossover frequency omega_pc such that |Hp(j*omega_pc)| * sqrt(alpha) = m_k.
 *
 * @param plant                  Open-loop plant Hp(s).
 * @param target_mag_at_pc_mk    Target loop magnitude m_k at omega_pc (e.g., m_k = 0.5 for 6 dB GM).
 * @param omega_min              Minimum sweep frequency [rad/s].
 * @param omega_max              Maximum sweep frequency [rad/s].
 */
[[nodiscard]] inline LeadLagParams synthesize_lead_gain_margin(
    const TransferFunction& plant,
    double target_mag_at_pc_mk,
    double omega_min = 1e-4,
    double omega_max = 1e3
) {
    if (target_mag_at_pc_mk <= 0.0 || !std::isfinite(target_mag_at_pc_mk)) {
        throw std::invalid_argument("synthesize_lead_gain_margin() requires finite m_k > 0.");
    }
    const auto pc = find_phase_crossover(plant, omega_min, omega_max);
    if (!pc.has_value() || pc->magnitude <= kMinMagnitude) {
        throw std::runtime_error(
            "Plant has no finite phase crossover (-180 deg) in the frequency range."
        );
    }

    const double sqrt_alpha = target_mag_at_pc_mk / pc->magnitude;
    const double T1 = sqrt_alpha / pc->omega_rad_s;
    const double T2 = 1.0 / (pc->omega_rad_s * sqrt_alpha);
    return analyze_lead_lag(1.0, T1, T2);
}

/**
 * @brief Result of checking whether a unity-gain (kc = 1) phase-lead compensator
 *        can physically satisfy a target phase margin on a given plant.
 */
struct FeasibilityResult {
    bool feasible{false};                  ///< True if a valid frequency omega_t exists
    std::optional<LeadLagParams> params;   ///< Synthesized kc = 1 lead compensator when feasible
    double max_phase_surplus_deg{-180.0};  ///< max(phi_available - phi_required) over |G| < 1 [deg]
    double best_omega_rad_s{0.0};          ///< Frequency achieving max_phase_surplus_deg [rad/s]
    std::string diagnostic;                ///< Human-readable engineering diagnostic
};

/**
 * @brief Checks whether a unity-gain (kc = 1) lead compensator K(s) = (T1*s + 1)/(T2*s + 1)
 *        can achieve `target_pm_deg` with crossover at omega_t = omega_m = 1/sqrt(T1*T2).
 *
 * At any candidate omega_t where |G(j*omega_t)| < 1:
 *   alpha = 1 / |G(j*omega_t)|^2 > 1
 *   phi_available(omega_t) = asin((alpha - 1) / (alpha + 1))
 *   phi_required(omega_t)  = (-180 deg + target_pm_deg) - angle(G(j*omega_t))
 *
 * Physical infeasibility occurs when phi_available < phi_required across the entire |G| < 1 domain.
 */
[[nodiscard]] inline FeasibilityResult check_unity_gain_lead_feasibility(
    const TransferFunction& plant,
    double target_pm_deg,
    double omega_min = 1e-3,
    double omega_max = 1e3,
    std::size_t grid_points = 2000
) {
    if (target_pm_deg <= 0.0 || target_pm_deg >= 90.0 || !std::isfinite(target_pm_deg)) {
        throw std::invalid_argument("target_pm_deg must be in (0, 90) deg.");
    }

    const auto pts = sample_nyquist(plant, omega_min, omega_max, grid_points, true);

    bool found_attenuation_region = false;
    double max_surplus = -std::numeric_limits<double>::infinity();
    double best_w = 0.0;
    std::optional<double> feasible_w;

    for (const auto& pt : pts) {
        const double mag = std::abs(pt.response);
        if (mag >= 1.0 || mag <= kMinMagnitude) {
            continue;
        }
        found_attenuation_region = true;

        const double alpha = 1.0 / (mag * mag);
        const double phi_avail_deg = rad_to_deg(std::asin((alpha - 1.0) / (alpha + 1.0)));
        const double phi_req_deg = (-180.0 + target_pm_deg) - pt.phase_deg;
        const double surplus = phi_avail_deg - phi_req_deg;

        if (surplus > max_surplus) {
            max_surplus = surplus;
            best_w = pt.omega_rad_s;
        }
        if (surplus >= 0.0 && !feasible_w.has_value()) {
            feasible_w = pt.omega_rad_s;
        }
    }

    if (!found_attenuation_region) {
        return FeasibilityResult{
            .feasible = false,
            .params = std::nullopt,
            .max_phase_surplus_deg = -180.0,
            .best_omega_rad_s = 0.0,
            .diagnostic = "Infeasible with kc = 1: |G(j*w)| >= 1 across the entire frequency sweep."
        };
    }

    if (max_surplus < 0.0 || !feasible_w.has_value()) {
        std::ostringstream oss;
        oss << "Infeasible with kc = 1: phi_available(w) < phi_required(w) over the entire |G| < 1 domain "
            << "(best surplus = " << max_surplus << " deg at w = " << best_w
            << " rad/s). Adjustable gain kc < 1 is required.";
        return FeasibilityResult{
            .feasible = false,
            .params = std::nullopt,
            .max_phase_surplus_deg = max_surplus,
            .best_omega_rad_s = best_w,
            .diagnostic = oss.str()
        };
    }

    // Use the frequency maximizing phase surplus for robust margin
    const double w_opt = best_w;
    const double mag_opt = std::abs(plant.eval_freq(w_opt));
    const double sqrt_alpha = 1.0 / mag_opt;
    const double T1 = sqrt_alpha / w_opt;
    const double T2 = 1.0 / (w_opt * sqrt_alpha);
    const LeadLagParams params = analyze_lead_lag(1.0, T1, T2);

    return FeasibilityResult{
        .feasible = true,
        .params = params,
        .max_phase_surplus_deg = max_surplus,
        .best_omega_rad_s = w_opt,
        .diagnostic = "Feasible with unity gain kc = 1."
    };
}

// -----------------------------------------------------------------------------
// Complete Lead-Lag Synthesis with Adjustable Gain k_c (TemaTS2_5)
// -----------------------------------------------------------------------------

/**
 * @brief Synthesizes K(s) = kc * (T1*s + 1) / (T2*s + 1) imposing:
 *        - Center frequency omega_m = omega_t
 *        - Closed-loop phase margin target_pm_deg at omega_t:
 *            phi_m = (-180 deg + target_pm_deg) - unwrapped_phase(G(j*omega_t))
 *        - Gain crossover |K(j*omega_t) * G(j*omega_t)| = 1 => kc = 1 / (sqrt(alpha) * |G(j*omega_t)|)
 */
[[nodiscard]] inline LeadLagParams synthesize_lead_lag_with_gain(
    const TransferFunction& plant,
    double omega_t_rad_s,
    double target_pm_deg
) {
    if (omega_t_rad_s <= 0.0 || !std::isfinite(omega_t_rad_s)) {
        throw std::invalid_argument("synthesize_lead_lag_with_gain() requires finite omega_t > 0.");
    }
    if (target_pm_deg <= 0.0 || target_pm_deg >= 180.0 || !std::isfinite(target_pm_deg)) {
        throw std::invalid_argument("synthesize_lead_lag_with_gain() requires target_pm_deg in (0, 180).");
    }

    // Obtain unwrapped phase of plant at omega_t via continuous sweep from low frequency
    const double w_start = std::min(1e-3, 0.05 * omega_t_rad_s);
    const auto pts = sample_nyquist(plant, w_start, omega_t_rad_s, 400, true);
    const double plant_phase_deg = pts.back().phase_deg;
    const double plant_mag = std::abs(pts.back().response);
    if (plant_mag <= kMinMagnitude) {
        throw std::runtime_error("Plant magnitude at omega_t is near zero.");
    }

    const double phi_m_deg = (-180.0 + target_pm_deg) - plant_phase_deg;
    if (std::abs(phi_m_deg) >= 89.9) {
        throw std::runtime_error(
            "Required phase shift |phi_m| >= 90 deg cannot be achieved by a single lead-lag cell."
        );
    }

    const double phi_m_rad = deg_to_rad(phi_m_deg);
    const double sin_phi = std::sin(phi_m_rad);
    const double alpha = (1.0 + sin_phi) / (1.0 - sin_phi);
    const double sqrt_alpha = std::sqrt(alpha);

    const double T1 = sqrt_alpha / omega_t_rad_s;
    const double T2 = 1.0 / (omega_t_rad_s * sqrt_alpha);
    const double kc = 1.0 / (sqrt_alpha * plant_mag);

    return analyze_lead_lag(kc, T1, T2);
}

// -----------------------------------------------------------------------------
// Multi-Method Continuous-to-Discrete (c2d) Discretization (TemaTS2_5)
// -----------------------------------------------------------------------------

enum class DiscretizationMethod {
    ZOH,
    FOH,
    ForwardEuler,
    BackwardEuler,
    Tustin,
    TustinPrewarp
};

struct DiscreteStateSpace {
    StateSpace sys;     ///< Discrete state-space (Ad, Bd, Cd, Dd)
    double Ts{0.1};     ///< Sampling period [s]
};

namespace detail {

/**
 * @brief Converts a SISO DiscreteStateSpace into a DiscreteTF using the Faddeev-LeVerrier algorithm:
 *        H(z) = Dd + Cd * adj(z*I - Ad) * Bd / det(z*I - Ad).
 */
[[nodiscard]] inline DiscreteTF siso_discrete_ss_to_tf(const DiscreteStateSpace& dss) {
    dss.sys.validate();
    if (!dss.sys.is_siso()) {
        throw std::logic_error("siso_discrete_ss_to_tf() requires a SISO system.");
    }

    const Eigen::Index n = dss.sys.num_states();
    const double d_val = dss.sys.D(0, 0);
    if (n == 0) {
        return DiscreteTF(Polynomial({d_val}), Polynomial({1.0}), dss.Ts);
    }

    const std::size_t nu = static_cast<std::size_t>(n);
    std::vector<double> den_desc(nu + 1U, 0.0);
    std::vector<double> num_sp_desc(nu + 1U, 0.0);  // strictly proper part

    den_desc[0] = 1.0;
    Eigen::MatrixXd R = Eigen::MatrixXd::Identity(n, n);

    for (Eigen::Index k = 1; k <= n; ++k) {
        const std::size_t ku = static_cast<std::size_t>(k);
        const double cb = (dss.sys.C * R * dss.sys.B)(0, 0);
        num_sp_desc[ku] = cb;

        const Eigen::MatrixXd AR = dss.sys.A * R;
        const double c_k = -AR.trace() / static_cast<double>(k);
        den_desc[ku] = c_k;

        if (k < n) {
            R = AR + c_k * Eigen::MatrixXd::Identity(n, n);
        }
    }

    std::vector<double> num_desc(nu + 1U, 0.0);
    for (std::size_t i = 0; i <= nu; ++i) {
        num_desc[i] = d_val * den_desc[i] + num_sp_desc[i];
    }

    return DiscreteTF(Polynomial(std::move(num_desc)), Polynomial(std::move(den_desc)), dss.Ts);
}

/**
 * @brief Computes P(x) raised to integer power `exp` by repeated multiplication.
 */
[[nodiscard]] inline Polynomial poly_pow(const Polynomial& base, std::size_t exp) {
    Polynomial res({1.0});
    for (std::size_t i = 0; i < exp; ++i) {
        res = res * base;
    }
    return res;
}

/**
 * @brief Substitutes s <- alpha(z) / beta(z) into a proper continuous TransferFunction.
 */
[[nodiscard]] inline DiscreteTF substitute_s_rational(
    const TransferFunction& tf,
    const Polynomial& alpha_z,
    const Polynomial& beta_z,
    double Ts
) {
    tf.validate();
    if (tf.time_delay > 0.0) {
        throw std::invalid_argument("Rational c2d substitution does not support time_delay > 0.");
    }
    if (!tf.is_proper()) {
        throw std::invalid_argument("c2d() requires a proper TransferFunction.");
    }

    const std::size_t n = tf.order();
    const auto& num_c = tf.num.coeffs();
    const auto& den_c = tf.den.coeffs();

    // Pad numerator to degree n for homogeneous substitution
    std::vector<double> b(n + 1U, 0.0);
    const std::size_t offset = (n + 1U) - num_c.size();
    for (std::size_t i = 0; i < num_c.size(); ++i) {
        b[offset + i] = num_c[i];
    }

    Polynomial num_z({0.0});
    Polynomial den_z({0.0});

    for (std::size_t k = 0; k <= n; ++k) {
        const std::size_t power_s = n - k;
        const std::size_t power_beta = k;
        const Polynomial basis = poly_pow(alpha_z, power_s) * poly_pow(beta_z, power_beta);
        if (std::abs(b[k]) > 0.0) {
            num_z = num_z + basis * b[k];
        }
        if (std::abs(den_c[k]) > 0.0) {
            den_z = den_z + basis * den_c[k];
        }
    }

    // Normalize by leading coefficient of den_z for clean monic denominator
    const double lead = den_z.coeffs().front();
    if (std::abs(lead) <= kMinMagnitude) {
        throw std::runtime_error("Discrete denominator vanished during c2d transformation.");
    }
    const double inv_lead = 1.0 / lead;
    return DiscreteTF(num_z * inv_lead, den_z * inv_lead, Ts);
}

}  // namespace detail

/**
 * @brief Discretizes a continuous StateSpace model at sampling period Ts [s].
 *
 * Implements exact matrix-exponential Van Loan formulations for ZOH and FOH,
 * as well as Forward Euler, Backward Euler, Tustin, and Pre-warped Tustin.
 */
[[nodiscard]] inline DiscreteStateSpace discretize_state_space(
    const StateSpace& sys,
    double Ts,
    DiscretizationMethod method,
    double prewarp_omega_rad_s = 0.0
) {
    sys.validate();
    if (Ts <= 0.0 || !std::isfinite(Ts)) {
        throw std::invalid_argument("discretize_state_space() requires finite Ts > 0.");
    }

    const Eigen::Index n = sys.num_states();
    const Eigen::Index m = sys.num_inputs();
    const Eigen::Index p = sys.num_outputs();

    if (n == 0) {
        return DiscreteStateSpace{.sys = sys, .Ts = Ts};
    }

    switch (method) {
        case DiscretizationMethod::ZOH: {
            Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n + m, n + m);
            M.topLeftCorner(n, n) = sys.A * Ts;
            M.topRightCorner(n, m) = sys.B * Ts;

            const Eigen::MatrixXd expM = M.exp();
            const Eigen::MatrixXd Ad = expM.topLeftCorner(n, n);
            const Eigen::MatrixXd Bd = expM.topRightCorner(n, m);
            return DiscreteStateSpace{
                .sys = StateSpace(Ad, Bd, sys.C, sys.D),
                .Ts = Ts
            };
        }

        case DiscretizationMethod::FOH: {
            Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n + 2 * m, n + 2 * m);
            M.block(0, 0, n, n) = sys.A * Ts;
            M.block(0, n, n, m) = sys.B * Ts;
            M.block(n, n + m, m, m) = Eigen::MatrixXd::Identity(m, m);

            const Eigen::MatrixXd expM = M.exp();
            const Eigen::MatrixXd Phi = expM.block(0, 0, n, n);
            const Eigen::MatrixXd Gamma1 = expM.block(0, n, n, m);
            const Eigen::MatrixXd Gamma2 = expM.block(0, n + m, n, m);

            const Eigen::MatrixXd I_n = Eigen::MatrixXd::Identity(n, n);
            const Eigen::MatrixXd Ad = Phi;
            const Eigen::MatrixXd Bd = Gamma1 + (Phi - I_n) * Gamma2;
            const Eigen::MatrixXd Cd = sys.C;
            const Eigen::MatrixXd Dd = sys.D + sys.C * Gamma2;
            return DiscreteStateSpace{
                .sys = StateSpace(Ad, Bd, Cd, Dd),
                .Ts = Ts
            };
        }

        case DiscretizationMethod::ForwardEuler: {
            const Eigen::MatrixXd Ad = Eigen::MatrixXd::Identity(n, n) + Ts * sys.A;
            const Eigen::MatrixXd Bd = Ts * sys.B;
            return DiscreteStateSpace{
                .sys = StateSpace(Ad, Bd, sys.C, sys.D),
                .Ts = Ts
            };
        }

        case DiscretizationMethod::BackwardEuler: {
            const Eigen::MatrixXd I_n = Eigen::MatrixXd::Identity(n, n);
            const Eigen::MatrixXd inv = (I_n - Ts * sys.A).fullPivLu().inverse();
            const Eigen::MatrixXd Ad = inv;
            const Eigen::MatrixXd Bd = inv * inv * (Ts * sys.B);
            const Eigen::MatrixXd Cd = sys.C;
            const Eigen::MatrixXd Dd = sys.D + sys.C * inv * (Ts * sys.B);
            return DiscreteStateSpace{
                .sys = StateSpace(Ad, Bd, Cd, Dd),
                .Ts = Ts
            };
        }

        case DiscretizationMethod::Tustin:
        case DiscretizationMethod::TustinPrewarp: {
            double kappa = 2.0 / Ts;
            if (method == DiscretizationMethod::TustinPrewarp) {
                if (prewarp_omega_rad_s <= 0.0 || !std::isfinite(prewarp_omega_rad_s)) {
                    throw std::invalid_argument(
                        "TustinPrewarp requires finite prewarp_omega_rad_s > 0."
                    );
                }
                const double half_angle = 0.5 * prewarp_omega_rad_s * Ts;
                if (half_angle >= 0.5 * kPi) {
                    throw std::invalid_argument(
                        "Pre-warping frequency must be strictly below Nyquist frequency (pi / Ts)."
                    );
                }
                kappa = prewarp_omega_rad_s / std::tan(half_angle);
            }

            // Bilinear transform: s = kappa * (z - 1) / (z + 1)
            const Eigen::MatrixXd I_n = Eigen::MatrixXd::Identity(n, n);
            const Eigen::MatrixXd M = (kappa * I_n - sys.A).fullPivLu().inverse();
            const Eigen::MatrixXd Ad = M * (kappa * I_n + sys.A);
            const double sqrt_2k = std::sqrt(2.0 * kappa);
            const Eigen::MatrixXd Bd = sqrt_2k * M * sys.B;
            const Eigen::MatrixXd Cd = sqrt_2k * sys.C * M;
            const Eigen::MatrixXd Dd = sys.D + sys.C * M * sys.B;
            (void)p;
            return DiscreteStateSpace{
                .sys = StateSpace(Ad, Bd, Cd, Dd),
                .Ts = Ts
            };
        }
    }

    throw std::invalid_argument("Unsupported DiscretizationMethod.");
}

/**
 * @brief Discretizes a continuous SISO TransferFunction at sampling period Ts [s]
 *        using one of the 6 discretization methods.
 */
[[nodiscard]] inline DiscreteTF c2d(
    const TransferFunction& tf,
    double Ts,
    DiscretizationMethod method,
    double prewarp_omega_rad_s = 0.0
) {
    tf.validate();
    if (Ts <= 0.0 || !std::isfinite(Ts)) {
        throw std::invalid_argument("c2d() requires finite Ts > 0.");
    }
    if (tf.time_delay > 0.0) {
        throw std::invalid_argument("c2d() currently requires time_delay == 0.0.");
    }
    if (!tf.is_proper()) {
        throw std::invalid_argument("c2d() requires a proper TransferFunction.");
    }

    switch (method) {
        case DiscretizationMethod::ZOH:
        case DiscretizationMethod::FOH: {
            const StateSpace ss = to_fcc(tf);
            const DiscreteStateSpace dss = discretize_state_space(ss, Ts, method, prewarp_omega_rad_s);
            return detail::siso_discrete_ss_to_tf(dss);
        }
        case DiscretizationMethod::ForwardEuler:
            return detail::substitute_s_rational(
                tf,
                Polynomial({1.0, -1.0}),
                Polynomial({Ts}),
                Ts
            );
        case DiscretizationMethod::BackwardEuler:
            return detail::substitute_s_rational(
                tf,
                Polynomial({1.0, -1.0}),
                Polynomial({Ts, 0.0}),
                Ts
            );
        case DiscretizationMethod::Tustin:
            return detail::substitute_s_rational(
                tf,
                Polynomial({2.0, -2.0}),
                Polynomial({Ts, Ts}),
                Ts
            );
        case DiscretizationMethod::TustinPrewarp: {
            if (prewarp_omega_rad_s <= 0.0 || !std::isfinite(prewarp_omega_rad_s)) {
                throw std::invalid_argument(
                    "TustinPrewarp requires finite prewarp_omega_rad_s > 0."
                );
            }
            const double half_angle = 0.5 * prewarp_omega_rad_s * Ts;
            if (half_angle >= 0.5 * kPi) {
                throw std::invalid_argument(
                    "Pre-warping frequency must be strictly below Nyquist frequency (pi / Ts)."
                );
            }
            const double t_tan = std::tan(half_angle);
            return detail::substitute_s_rational(
                tf,
                Polynomial({prewarp_omega_rad_s, -prewarp_omega_rad_s}),
                Polynomial({t_tan, t_tan}),
                Ts
            );
        }
    }

    throw std::invalid_argument("Unsupported DiscretizationMethod.");
}

// -----------------------------------------------------------------------------
// Discrete-Time Loop Frequency Margins (TemaTS2_5 Table 1)
// -----------------------------------------------------------------------------

/**
 * @brief Computes gain crossover, phase margin, phase crossover, and critical gain k_cr
 *        for a discrete open-loop L_d(z) = K(z) * G_zoh(z) evaluated on z = exp(j * omega * Ts)
 *        up to the Nyquist frequency omega_nyq = pi / Ts.
 */
[[nodiscard]] inline MarginResult analyze_discrete_margins(
    const DiscreteTF& open_loop_z,
    double omega_min = 1e-3,
    std::size_t grid_points = 3000
) {
    open_loop_z.validate();
    const double w_nyq = kPi / open_loop_z.Ts;
    const double w_max = 0.999 * w_nyq;
    const auto omegas = detail::build_frequency_grid(omega_min, w_max, grid_points, true);

    std::vector<double> mags(grid_points);
    std::vector<double> phases_rad(grid_points);

    // Estimate low-frequency phase sheet for discrete integrator(s) at z = 1
    double prev_phase = std::arg(open_loop_z.eval_freq(omegas[0]));
    // If |L_d(w_0)| is large and phase near -pi/2, ensure negative half-plane sheet
    if (prev_phase > 0.0) {
        prev_phase -= kTwoPi;
    }

    for (std::size_t i = 0; i < grid_points; ++i) {
        const std::complex<double> val = open_loop_z.eval_freq(omegas[i]);
        mags[i] = std::abs(val);
        const double raw = std::arg(val);
        if (i == 0) {
            phases_rad[i] = prev_phase;
        } else {
            const double delta = wrap_phase_rad(raw - prev_phase);
            prev_phase += delta;
            phases_rad[i] = prev_phase;
        }
    }

    MarginResult res;
    // Gain crossover: |L_d| crosses 1.0
    for (std::size_t i = 0; i + 1U < grid_points; ++i) {
        const double m0 = mags[i] - 1.0;
        const double m1 = mags[i + 1U] - 1.0;
        if ((m0 >= 0.0 && m1 <= 0.0) || (m0 <= 0.0 && m1 >= 0.0)) {
            double lo = omegas[i];
            double hi = omegas[i + 1U];
            double f_lo = m0;
            double ph_lo = phases_rad[i];
            for (int iter = 0; iter < 70; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const std::complex<double> vm = open_loop_z.eval_freq(mid);
                const double f_mid = std::abs(vm) - 1.0;
                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                    ph_lo = ph_lo + wrap_phase_rad(std::arg(vm) - ph_lo);
                } else {
                    hi = mid;
                }
            }
            const double w_gc = 0.5 * (lo + hi);
            const double raw_gc = std::arg(open_loop_z.eval_freq(w_gc));
            const double ph_gc = ph_lo + wrap_phase_rad(raw_gc - ph_lo);
            res.omega_gc_rad_s = w_gc;
            res.phase_margin_deg = 180.0 + rad_to_deg(ph_gc);
            break;
        }
    }

    // Phase crossover: phase crosses -pi
    bool found_pc = false;
    for (std::size_t i = 0; i + 1U < grid_points; ++i) {
        const double p0 = phases_rad[i] + kPi;
        const double p1 = phases_rad[i + 1U] + kPi;
        if ((p0 >= 0.0 && p1 <= 0.0) || (p0 <= 0.0 && p1 >= 0.0)) {
            double lo = omegas[i];
            double hi = omegas[i + 1U];
            double f_lo = p0;
            double ph_lo = phases_rad[i];
            for (int iter = 0; iter < 70; ++iter) {
                const double mid = 0.5 * (lo + hi);
                const double raw_mid = std::arg(open_loop_z.eval_freq(mid));
                const double ph_mid = ph_lo + wrap_phase_rad(raw_mid - ph_lo);
                const double f_mid = ph_mid + kPi;
                if (std::abs(f_mid) <= 1e-12 || (hi - lo) <= 1e-13 * std::max(1.0, mid)) {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if ((f_lo >= 0.0 && f_mid >= 0.0) || (f_lo <= 0.0 && f_mid <= 0.0)) {
                    lo = mid;
                    f_lo = f_mid;
                    ph_lo = ph_mid;
                } else {
                    hi = mid;
                }
            }
            const double w_pc = 0.5 * (lo + hi);
            const double mag_pc = std::abs(open_loop_z.eval_freq(w_pc));
            res.omega_pc_rad_s = w_pc;
            res.gain_margin_linear = 1.0 / mag_pc;
            res.gain_margin_db = mag_to_db(res.gain_margin_linear);
            res.critical_gain = res.gain_margin_linear;
            found_pc = true;
            break;
        }
    }

    if (!found_pc) {
        res.gain_margin_linear = std::numeric_limits<double>::infinity();
        res.gain_margin_db = std::numeric_limits<double>::infinity();
        res.critical_gain = std::numeric_limits<double>::infinity();
    }

    res.is_stable = (res.gain_margin_linear > 1.0) && (res.phase_margin_deg > 0.0);
    return res;
}

}  // namespace gnc
