#pragma once

/**
 * @file state_space.hpp
 * @brief Canonical state-space realizations (CCF/OCF), MIMO parallel interconnections,
 *        state-variable filter (SVF) factory, and second-order analytical metrics.
 *
 * Units: SI throughout (rad/s, s, Ohm, Farad, linear ratio, dB).
 */

#include "gnc/types.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Canonical State-Space Realizations (TemaTS1_2)
// -----------------------------------------------------------------------------

/**
 * @brief Converts a proper continuous-time SISO TransferFunction (with time_delay == 0)
 *        into Controllable Canonical Form (CCF / FCC).
 *
 * Supports biproper systems (D != 0), splitting H(s) = D + H_sp(s).
 * @throws std::invalid_argument if tf is improper or has non-zero time_delay.
 */
[[nodiscard]] inline StateSpace to_fcc(const TransferFunction& tf) {
    tf.validate();
    if (tf.time_delay > 0.0) {
        throw std::invalid_argument("to_fcc() does not support TransferFunction with time_delay > 0.");
    }
    if (!tf.is_proper()) {
        throw std::invalid_argument("to_fcc() requires a proper TransferFunction (deg(num) <= deg(den)).");
    }

    const std::size_t n = tf.order();
    const Polynomial den_monic = tf.den.monic();
    const double lead_den = tf.den.coeffs().front();

    // Scale numerator by 1 / lead_den and pad with leading zeros to length n + 1
    std::vector<double> b(n + 1, 0.0);
    const auto& num_c = tf.num.coeffs();
    const std::size_t num_offset = (n + 1) - num_c.size();
    for (std::size_t i = 0; i < num_c.size(); ++i) {
        b[num_offset + i] = num_c[i] / lead_den;
    }

    // b[0] corresponds to s^n; den_monic[0] = 1 corresponds to s^n
    const double d_val = b[0];
    Eigen::MatrixXd D(1, 1);
    D(0, 0) = d_val;

    if (n == 0) {
        return StateSpace(
            Eigen::MatrixXd::Zero(0, 0),
            Eigen::MatrixXd::Zero(0, 1),
            Eigen::MatrixXd::Zero(1, 0),
            D
        );
    }

    const Eigen::Index ni = static_cast<Eigen::Index>(n);
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(ni, ni);
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(ni, 1);
    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(1, ni);

    for (Eigen::Index i = 0; i < ni - 1; ++i) {
        A(i, i + 1) = 1.0;
    }

    const auto& a = den_monic.coeffs();
    // Polynomial coeffs are descending: a[0]*s^n + a[1]*s^(n-1) + ... + a[n]
    // State x_0 corresponds to s^0, x_{n-1} corresponds to s^(n-1)
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t desc_idx = n - k;  // coeff of s^k
        const double a_k = a[desc_idx];
        const double b_k = b[desc_idx];
        A(ni - 1, static_cast<Eigen::Index>(k)) = -a_k;
        C(0, static_cast<Eigen::Index>(k)) = b_k - d_val * a_k;
    }
    B(ni - 1, 0) = 1.0;

    return StateSpace(std::move(A), std::move(B), std::move(C), std::move(D));
}

/**
 * @brief Converts a proper continuous-time SISO TransferFunction (with time_delay == 0)
 *        into Observable Canonical Form (OCF / FCO), the dual of CCF.
 *
 * @throws std::invalid_argument if tf is improper or has non-zero time_delay.
 */
[[nodiscard]] inline StateSpace to_fco(const TransferFunction& tf) {
    const StateSpace fcc = to_fcc(tf);
    return StateSpace(
        fcc.A.transpose(),
        fcc.C.transpose(),
        fcc.B.transpose(),
        fcc.D
    );
}

// -----------------------------------------------------------------------------
// Parallel MIMO Interconnection (TemaTS1_6)
// -----------------------------------------------------------------------------

/**
 * @brief Constructs the augmented parallel interconnection of two compatible LTI systems.
 *
 * Given sys1 (p x m) and sys2 (p x m), forms the 3-port block parallel system with:
 *   Inputs:  [w1; u; w2]  (3*m inputs, where u1 = w1 + u and u2 = u + w2)
 *   Outputs: [z1; y; z2]  (3*p outputs, where z1 = y1, z2 = y2, y = y1 + y2)
 *
 * For SISO sys1 and sys2, this produces the exact 3x3 transfer matrix:
 *   H_ech(s) = [ G1(s),  G1(s),         0     ]
 *              [ G1(s),  G1(s) + G2(s), G2(s) ]
 *              [ 0,      G2(s),         G2(s) ]
 *
 * @throws std::invalid_argument if sys1 and sys2 have mismatched input or output dimensions.
 */
[[nodiscard]] inline StateSpace parallel_interconnect(const StateSpace& sys1, const StateSpace& sys2) {
    sys1.validate();
    sys2.validate();

    const Eigen::Index m = sys1.num_inputs();
    const Eigen::Index p = sys1.num_outputs();
    if (sys2.num_inputs() != m || sys2.num_outputs() != p) {
        throw std::invalid_argument(
            "parallel_interconnect() requires sys1 and sys2 to have matching input/output dimensions."
        );
    }

    const Eigen::Index n1 = sys1.num_states();
    const Eigen::Index n2 = sys2.num_states();
    const Eigen::Index n_tot = n1 + n2;

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n_tot, n_tot);
    if (n1 > 0) {
        A.topLeftCorner(n1, n1) = sys1.A;
    }
    if (n2 > 0) {
        A.bottomRightCorner(n2, n2) = sys2.A;
    }

    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(n_tot, 3 * m);
    if (n1 > 0) {
        B.block(0, 0, n1, m) = sys1.B;
        B.block(0, m, n1, m) = sys1.B;
    }
    if (n2 > 0) {
        B.block(n1, m, n2, m) = sys2.B;
        B.block(n1, 2 * m, n2, m) = sys2.B;
    }

    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(3 * p, n_tot);
    if (n1 > 0) {
        C.block(0, 0, p, n1) = sys1.C;
        C.block(p, 0, p, n1) = sys1.C;
    }
    if (n2 > 0) {
        C.block(p, n1, p, n2) = sys2.C;
        C.block(2 * p, n1, p, n2) = sys2.C;
    }

    Eigen::MatrixXd D = Eigen::MatrixXd::Zero(3 * p, 3 * m);
    D.block(0, 0, p, m) = sys1.D;
    D.block(0, m, p, m) = sys1.D;
    D.block(p, 0, p, m) = sys1.D;
    D.block(p, m, p, m) = sys1.D + sys2.D;
    D.block(p, 2 * m, p, m) = sys2.D;
    D.block(2 * p, m, p, m) = sys2.D;
    D.block(2 * p, 2 * m, p, m) = sys2.D;

    return StateSpace(std::move(A), std::move(B), std::move(C), std::move(D));
}

// -----------------------------------------------------------------------------
// State-Variable Filter (SVF) Factory (TemaTS1_6)
// -----------------------------------------------------------------------------

/**
 * @brief Bundle containing the four classic second-order State-Variable Filter outputs
 *        sharing common poles: s^2 + (omega_0 / Q)*s + omega_0^2, where omega_0 = 1 / (R * C).
 */
struct StateVariableFilter {
    double omega_0_rad_s{0.0};  ///< Natural corner frequency omega_0 = 1 / (R * C) [rad/s]
    double f_0_hz{0.0};         ///< Corner frequency f_0 = omega_0 / (2 * pi) [Hz]
    double quality_factor{1.0}; ///< Filter quality factor Q [-]
    TransferFunction lpf;       ///< Low-pass output:   omega_0^2 / D(s)
    TransferFunction bpf;       ///< Band-pass output:  (omega_0 / Q)*s / D(s)
    TransferFunction hpf;       ///< High-pass output:  s^2 / D(s)
    TransferFunction notch;     ///< Band-stop (notch): (s^2 + omega_0^2) / D(s)
    StateSpace simo_state_space;///< Combined 1-input, 4-output [LPF, BPF, HPF, Notch]^T model
};

/**
 * @brief Constructs a second-order State-Variable Filter (LPF, BPF, HPF, Notch) with common poles.
 *
 * At default Q = 1.0, |LPF(j*w0)| = |BPF(j*w0)| = |HPF(j*w0)| = 1 (0 dB), and Notch(j*w0) = 0.
 *
 * @param R Resistance [Ohm], must be > 0.
 * @param C Capacitance [F], must be > 0.
 * @param Q Quality factor [-], must be > 0 (defaults to 1.0).
 */
[[nodiscard]] inline StateVariableFilter make_state_variable_filter(double R, double C, double Q = 1.0) {
    if (R <= 0.0 || !std::isfinite(R)) {
        throw std::invalid_argument("SVF resistance R must be finite and > 0.");
    }
    if (C <= 0.0 || !std::isfinite(C)) {
        throw std::invalid_argument("SVF capacitance C must be finite and > 0.");
    }
    if (Q <= 0.0 || !std::isfinite(Q)) {
        throw std::invalid_argument("SVF quality factor Q must be finite and > 0.");
    }

    const double w0 = 1.0 / (R * C);
    const double w0_sq = w0 * w0;
    const double bw = w0 / Q;  // 2 * zeta * omega_0

    const Polynomial den({1.0, bw, w0_sq});
    const TransferFunction lpf(Polynomial({w0_sq}), den);
    const TransferFunction bpf(Polynomial({bw, 0.0}), den);
    const TransferFunction hpf(Polynomial({1.0, 0.0, 0.0}), den);
    const TransferFunction notch(Polynomial({1.0, 0.0, w0_sq}), den);

    // State vector x = [v_lpf, v_bpf / omega_0]^T in CCF-equivalent form:
    // x0_dot = x1
    // x1_dot = -w0^2 * x0 - (w0/Q) * x1 + u
    Eigen::MatrixXd A(2, 2);
    A << 0.0, 1.0,
         -w0_sq, -bw;

    Eigen::MatrixXd B(2, 1);
    B << 0.0, 1.0;

    // y = [LPF, BPF, HPF, Notch]^T
    // HPF = u - (w0/Q)*x1 - w0^2*x0
    // Notch = HPF + LPF = u - (w0/Q)*x1
    Eigen::MatrixXd C_mat(4, 2);
    C_mat << w0_sq, 0.0,
             0.0, bw,
             -w0_sq, -bw,
             0.0, -bw;

    Eigen::MatrixXd D_mat(4, 1);
    D_mat << 0.0, 0.0, 1.0, 1.0;

    return StateVariableFilter{
        .omega_0_rad_s = w0,
        .f_0_hz = w0 / kTwoPi,
        .quality_factor = Q,
        .lpf = lpf,
        .bpf = bpf,
        .hpf = hpf,
        .notch = notch,
        .simo_state_space = StateSpace(std::move(A), std::move(B), std::move(C_mat), std::move(D_mat))
    };
}

// -----------------------------------------------------------------------------
// Analytical Second-Order Step-Response Metrics (TemaTS1_5)
// -----------------------------------------------------------------------------

/**
 * @brief Analytical time-domain metrics for a canonical underdamped second-order system:
 *        H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2),  0 < zeta < 1.
 *
 * Explicitly disambiguates decay rate (sigma_att = zeta * wn) from overshoot ratio.
 */
struct SecondOrderMetrics {
    double wn_rad_s{0.0};             ///< Undamped natural frequency wn [rad/s]
    double zeta{0.0};                 ///< Damping ratio xi [-]
    double decay_rate{0.0};           ///< Exponential envelope decay rate xi * wn [1/s]
    double omega_osc_rad_s{0.0};      ///< Damped oscillation frequency wn * sqrt(1 - xi^2) [rad/s]
    double period_s{0.0};             ///< Damped oscillation period 2 * pi / omega_osc [s]
    double overshoot_ratio{0.0};      ///< Fractional overshoot exp(-pi * xi / sqrt(1 - xi^2)) [-]
    double overshoot_percent{0.0};    ///< Percentage overshoot 100 * overshoot_ratio [%]
    double peak_time_s{0.0};          ///< Time to first peak pi / omega_osc [s]
    double settling_time_2pct_s{0.0}; ///< 2% settling time estimate 4 / (xi * wn) [s]
};

/**
 * @brief Computes analytical step-response metrics for a second-order system.
 *
 * @param wn   Undamped natural frequency [rad/s], must be > 0.
 * @param zeta Damping ratio [-], must be in (0, 1) for underdamped metrics (or >= 0).
 * @throws std::invalid_argument if wn <= 0 or zeta < 0 or zeta >= 1 (overdamped/critically damped).
 */
[[nodiscard]] inline SecondOrderMetrics compute_second_order_metrics(double wn, double zeta) {
    if (wn <= 0.0 || !std::isfinite(wn)) {
        throw std::invalid_argument("Natural frequency wn must be finite and > 0.");
    }
    if (zeta < 0.0 || zeta >= 1.0 || !std::isfinite(zeta)) {
        throw std::invalid_argument(
            "Damping ratio zeta must be in [0, 1) for underdamped oscillatory metrics."
        );
    }

    const double decay = zeta * wn;
    const double damping_radical = std::sqrt(1.0 - zeta * zeta);
    const double omega_osc = wn * damping_radical;
    const double period = kTwoPi / omega_osc;
    const double overshoot = (zeta == 0.0)
        ? 1.0
        : std::exp((-kPi * zeta) / damping_radical);
    const double t_peak = kPi / omega_osc;
    const double t_settle = (decay > 0.0)
        ? (4.0 / decay)
        : std::numeric_limits<double>::infinity();

    return SecondOrderMetrics{
        .wn_rad_s = wn,
        .zeta = zeta,
        .decay_rate = decay,
        .omega_osc_rad_s = omega_osc,
        .period_s = period,
        .overshoot_ratio = overshoot,
        .overshoot_percent = 100.0 * overshoot,
        .peak_time_s = t_peak,
        .settling_time_2pct_s = t_settle
    };
}

}  // namespace gnc
