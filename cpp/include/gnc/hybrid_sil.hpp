#pragma once

/**
 * @file hybrid_sil.hpp
 * @brief Multi-rate Hybrid Software-in-the-Loop (SIL) simulator:
 *        - Continuous plant dynamics integrated via 4th-order Runge-Kutta (RK4) at fine step dt
 *        - Discrete controller K(z) implemented in Direct Form II Transposed, sampled at T_e
 *        - Exact Zero-Order Hold (ZOH) actuation between controller updates
 *        - Step-response metrics, time-domain critical gain sweep, and CSV export
 *
 * Designed for zero heap allocations inside the simulation time-step loop.
 * Units: SI throughout (s, rad/s, deg, linear ratio).
 */

#include "gnc/lead_lag_tuner.hpp"
#include "gnc/state_space.hpp"
#include "gnc/types.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// State-Space Series & Unity Negative Feedback Interconnections
// -----------------------------------------------------------------------------

/**
 * @brief Connects two compatible StateSpace systems in series: u -> sys1 -> sys2 -> y.
 * @throws std::invalid_argument if sys2.num_inputs() != sys1.num_outputs().
 */
[[nodiscard]] inline StateSpace series_interconnect(const StateSpace& sys1, const StateSpace& sys2) {
    sys1.validate();
    sys2.validate();
    if (sys2.num_inputs() != sys1.num_outputs()) {
        throw std::invalid_argument(
            "series_interconnect() requires sys2 inputs to match sys1 outputs."
        );
    }

    const Eigen::Index n1 = sys1.num_states();
    const Eigen::Index n2 = sys2.num_states();
    const Eigen::Index n = n1 + n2;
    const Eigen::Index m = sys1.num_inputs();
    const Eigen::Index p = sys2.num_outputs();

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    if (n1 > 0) {
        A.topLeftCorner(n1, n1) = sys1.A;
    }
    if (n2 > 0) {
        A.bottomRightCorner(n2, n2) = sys2.A;
        if (n1 > 0) {
            A.bottomLeftCorner(n2, n1) = sys2.B * sys1.C;
        }
    }

    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(n, m);
    if (n1 > 0) {
        B.topRows(n1) = sys1.B;
    }
    if (n2 > 0) {
        B.bottomRows(n2) = sys2.B * sys1.D;
    }

    Eigen::MatrixXd C = Eigen::MatrixXd::Zero(p, n);
    if (n1 > 0) {
        C.leftCols(n1) = sys2.D * sys1.C;
    }
    if (n2 > 0) {
        C.rightCols(n2) = sys2.C;
    }

    const Eigen::MatrixXd D = sys2.D * sys1.D;
    return StateSpace(std::move(A), std::move(B), std::move(C), D);
}

/**
 * @brief Forms the closed-loop StateSpace under unity negative feedback: u = r - y.
 * @throws std::invalid_argument if open_loop is not square or (I + D) is singular.
 */
[[nodiscard]] inline StateSpace close_unity_feedback(const StateSpace& open_loop) {
    open_loop.validate();
    if (open_loop.num_inputs() != open_loop.num_outputs()) {
        throw std::invalid_argument("close_unity_feedback() requires square MIMO/SISO open_loop.");
    }

    const Eigen::Index m = open_loop.num_inputs();
    const Eigen::Index n = open_loop.num_states();
    const Eigen::MatrixXd I_m = Eigen::MatrixXd::Identity(m, m);
    const Eigen::FullPivLU<Eigen::MatrixXd> lu(I_m + open_loop.D);
    if (!lu.isInvertible()) {
        throw std::invalid_argument("Algebraic loop in close_unity_feedback(): (I + D) is singular.");
    }

    const Eigen::MatrixXd S = lu.inverse();
    const Eigen::MatrixXd A_cl = open_loop.A - open_loop.B * S * open_loop.C;
    const Eigen::MatrixXd B_cl = open_loop.B * S;
    const Eigen::MatrixXd C_cl = S * open_loop.C;
    const Eigen::MatrixXd D_cl = S * open_loop.D;
    (void)n;
    return StateSpace(A_cl, B_cl, C_cl, D_cl);
}

// -----------------------------------------------------------------------------
// Direct Form II Transposed Discrete Controller K(z)
// -----------------------------------------------------------------------------

/**
 * @brief SISO discrete-time IIR filter / controller in Direct Form II Transposed.
 *        Preallocates internal state storage so step() performs zero heap allocations.
 */
class DirectFormIIController {
public:
    explicit DirectFormIIController(const DiscreteTF& tf) : ts_(tf.Ts) {
        tf.validate();
        if (!tf.is_proper()) {
            throw std::invalid_argument("DirectFormIIController requires a proper DiscreteTF.");
        }

        const std::size_t n = tf.order();
        const double lead_den = tf.den.coeffs().front();
        const auto& num_c = tf.num.coeffs();
        const auto& den_c = tf.den.coeffs();

        b_.assign(n + 1U, 0.0);
        a_.assign(n + 1U, 0.0);

        const std::size_t num_offset = (n + 1U) - num_c.size();
        for (std::size_t i = 0; i < num_c.size(); ++i) {
            b_[num_offset + i] = num_c[i] / lead_den;
        }
        for (std::size_t i = 0; i <= n; ++i) {
            a_[i] = den_c[i] / lead_den;
        }
        w_.assign(n, 0.0);
    }

    void reset() noexcept {
        std::fill(w_.begin(), w_.end(), 0.0);
    }

    /**
     * @brief Advances the discrete controller by one sample Ts (zero allocations).
     */
    [[nodiscard]] double step(double input) noexcept {
        const std::size_t n = w_.size();
        if (n == 0U) {
            return b_[0] * input;
        }

        const double y = b_[0] * input + w_[0];
        for (std::size_t i = 0; i + 1U < n; ++i) {
            w_[i] = b_[i + 1U] * input - a_[i + 1U] * y + w_[i + 1U];
        }
        w_[n - 1U] = b_[n] * input - a_[n] * y;
        return y;
    }

    [[nodiscard]] double sampling_period() const noexcept { return ts_; }

private:
    double ts_{0.1};
    std::vector<double> b_;
    std::vector<double> a_;
    std::vector<double> w_;
};

// -----------------------------------------------------------------------------
// Hybrid Multi-Rate SIL Simulation (RK4 Plant + ZOH Discrete Controller)
// -----------------------------------------------------------------------------

struct SilTrace {
    std::vector<double> time_s;
    std::vector<double> reference;
    std::vector<double> output;
    std::vector<double> control;
};

struct StepMetrics {
    double rise_time_10_90_s{0.0};    ///< 10% -> 90% rise time [s]
    double peak_time_s{0.0};           ///< Time to maximum output [s]
    double peak_value{0.0};            ///< Maximum output y_max [-]
    double overshoot_percent{0.0};     ///< Percentage overshoot relative to target [-]
    double settling_time_2pct_s{0.0};  ///< Last time |y - r_final| > 0.02 * |r_final| [s]
    double steady_state_error{0.0};    ///< |r_final - y_final| [-]
    double max_control_effort{0.0};    ///< max(|u(t)|) [-]
};

namespace detail {

/**
 * @brief Advances SISO state-space x_dot = A*x + B*u by one RK4 step of size dt
 *        holding scalar input u constant across [t, t + dt], using preallocated scratch vectors.
 */
inline void rk4_step_siso(
    const StateSpace& sys,
    double u,
    double dt,
    Eigen::VectorXd& x,
    Eigen::VectorXd& k1,
    Eigen::VectorXd& k2,
    Eigen::VectorXd& k3,
    Eigen::VectorXd& k4,
    Eigen::VectorXd& x_tmp
) {
    const Eigen::VectorXd& b = sys.B.col(0);
    const double half_dt = 0.5 * dt;

    k1.noalias() = sys.A * x + b * u;
    x_tmp.noalias() = x + half_dt * k1;

    k2.noalias() = sys.A * x_tmp + b * u;
    x_tmp.noalias() = x + half_dt * k2;

    k3.noalias() = sys.A * x_tmp + b * u;
    x_tmp.noalias() = x + dt * k3;

    k4.noalias() = sys.A * x_tmp + b * u;

    x.noalias() += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

[[nodiscard]] inline std::size_t validate_multirate_grid(
    double dt,
    double Te,
    double duration_s
) {
    if (dt <= 0.0 || !std::isfinite(dt) || Te <= 0.0 || !std::isfinite(Te) ||
        duration_s <= 0.0 || !std::isfinite(duration_s)) {
        throw std::invalid_argument("Simulation dt, Te, and duration_s must be finite and > 0.");
    }
    const double ratio = Te / dt;
    const std::size_t substeps = static_cast<std::size_t>(std::llround(ratio));
    if (substeps == 0U || std::abs(ratio - static_cast<double>(substeps)) > 1e-6) {
        throw std::invalid_argument("Sampling period Te must be an integer multiple of integration step dt.");
    }
    return substeps;
}

}  // namespace detail

/**
 * @brief Simulates the continuous-time closed-loop reference K(s) * G(s) via RK4 at step dt.
 */
[[nodiscard]] inline SilTrace simulate_continuous_step(
    const StateSpace& plant_ss,
    const StateSpace& controller_ss,
    double duration_s,
    double dt = 0.001,
    double step_amplitude = 1.0,
    double loop_gain = 1.0
) {
    if (!plant_ss.is_siso() || !controller_ss.is_siso()) {
        throw std::invalid_argument("simulate_continuous_step() requires SISO plant and controller.");
    }
    if (dt <= 0.0 || duration_s <= 0.0 || !std::isfinite(dt) || !std::isfinite(duration_s)) {
        throw std::invalid_argument("dt and duration_s must be finite and > 0.");
    }

    StateSpace scaled_ctrl = controller_ss;
    scaled_ctrl.C *= loop_gain;
    scaled_ctrl.D *= loop_gain;

    const StateSpace open_loop = series_interconnect(scaled_ctrl, plant_ss);
    const StateSpace closed_loop = close_unity_feedback(open_loop);

    const std::size_t num_steps = static_cast<std::size_t>(std::llround(duration_s / dt));
    const Eigen::Index n = closed_loop.num_states();

    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd k1(n), k2(n), k3(n), k4(n), x_tmp(n);

    SilTrace trace;
    trace.time_s.resize(num_steps + 1U);
    trace.reference.assign(num_steps + 1U, step_amplitude);
    trace.output.resize(num_steps + 1U);
    trace.control.resize(num_steps + 1U);

    for (std::size_t step_idx = 0; step_idx <= num_steps; ++step_idx) {
        const double t = static_cast<double>(step_idx) * dt;
        const double y = (n > 0 ? (closed_loop.C * x)(0, 0) : 0.0)
                       + closed_loop.D(0, 0) * step_amplitude;
        trace.time_s[step_idx] = t;
        trace.output[step_idx] = y;
        trace.control[step_idx] = step_amplitude - y;  // closed-loop error proxy

        if (step_idx < num_steps && n > 0) {
            detail::rk4_step_siso(closed_loop, step_amplitude, dt, x, k1, k2, k3, k4, x_tmp);
        }
    }
    return trace;
}

/**
 * @brief Simulates the hybrid multi-rate closed loop A/D -> K(z) -> ZOH -> G(s).
 *
 * Continuous plant G(s) is integrated with RK4 at step `dt`, while the discrete
 * controller K(z) executes every N = Te / dt steps and holds u_k via ZOH.
 */
[[nodiscard]] inline SilTrace simulate_hybrid_sil_step(
    const StateSpace& plant_ss,
    const DiscreteTF& controller_z,
    double duration_s,
    double dt = 0.001,
    double step_amplitude = 1.0,
    double loop_gain = 1.0
) {
    if (!plant_ss.is_siso()) {
        throw std::invalid_argument("simulate_hybrid_sil_step() requires a SISO plant.");
    }
    plant_ss.validate();
    controller_z.validate();

    const std::size_t substeps = detail::validate_multirate_grid(dt, controller_z.Ts, duration_s);
    const std::size_t num_steps = static_cast<std::size_t>(std::llround(duration_s / dt));

    const DiscreteTF scaled_ctrl(controller_z.num * loop_gain, controller_z.den, controller_z.Ts);
    DirectFormIIController ctrl(scaled_ctrl);

    const Eigen::Index n = plant_ss.num_states();
    Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd k1(n), k2(n), k3(n), k4(n), x_tmp(n);

    SilTrace trace;
    trace.time_s.resize(num_steps + 1U);
    trace.reference.assign(num_steps + 1U, step_amplitude);
    trace.output.resize(num_steps + 1U);
    trace.control.resize(num_steps + 1U);

    const double d_plant = plant_ss.D(0, 0);
    if (std::abs(d_plant) > kDefaultTolerance) {
        throw std::invalid_argument(
            "simulate_hybrid_sil_step() requires strictly proper plant (D == 0) to avoid algebraic loop."
        );
    }

    double u_hold = 0.0;
    for (std::size_t step_idx = 0; step_idx <= num_steps; ++step_idx) {
        const double t = static_cast<double>(step_idx) * dt;
        const double y = (n > 0) ? (plant_ss.C * x)(0, 0) : 0.0;

        if ((step_idx % substeps) == 0U) {
            const double err = step_amplitude - y;
            u_hold = ctrl.step(err);
        }

        trace.time_s[step_idx] = t;
        trace.output[step_idx] = y;
        trace.control[step_idx] = u_hold;

        if (step_idx < num_steps && n > 0) {
            detail::rk4_step_siso(plant_ss, u_hold, dt, x, k1, k2, k3, k4, x_tmp);
        }
    }

    return trace;
}

// -----------------------------------------------------------------------------
// Time-Domain Step Metrics, ZOH Phase Loss & Critical Gain Sweep
// -----------------------------------------------------------------------------

/**
 * @brief Extracts step-response performance metrics from a simulation trace.
 */
[[nodiscard]] inline StepMetrics compute_step_metrics(const SilTrace& trace) {
    if (trace.time_s.size() < 2U || trace.output.size() != trace.time_s.size()) {
        throw std::invalid_argument("compute_step_metrics() requires a valid non-empty SilTrace.");
    }

    const double target = trace.reference.back();
    const double final_y = trace.output.back();
    const double ss_err = std::abs(target - final_y);

    double y_max = -std::numeric_limits<double>::infinity();
    double t_peak = 0.0;
    double max_u = 0.0;

    for (std::size_t i = 0; i < trace.output.size(); ++i) {
        if (trace.output[i] > y_max) {
            y_max = trace.output[i];
            t_peak = trace.time_s[i];
        }
        max_u = std::max(max_u, std::abs(trace.control[i]));
    }

    const double overshoot_pct = (std::abs(target) > kMinMagnitude && y_max > target)
        ? 100.0 * (y_max - target) / std::abs(target)
        : 0.0;

    // 10% -> 90% rise time
    double t_10 = 0.0;
    double t_90 = 0.0;
    bool hit_10 = false;
    bool hit_90 = false;
    for (std::size_t i = 0; i < trace.output.size(); ++i) {
        if (!hit_10 && trace.output[i] >= 0.1 * target) {
            t_10 = trace.time_s[i];
            hit_10 = true;
        }
        if (!hit_90 && trace.output[i] >= 0.9 * target) {
            t_90 = trace.time_s[i];
            hit_90 = true;
            break;
        }
    }
    const double rise_time = (hit_10 && hit_90) ? (t_90 - t_10) : 0.0;

    // 2% settling time relative to target
    const double band = 0.02 * std::abs(target);
    double t_settle = trace.time_s.back();
    bool always_inside = true;
    for (std::size_t i = trace.output.size(); i-- > 0;) {
        if (std::abs(trace.output[i] - target) > band) {
            const std::size_t next_idx = std::min(i + 1U, trace.time_s.size() - 1U);
            t_settle = trace.time_s[next_idx];
            always_inside = false;
            break;
        }
    }
    if (always_inside) {
        t_settle = 0.0;
    }

    return StepMetrics{
        .rise_time_10_90_s = rise_time,
        .peak_time_s = t_peak,
        .peak_value = y_max,
        .overshoot_percent = overshoot_pct,
        .settling_time_2pct_s = t_settle,
        .steady_state_error = ss_err,
        .max_control_effort = max_u
    };
}

/**
 * @brief Computes the phase lag introduced by ZOH discretization of a plant at frequency omega:
 *        phase_loss_deg = angle(G(j*omega)) - angle(G_zoh(e^{j*omega*Ts})) > 0.
 */
[[nodiscard]] inline double compute_zoh_phase_loss_deg(
    const TransferFunction& plant,
    double Ts,
    double omega_rad_s
) {
    const DiscreteTF g_zoh = c2d(plant, Ts, DiscretizationMethod::ZOH);
    const std::complex<double> g_cont = plant.eval_freq(omega_rad_s);
    const std::complex<double> g_disc = g_zoh.eval_freq(omega_rad_s);
    const double diff_rad = wrap_phase_rad(std::arg(g_cont) - std::arg(g_disc));
    return rad_to_deg(diff_rad);
}

/**
 * @brief Finds the time-domain critical proportional loop gain k_cr via bisection on
 *        oscillation envelope growth in the hybrid SIL simulator.
 */
[[nodiscard]] inline double sweep_critical_gain_time_domain(
    const StateSpace& plant_ss,
    const DiscreteTF& controller_z,
    double k_min = 0.5,
    double k_max = 10.0,
    double duration_s = 30.0,
    double dt = 0.001,
    double tolerance = 1e-3
) {
    if (k_min <= 0.0 || k_max <= k_min) {
        throw std::invalid_argument("sweep_critical_gain_time_domain() requires 0 < k_min < k_max.");
    }

    auto is_stable_run = [&](double k_gain) -> bool {
        const SilTrace tr = simulate_hybrid_sil_step(plant_ss, controller_z, duration_s, dt, 1.0, k_gain);
        const std::size_t n = tr.output.size();
        const std::size_t mid = n / 2U;
        const std::size_t quarter = n / 4U;

        double amp_early = 0.0;
        double amp_late = 0.0;
        for (std::size_t i = quarter; i < mid; ++i) {
            amp_early = std::max(amp_early, std::abs(tr.output[i] - 1.0));
        }
        for (std::size_t i = mid; i < n; ++i) {
            const double dev = std::abs(tr.output[i] - 1.0);
            if (!std::isfinite(dev) || dev > 1e3) {
                return false;
            }
            amp_late = std::max(amp_late, dev);
        }
        return amp_late < amp_early * 0.98;
    };

    double lo = k_min;
    double hi = k_max;
    while ((hi - lo) > tolerance) {
        const double mid = 0.5 * (lo + hi);
        if (is_stable_run(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// -----------------------------------------------------------------------------
// Structured CSV Export
// -----------------------------------------------------------------------------

struct SilComparisonDataset {
    std::vector<double> time_s;
    std::vector<double> reference;
    std::vector<double> y_cont;
    std::vector<double> y_zoh;
    std::vector<double> y_foh;
    std::vector<double> y_ef;
    std::vector<double> y_eb;
    std::vector<double> y_tustin;
    std::vector<double> y_tustin_w1;
    std::vector<double> y_tustin_w10;
    std::vector<double> y_tustin_w20;
};

/**
 * @brief Writes the multi-method SIL step comparison dataset to CSV with header:
 *        t,r,y_cont,y_zoh,y_foh,y_ef,y_eb,y_tustin,y_tustin_w1,y_tustin_w10,y_tustin_w20
 */
inline void export_sil_csv(
    const std::string& filepath,
    const SilComparisonDataset& data,
    std::size_t stride = 1U
) {
    const std::size_t n = data.time_s.size();
    if (n == 0U || data.reference.size() != n || data.y_cont.size() != n ||
        data.y_zoh.size() != n || data.y_foh.size() != n || data.y_ef.size() != n ||
        data.y_eb.size() != n || data.y_tustin.size() != n || data.y_tustin_w1.size() != n ||
        data.y_tustin_w10.size() != n || data.y_tustin_w20.size() != n) {
        throw std::invalid_argument("export_sil_csv() requires non-empty vectors of identical length.");
    }
    if (stride == 0U) {
        throw std::invalid_argument("export_sil_csv() requires stride >= 1.");
    }

    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open CSV output file: " + filepath);
    }

    ofs << "t,r,y_cont,y_zoh,y_foh,y_ef,y_eb,y_tustin,y_tustin_w1,y_tustin_w10,y_tustin_w20\n";
    ofs << std::setprecision(10);
    for (std::size_t i = 0; i < n; i += stride) {
        ofs << data.time_s[i] << ','
            << data.reference[i] << ','
            << data.y_cont[i] << ','
            << data.y_zoh[i] << ','
            << data.y_foh[i] << ','
            << data.y_ef[i] << ','
            << data.y_eb[i] << ','
            << data.y_tustin[i] << ','
            << data.y_tustin_w1[i] << ','
            << data.y_tustin_w10[i] << ','
            << data.y_tustin_w20[i] << '\n';
    }
}

}  // namespace gnc
