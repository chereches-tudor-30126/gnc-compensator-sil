#pragma once

/**
 * @file types.hpp
 * @brief Core mathematical types, constants, and LTI system representations for GNC analysis.
 *
 * All physical quantities follow SI units unless explicitly stated otherwise:
 * - Angular frequency: rad/s
 * - Time & sampling period: s
 * - Phase angle: rad (internal) or deg (reporting helpers)
 * - Magnitude: linear ratio or dB (20 * log10(|G|))
 */

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Mathematical Constants
// -----------------------------------------------------------------------------

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kTwoPi = 2.0 * std::numbers::pi;
inline constexpr double kDegToRad = kPi / 180.0;
inline constexpr double kRadToDeg = 180.0 / kPi;
inline constexpr double kDefaultTolerance = 1e-12;
inline constexpr double kMinMagnitude = 1e-15;

// -----------------------------------------------------------------------------
// Unit Conversion & Angle Wrapping Helpers
// -----------------------------------------------------------------------------

/**
 * @brief Converts an angle from degrees to radians.
 */
[[nodiscard]] constexpr double deg_to_rad(double deg) noexcept {
    return deg * kDegToRad;
}

/**
 * @brief Converts an angle from radians to degrees.
 */
[[nodiscard]] constexpr double rad_to_deg(double rad) noexcept {
    return rad * kRadToDeg;
}

/**
 * @brief Converts a linear magnitude |G| to decibels: 20 * log10(|G|).
 * @throws std::invalid_argument if magnitude is negative.
 */
[[nodiscard]] inline double mag_to_db(double magnitude) {
    if (magnitude < 0.0) {
        throw std::invalid_argument("Magnitude cannot be negative when converting to dB.");
    }
    const double clamped = std::max(magnitude, kMinMagnitude);
    return 20.0 * std::log10(clamped);
}

/**
 * @brief Converts decibels to linear magnitude: 10^(db / 20).
 */
[[nodiscard]] inline double db_to_mag(double db) noexcept {
    return std::pow(10.0, db / 20.0);
}

/**
 * @brief Wraps an angle in radians into (-pi, pi].
 */
[[nodiscard]] inline double wrap_phase_rad(double angle_rad) noexcept {
    double wrapped = std::fmod(angle_rad + kPi, kTwoPi);
    if (wrapped < 0.0) {
        wrapped += kTwoPi;
    }
    wrapped -= kPi;
    if (wrapped <= -kPi) {
        wrapped += kTwoPi;
    }
    return wrapped;
}

/**
 * @brief Wraps an angle in degrees into (-180, 180].
 */
[[nodiscard]] inline double wrap_phase_deg(double angle_deg) noexcept {
    double wrapped = std::fmod(angle_deg + 180.0, 360.0);
    if (wrapped < 0.0) {
        wrapped += 360.0;
    }
    wrapped -= 180.0;
    if (wrapped <= -180.0) {
        wrapped += 360.0;
    }
    return wrapped;
}

// -----------------------------------------------------------------------------
// Polynomial (Descending Powers of s or z)
// -----------------------------------------------------------------------------

/**
 * @brief Univariate real polynomial stored in descending powers:
 *        P(x) = c[0]*x^n + c[1]*x^(n-1) + ... + c[n].
 */
class Polynomial {
public:
    Polynomial() : coeffs_{0.0} {}

    explicit Polynomial(std::vector<double> coeffs) : coeffs_(std::move(coeffs)) {
        normalize();
    }

    Polynomial(std::initializer_list<double> coeffs) : coeffs_(coeffs) {
        normalize();
    }

    /**
     * @brief Returns polynomial coefficients in descending powers.
     */
    [[nodiscard]] const std::vector<double>& coeffs() const noexcept {
        return coeffs_;
    }

    /**
     * @brief Returns the polynomial degree (0 for constant or zero polynomial).
     */
    [[nodiscard]] std::size_t degree() const noexcept {
        return coeffs_.empty() ? 0 : coeffs_.size() - 1;
    }

    /**
     * @brief Checks whether the polynomial is identically zero within tolerance.
     */
    [[nodiscard]] bool is_zero(double tol = kDefaultTolerance) const noexcept {
        return coeffs_.size() == 1 && std::abs(coeffs_[0]) <= tol;
    }

    /**
     * @brief Evaluates P(x) for real x using Horner's method (no heap allocations).
     */
    [[nodiscard]] double eval(double x) const noexcept {
        double acc = 0.0;
        for (const double c : coeffs_) {
            acc = acc * x + c;
        }
        return acc;
    }

    /**
     * @brief Evaluates P(z) for complex z using Horner's method (no heap allocations).
     */
    [[nodiscard]] std::complex<double> eval(std::complex<double> z) const noexcept {
        std::complex<double> acc(0.0, 0.0);
        for (const double c : coeffs_) {
            acc = acc * z + c;
        }
        return acc;
    }

    /**
     * @brief Returns a monic copy of the polynomial (leading coefficient = 1).
     * @throws std::runtime_error if the polynomial is identically zero.
     */
    [[nodiscard]] Polynomial monic() const {
        if (is_zero()) {
            throw std::runtime_error("Cannot normalize zero polynomial to monic form.");
        }
        const double lead = coeffs_.front();
        std::vector<double> scaled(coeffs_.size());
        for (std::size_t i = 0; i < coeffs_.size(); ++i) {
            scaled[i] = coeffs_[i] / lead;
        }
        return Polynomial(std::move(scaled));
    }

    [[nodiscard]] Polynomial operator+(const Polynomial& rhs) const {
        const std::size_t max_len = std::max(coeffs_.size(), rhs.coeffs_.size());
        std::vector<double> out(max_len, 0.0);
        const std::size_t offset_a = max_len - coeffs_.size();
        const std::size_t offset_b = max_len - rhs.coeffs_.size();
        for (std::size_t i = 0; i < coeffs_.size(); ++i) {
            out[offset_a + i] += coeffs_[i];
        }
        for (std::size_t i = 0; i < rhs.coeffs_.size(); ++i) {
            out[offset_b + i] += rhs.coeffs_[i];
        }
        return Polynomial(std::move(out));
    }

    [[nodiscard]] Polynomial operator-(const Polynomial& rhs) const {
        const std::size_t max_len = std::max(coeffs_.size(), rhs.coeffs_.size());
        std::vector<double> out(max_len, 0.0);
        const std::size_t offset_a = max_len - coeffs_.size();
        const std::size_t offset_b = max_len - rhs.coeffs_.size();
        for (std::size_t i = 0; i < coeffs_.size(); ++i) {
            out[offset_a + i] += coeffs_[i];
        }
        for (std::size_t i = 0; i < rhs.coeffs_.size(); ++i) {
            out[offset_b + i] -= rhs.coeffs_[i];
        }
        return Polynomial(std::move(out));
    }

    [[nodiscard]] Polynomial operator*(const Polynomial& rhs) const {
        std::vector<double> out(coeffs_.size() + rhs.coeffs_.size() - 1, 0.0);
        for (std::size_t i = 0; i < coeffs_.size(); ++i) {
            for (std::size_t j = 0; j < rhs.coeffs_.size(); ++j) {
                out[i + j] += coeffs_[i] * rhs.coeffs_[j];
            }
        }
        return Polynomial(std::move(out));
    }

    [[nodiscard]] Polynomial operator*(double scalar) const {
        std::vector<double> out(coeffs_.size());
        for (std::size_t i = 0; i < coeffs_.size(); ++i) {
            out[i] = coeffs_[i] * scalar;
        }
        return Polynomial(std::move(out));
    }

private:
    std::vector<double> coeffs_;

    void normalize() {
        if (coeffs_.empty()) {
            coeffs_.push_back(0.0);
            return;
        }
        std::size_t first_nonzero = 0;
        while (first_nonzero + 1 < coeffs_.size() &&
               std::abs(coeffs_[first_nonzero]) <= kDefaultTolerance) {
            ++first_nonzero;
        }
        if (first_nonzero > 0) {
            coeffs_.erase(coeffs_.begin(),
                          coeffs_.begin() + static_cast<std::ptrdiff_t>(first_nonzero));
        }
    }
};

// -----------------------------------------------------------------------------
// Continuous-Time SISO Transfer Function with Exact Input/Output Time Delay
// -----------------------------------------------------------------------------

/**
 * @brief Continuous-time SISO transfer function:
 *        H(s) = (num(s) / den(s)) * exp(-s * time_delay)
 */
struct TransferFunction {
    Polynomial num;
    Polynomial den;
    double time_delay{0.0};  ///< Transport delay tau_m [s], must be >= 0.

    TransferFunction() : num{0.0}, den{1.0}, time_delay(0.0) {}

    TransferFunction(Polynomial numerator, Polynomial denominator, double delay_s = 0.0)
        : num(std::move(numerator)), den(std::move(denominator)), time_delay(delay_s) {
        validate();
    }

    /**
     * @brief Validates non-zero denominator and non-negative time delay.
     */
    void validate() const {
        if (den.is_zero()) {
            throw std::invalid_argument("TransferFunction denominator polynomial cannot be zero.");
        }
        if (time_delay < 0.0 || !std::isfinite(time_delay)) {
            throw std::invalid_argument("TransferFunction time_delay must be finite and >= 0.");
        }
    }

    [[nodiscard]] std::size_t order() const noexcept {
        return den.degree();
    }

    [[nodiscard]] bool is_proper() const noexcept {
        return num.degree() <= den.degree();
    }

    [[nodiscard]] bool is_strictly_proper() const noexcept {
        return num.degree() < den.degree();
    }

    /**
     * @brief Evaluates H(s) at an arbitrary complex Laplace variable s.
     */
    [[nodiscard]] std::complex<double> eval_s(std::complex<double> s) const {
        const std::complex<double> d = den.eval(s);
        if (std::abs(d) <= kMinMagnitude) {
            throw std::runtime_error("TransferFunction evaluated at a pole (denominator near zero).");
        }
        const std::complex<double> rational = num.eval(s) / d;
        if (time_delay == 0.0) {
            return rational;
        }
        return rational * std::exp(-s * time_delay);
    }

    /**
     * @brief Evaluates frequency response H(j*omega) = (N(j*omega)/D(j*omega)) * exp(-j*omega*tau_m).
     * @param omega Angular frequency [rad/s].
     */
    [[nodiscard]] std::complex<double> eval_freq(double omega) const {
        return eval_s(std::complex<double>(0.0, omega));
    }

    /**
     * @brief Evaluates DC gain H(0).
     */
    [[nodiscard]] double dc_gain() const {
        const double d0 = den.eval(0.0);
        if (std::abs(d0) <= kMinMagnitude) {
            throw std::runtime_error("TransferFunction has a pole at s = 0; DC gain is undefined.");
        }
        return num.eval(0.0) / d0;
    }

    /**
     * @brief Series interconnection H_series(s) = H1(s) * H2(s).
     */
    [[nodiscard]] TransferFunction operator*(const TransferFunction& rhs) const {
        return TransferFunction(num * rhs.num, den * rhs.den, time_delay + rhs.time_delay);
    }
};

// -----------------------------------------------------------------------------
// Discrete-Time SISO Transfer Function
// -----------------------------------------------------------------------------

/**
 * @brief Discrete-time SISO transfer function in descending powers of z:
 *        H(z) = num(z) / den(z), sampled at period Ts [s].
 */
struct DiscreteTF {
    Polynomial num;
    Polynomial den;
    double Ts{0.1};  ///< Sampling period [s], must be > 0.

    DiscreteTF() : num{0.0}, den{1.0}, Ts(0.1) {}

    DiscreteTF(Polynomial numerator, Polynomial denominator, double sampling_period_s)
        : num(std::move(numerator)), den(std::move(denominator)), Ts(sampling_period_s) {
        validate();
    }

    void validate() const {
        if (den.is_zero()) {
            throw std::invalid_argument("DiscreteTF denominator polynomial cannot be zero.");
        }
        if (Ts <= 0.0 || !std::isfinite(Ts)) {
            throw std::invalid_argument("DiscreteTF sampling period Ts must be finite and > 0.");
        }
    }

    [[nodiscard]] std::size_t order() const noexcept {
        return den.degree();
    }

    [[nodiscard]] bool is_proper() const noexcept {
        return num.degree() <= den.degree();
    }

    /**
     * @brief Evaluates H(z) at a complex z value.
     */
    [[nodiscard]] std::complex<double> eval_z(std::complex<double> z) const {
        const std::complex<double> d = den.eval(z);
        if (std::abs(d) <= kMinMagnitude) {
            throw std::runtime_error("DiscreteTF evaluated at a pole (denominator near zero).");
        }
        return num.eval(z) / d;
    }

    /**
     * @brief Evaluates discrete frequency response H(e^{j*omega*Ts}) on the unit circle.
     * @param omega Angular frequency [rad/s].
     */
    [[nodiscard]] std::complex<double> eval_freq(double omega) const {
        const std::complex<double> z = std::exp(std::complex<double>(0.0, omega * Ts));
        return eval_z(z);
    }

    /**
     * @brief Evaluates discrete DC gain H(1).
     */
    [[nodiscard]] double dc_gain() const {
        const double d1 = den.eval(1.0);
        if (std::abs(d1) <= kMinMagnitude) {
            throw std::runtime_error("DiscreteTF has a pole at z = 1; DC gain is undefined.");
        }
        return num.eval(1.0) / d1;
    }

    /**
     * @brief Series interconnection H_series(z) = H1(z) * H2(z) (requires matching Ts).
     */
    [[nodiscard]] DiscreteTF operator*(const DiscreteTF& rhs) const {
        if (std::abs(Ts - rhs.Ts) > kDefaultTolerance) {
            throw std::invalid_argument("Cannot multiply DiscreteTFs with different sampling periods Ts.");
        }
        return DiscreteTF(num * rhs.num, den * rhs.den, Ts);
    }
};

// -----------------------------------------------------------------------------
// State-Space Representation (Continuous or Discrete MIMO)
// -----------------------------------------------------------------------------

/**
 * @brief Linear Time-Invariant State-Space model:
 *        x_dot = A x + B u   (continuous)  or  x[k+1] = A x[k] + B u[k] (discrete)
 *        y     = C x + D u
 */
struct StateSpace {
    Eigen::MatrixXd A;
    Eigen::MatrixXd B;
    Eigen::MatrixXd C;
    Eigen::MatrixXd D;

    StateSpace() = default;

    StateSpace(Eigen::MatrixXd a, Eigen::MatrixXd b, Eigen::MatrixXd c, Eigen::MatrixXd d)
        : A(std::move(a)), B(std::move(b)), C(std::move(c)), D(std::move(d)) {
        validate();
    }

    /**
     * @brief Validates dimensional consistency across A (nxn), B (nxm), C (pxn), D (pxm).
     */
    void validate() const {
        if (A.rows() != A.cols()) {
            throw std::invalid_argument("StateSpace matrix A must be square.");
        }
        const Eigen::Index n = A.rows();
        const Eigen::Index m = B.cols();
        const Eigen::Index p = C.rows();

        if (B.rows() != n) {
            throw std::invalid_argument("StateSpace matrix B row count must match A.");
        }
        if (C.cols() != n) {
            throw std::invalid_argument("StateSpace matrix C column count must match A.");
        }
        if (D.rows() != p || D.cols() != m) {
            throw std::invalid_argument("StateSpace matrix D dimensions must match (rows(C) x cols(B)).");
        }
    }

    [[nodiscard]] Eigen::Index num_states() const noexcept { return A.rows(); }
    [[nodiscard]] Eigen::Index num_inputs() const noexcept { return B.cols(); }
    [[nodiscard]] Eigen::Index num_outputs() const noexcept { return C.rows(); }
    [[nodiscard]] bool is_siso() const noexcept { return num_inputs() == 1 && num_outputs() == 1; }

    /**
     * @brief Evaluates the transfer matrix G(s) = C * (s*I - A)^(-1) * B + D.
     */
    [[nodiscard]] Eigen::MatrixXcd eval_s(std::complex<double> s) const {
        validate();
        const Eigen::Index n = num_states();
        if (n == 0) {
            return D.cast<std::complex<double>>();
        }
        const Eigen::MatrixXcd sI_minus_A =
            s * Eigen::MatrixXcd::Identity(n, n) - A.cast<std::complex<double>>();
        const Eigen::MatrixXcd X = sI_minus_A.fullPivLu().solve(B.cast<std::complex<double>>());
        return C.cast<std::complex<double>>() * X + D.cast<std::complex<double>>();
    }

    /**
     * @brief Evaluates SISO frequency response G(j*omega) = C * (j*omega*I - A)^(-1) * B + D.
     * @throws std::logic_error if the system is not SISO.
     */
    [[nodiscard]] std::complex<double> eval_siso_freq(double omega) const {
        if (!is_siso()) {
            throw std::logic_error("eval_siso_freq() requires a SISO StateSpace system.");
        }
        return eval_s(std::complex<double>(0.0, omega))(0, 0);
    }
};

// -----------------------------------------------------------------------------
// Frequency-Domain & Stability Margin Result Types
// -----------------------------------------------------------------------------

/**
 * @brief Single evaluated point along a frequency response curve.
 */
struct FrequencyPoint {
    double omega_rad_s{0.0};                  ///< Angular frequency [rad/s]
    std::complex<double> response{0.0, 0.0};  ///< Complex response H(j*omega)
    double magnitude_db{0.0};                 ///< 20 * log10(|H(j*omega)|) [dB]
    double phase_deg{0.0};                    ///< Phase angle [deg]
};

/**
 * @brief Classical and delay-aware closed-loop stability margin summary.
 */
struct MarginResult {
    double gain_margin_linear{0.0};   ///< Gain margin (linear) = 1 / |L(j*omega_pc)|
    double gain_margin_db{0.0};       ///< Gain margin [dB]
    double phase_margin_deg{0.0};     ///< Phase margin [deg] = 180 + angle(L(j*omega_gc))
    double omega_gc_rad_s{0.0};       ///< Gain crossover frequency (|L| = 1) [rad/s]
    double omega_pc_rad_s{0.0};       ///< Phase crossover frequency (angle = -180 deg) [rad/s]
    double critical_gain{0.0};        ///< Critical proportional gain k_cr
    double critical_delay_s{0.0};     ///< Critical transport delay tau_m* [s]
    bool is_stable{false};            ///< True when margins indicate closed-loop stability
};

}  // namespace gnc
