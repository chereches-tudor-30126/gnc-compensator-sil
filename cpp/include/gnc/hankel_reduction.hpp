#pragma once

/**
 * @file hankel_reduction.hpp
 * @brief Markov parameter extraction, Hankel recurrence extrapolation, and
 *        Ho-Kalman SVD minimal state-space realization.
 *
 * Implements:
 * - Impulse/Markov sequence computation: gamma_0 = D, gamma_k = C * A^(k-1) * B
 * - Hankel column-dependence solver for sequence extrapolation (tema_vlad)
 * - Ho-Kalman / Kung SVD minimal realization from block Hankel matrices H0, H1
 */

#include "gnc/types.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace gnc {

// -----------------------------------------------------------------------------
// Markov Parameters Computation
// -----------------------------------------------------------------------------

/**
 * @brief Computes the first `count` MIMO Markov parameters of a StateSpace model:
 *        gamma[0] = D, gamma[k] = C * A^(k-1) * B for k = 1 .. count - 1.
 *
 * @throws std::invalid_argument if count == 0 or sys is invalid.
 */
[[nodiscard]] inline std::vector<Eigen::MatrixXd> compute_markov_parameters(
    const StateSpace& sys,
    std::size_t count
) {
    sys.validate();
    if (count == 0) {
        throw std::invalid_argument("compute_markov_parameters() requires count >= 1.");
    }

    std::vector<Eigen::MatrixXd> gamma;
    gamma.reserve(count);
    gamma.push_back(sys.D);

    if (count == 1) {
        return gamma;
    }

    const Eigen::Index n = sys.num_states();
    if (n == 0) {
        for (std::size_t k = 1; k < count; ++k) {
            gamma.push_back(Eigen::MatrixXd::Zero(sys.num_outputs(), sys.num_inputs()));
        }
        return gamma;
    }

    Eigen::MatrixXd a_pow_b = sys.B;  // A^0 * B = B
    gamma.push_back(sys.C * a_pow_b); // gamma[1] = C * B
    for (std::size_t k = 2; k < count; ++k) {
        a_pow_b = sys.A * a_pow_b;
        gamma.push_back(sys.C * a_pow_b);
    }

    return gamma;
}

/**
 * @brief Convenience wrapper returning scalar Markov parameters for a SISO StateSpace system.
 * @throws std::logic_error if sys is not SISO.
 */
[[nodiscard]] inline std::vector<double> compute_siso_markov_parameters(
    const StateSpace& sys,
    std::size_t count
) {
    if (!sys.is_siso()) {
        throw std::logic_error("compute_siso_markov_parameters() requires a SISO StateSpace system.");
    }
    const auto mats = compute_markov_parameters(sys, count);
    std::vector<double> out;
    out.reserve(mats.size());
    for (const auto& m : mats) {
        out.push_back(m(0, 0));
    }
    return out;
}

// -----------------------------------------------------------------------------
// Hankel Linear Recurrence Extrapolation (tema_vlad)
// -----------------------------------------------------------------------------

/**
 * @brief Extrapolates scalar SISO Markov parameters using the linear recurrence
 *        determined by the Hankel matrix of a given McMillan degree `order`.
 *
 * Input `gamma_init` contains [gamma_0, gamma_1, ..., gamma_M] where M >= 2 * order.
 * gamma_0 = D is preserved untouched; gamma_1 .. gamma_{2*order} determine the
 * characteristic denominator coefficients [a_0, ..., a_{order-1}] via:
 *   H * [a_0, ..., a_{order-1}]^T = -[gamma_{order+1}, ..., gamma_{2*order}]^T
 * Then gamma_k = -sum_{i=0}^{order-1} a_i * gamma_{k - order + i} for k >= 2*order + 1.
 *
 * @throws std::invalid_argument if order == 0 or gamma_init has fewer than 2*order + 1 entries.
 * @throws std::runtime_error if the order x order Hankel matrix is singular.
 */
[[nodiscard]] inline std::vector<double> extrapolate_markov_recurrence(
    const std::vector<double>& gamma_init,
    std::size_t order,
    std::size_t total_count
) {
    if (order == 0) {
        throw std::invalid_argument("extrapolate_markov_recurrence() requires order >= 1.");
    }
    const std::size_t min_size = 2 * order + 1;
    if (gamma_init.size() < min_size) {
        throw std::invalid_argument(
            "gamma_init must contain at least 2*order + 1 elements (gamma_0 through gamma_{2*order})."
        );
    }

    const Eigen::Index n = static_cast<Eigen::Index>(order);
    Eigen::MatrixXd H(n, n);
    Eigen::VectorXd rhs(n);

    for (Eigen::Index row = 0; row < n; ++row) {
        for (Eigen::Index col = 0; col < n; ++col) {
            H(row, col) = gamma_init[static_cast<std::size_t>(1 + row + col)];
        }
        rhs(row) = -gamma_init[static_cast<std::size_t>(1 + row + n)];
    }

    const Eigen::FullPivLU<Eigen::MatrixXd> lu(H);
    if (!lu.isInvertible()) {
        throw std::runtime_error(
            "Hankel matrix is singular for the requested order; true minimal order may be smaller."
        );
    }
    const Eigen::VectorXd coeffs = lu.solve(rhs);

    std::vector<double> out = gamma_init;
    if (total_count <= out.size()) {
        out.resize(total_count);
        return out;
    }

    out.reserve(total_count);
    for (std::size_t k = out.size(); k < total_count; ++k) {
        double next_val = 0.0;
        for (std::size_t i = 0; i < order; ++i) {
            next_val -= coeffs(static_cast<Eigen::Index>(i)) * out[k - order + i];
        }
        out.push_back(next_val);
    }
    return out;
}

/**
 * @brief Auto-order overload: detects minimal order from the Hankel matrix singular values
 *        of gamma_init (requiring gamma_init.size() >= 3) and extrapolates to `total_count`.
 */
[[nodiscard]] inline std::vector<double> extrapolate_markov_recurrence_auto(
    const std::vector<double>& gamma_init,
    std::size_t total_count,
    double tol = 1e-10
) {
    if (gamma_init.size() < 3) {
        throw std::invalid_argument("Auto-order recurrence requires at least 3 Markov entries (gamma_0..gamma_2).");
    }

    // Build largest square Hankel matrix from gamma_1 .. gamma_M
    const std::size_t avail = gamma_init.size() - 1;  // excludes gamma_0
    const Eigen::Index dim = static_cast<Eigen::Index>((avail + 1) / 2);
    Eigen::MatrixXd H(dim, dim);
    for (Eigen::Index r = 0; r < dim; ++r) {
        for (Eigen::Index c = 0; c < dim; ++c) {
            const std::size_t idx = static_cast<std::size_t>(1 + r + c);
            H(r, c) = (idx < gamma_init.size()) ? gamma_init[idx] : 0.0;
        }
    }

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(H);
    const auto& svals = svd.singularValues();
    std::size_t detected_order = 0;
    for (Eigen::Index i = 0; i < svals.size(); ++i) {
        if (svals(i) > tol) {
            ++detected_order;
        }
    }

    if (detected_order == 0) {
        std::vector<double> out(total_count, 0.0);
        if (total_count > 0) {
            out[0] = gamma_init[0];
        }
        return out;
    }

    return extrapolate_markov_recurrence(gamma_init, detected_order, total_count);
}

// -----------------------------------------------------------------------------
// Ho-Kalman SVD Minimal Realization (temaTS1_2)
// -----------------------------------------------------------------------------

/**
 * @brief Result bundle returned by minimal_realization_svd().
 */
struct HankelRealizationResult {
    StateSpace minimal_system;           ///< Extracted minimal state-space realization (Am, Bm, Cm, Dm)
    std::size_t minimal_order{0};        ///< Detected McMillan degree n'
    Eigen::VectorXd singular_values;     ///< Hankel singular values of H0 in descending order
};

/**
 * @brief Computes a balanced minimal realization (Am, Bm, Cm, Dm) from MIMO Markov parameters
 *        using the Ho-Kalman / Kung SVD algorithm on block Hankel matrices H0 and H1.
 *
 * @param gamma Markov sequence [gamma_0, gamma_1, ..., gamma_K] where K >= 2.
 *              For an order-n system, K >= 2*n is recommended (ideally K >= 2*(n+1)).
 * @param tol   Singular-value truncation threshold (sigma_i > tol defines minimal order n').
 * @throws std::invalid_argument if gamma has < 3 entries, inconsistent matrix shapes, or tol <= 0.
 */
[[nodiscard]] inline HankelRealizationResult minimal_realization_svd(
    const std::vector<Eigen::MatrixXd>& gamma,
    double tol = 1e-9
) {
    if (gamma.size() < 3) {
        throw std::invalid_argument(
            "minimal_realization_svd() requires at least 3 Markov parameters [gamma_0, gamma_1, gamma_2]."
        );
    }
    if (tol <= 0.0 || !std::isfinite(tol)) {
        throw std::invalid_argument("Singular value tolerance tol must be finite and > 0.");
    }

    const Eigen::Index p = gamma[0].rows();
    const Eigen::Index m = gamma[0].cols();
    if (p <= 0 || m <= 0) {
        throw std::invalid_argument("Markov parameter matrices must have positive dimensions.");
    }
    for (const auto& gk : gamma) {
        if (gk.rows() != p || gk.cols() != m) {
            throw std::invalid_argument("All Markov parameter matrices must share dimensions (p x m).");
        }
    }

    // H1 uses gamma_{i + j + 2} up to i = L-1, j = L-1 -> max index = 2*L
    const std::size_t max_k = gamma.size() - 1;
    const Eigen::Index L = static_cast<Eigen::Index>(max_k / 2);

    Eigen::MatrixXd H0(L * p, L * m);
    Eigen::MatrixXd H1(L * p, L * m);

    for (Eigen::Index i = 0; i < L; ++i) {
        for (Eigen::Index j = 0; j < L; ++j) {
            const std::size_t idx0 = static_cast<std::size_t>(i + j + 1);
            const std::size_t idx1 = static_cast<std::size_t>(i + j + 2);
            H0.block(i * p, j * m, p, m) = gamma[idx0];
            H1.block(i * p, j * m, p, m) = gamma[idx1];
        }
    }

    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(H0, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const Eigen::VectorXd& svals = svd.singularValues();

    Eigen::Index n_min = 0;
    for (Eigen::Index i = 0; i < svals.size(); ++i) {
        if (svals(i) > tol) {
            ++n_min;
        }
    }

    const Eigen::MatrixXd& Dm = gamma[0];
    if (n_min == 0) {
        return HankelRealizationResult{
            .minimal_system = StateSpace(
                Eigen::MatrixXd::Zero(0, 0),
                Eigen::MatrixXd::Zero(0, m),
                Eigen::MatrixXd::Zero(p, 0),
                Dm
            ),
            .minimal_order = 0,
            .singular_values = svals
        };
    }

    const Eigen::MatrixXd U1 = svd.matrixU().leftCols(n_min);
    const Eigen::MatrixXd V1 = svd.matrixV().leftCols(n_min);

    Eigen::VectorXd sqrt_s(n_min);
    Eigen::VectorXd inv_sqrt_s(n_min);
    for (Eigen::Index i = 0; i < n_min; ++i) {
        const double sv = svals(i);
        const double root = std::sqrt(sv);
        sqrt_s(i) = root;
        inv_sqrt_s(i) = 1.0 / root;
    }

    const Eigen::MatrixXd Sigma_sqrt = sqrt_s.asDiagonal();
    const Eigen::MatrixXd Sigma_inv_sqrt = inv_sqrt_s.asDiagonal();

    const Eigen::MatrixXd O = U1 * Sigma_sqrt;            // (L*p) x n_min
    const Eigen::MatrixXd C_ctrl = Sigma_sqrt * V1.transpose(); // n_min x (L*m)

    const Eigen::MatrixXd Cm = O.topRows(p);
    const Eigen::MatrixXd Bm = C_ctrl.leftCols(m);
    const Eigen::MatrixXd Am = Sigma_inv_sqrt * U1.transpose() * H1 * V1 * Sigma_inv_sqrt;

    return HankelRealizationResult{
        .minimal_system = StateSpace(Am, Bm, Cm, Dm),
        .minimal_order = static_cast<std::size_t>(n_min),
        .singular_values = svals
    };
}

/**
 * @brief Convenience overload accepting scalar SISO Markov parameters [gamma_0, gamma_1, ...].
 */
[[nodiscard]] inline HankelRealizationResult minimal_realization_svd(
    const std::vector<double>& gamma_siso,
    double tol = 1e-9
) {
    std::vector<Eigen::MatrixXd> mats;
    mats.reserve(gamma_siso.size());
    for (const double g : gamma_siso) {
        Eigen::MatrixXd mat(1, 1);
        mat(0, 0) = g;
        mats.push_back(std::move(mat));
    }
    return minimal_realization_svd(mats, tol);
}

/**
 * @brief Convenience function performing end-to-end Ho-Kalman minimal realization on a StateSpace model.
 */
[[nodiscard]] inline HankelRealizationResult minimal_realization(
    const StateSpace& sys,
    double tol = 1e-9
) {
    sys.validate();
    const std::size_t n = static_cast<std::size_t>(std::max<Eigen::Index>(sys.num_states(), 1));
    const std::size_t num_markov = 2 * (n + 1) + 1;
    const auto gamma = compute_markov_parameters(sys, num_markov);
    return minimal_realization_svd(gamma, tol);
}

}  // namespace gnc
