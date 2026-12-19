#include "gnc/hankel_reduction.hpp"
#include "gnc/state_space.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

namespace {

TEST(HankelTest, ExtrapolateMarkovRecurrenceTemaVlad) {
    // tema_vlad: H(s) = (s + 2) / (s^2 + 5s + 4) = (2/3)/(s+4) + (1/3)/(s+1)
    // gamma_0 = 0, gamma_1 = 1, gamma_2 = -3, gamma_3 = 11, gamma_4 = -43
    const std::vector<double> gamma_init = {0.0, 1.0, -3.0, 11.0, -43.0};
    const std::vector<double> gamma_ext = gnc::extrapolate_markov_recurrence(gamma_init, 2, 11);

    ASSERT_EQ(gamma_ext.size(), 11U);
    EXPECT_NEAR(gamma_ext[0], 0.0, 1e-9);
    EXPECT_NEAR(gamma_ext[1], 1.0, 1e-9);
    EXPECT_NEAR(gamma_ext[2], -3.0, 1e-9);
    EXPECT_NEAR(gamma_ext[3], 11.0, 1e-9);
    EXPECT_NEAR(gamma_ext[4], -43.0, 1e-9);
    EXPECT_NEAR(gamma_ext[5], 171.0, 1e-9);
    EXPECT_NEAR(gamma_ext[6], -683.0, 1e-9);
    EXPECT_NEAR(gamma_ext[7], 2731.0, 1e-9);
    EXPECT_NEAR(gamma_ext[8], -10923.0, 1e-9);
    EXPECT_NEAR(gamma_ext[9], 43691.0, 1e-9);
    EXPECT_NEAR(gamma_ext[10], -174763.0, 1e-9);

    // Also verify auto-order detection when gamma_0..gamma_5 are given
    const std::vector<double> gamma_six = {0.0, 1.0, -3.0, 11.0, -43.0, 171.0};
    const std::vector<double> gamma_auto = gnc::extrapolate_markov_recurrence_auto(gamma_six, 11, 1e-9);
    ASSERT_EQ(gamma_auto.size(), 11U);
    EXPECT_NEAR(gamma_auto[6], -683.0, 1e-9);
    EXPECT_NEAR(gamma_auto[10], -174763.0, 1e-9);
}

TEST(HankelTest, HoKalmanReducesRcCircuitOrder3ToOrder2) {
    // temaTS1_2: Non-minimal RC circuit with cancelled mode at s = -1 / tau
    // H(s) = ((tau^2*s^2 + 1)*(tau*s + 1)) / ((tau^2*s^2 + 2*tau*s + 1)*(tau*s + 1))
    // Minimal form: H_m(s) = (tau^2*s^2 + 1) / (tau^2*s^2 + 2*tau*s + 1)
    const double tau = 0.5;
    const gnc::Polynomial p_cancel({tau, 1.0});
    const gnc::Polynomial num_m({tau * tau, 0.0, 1.0});
    const gnc::Polynomial den_m({tau * tau, 2.0 * tau, 1.0});

    const gnc::TransferFunction h_minimal(num_m, den_m);
    const gnc::TransferFunction h_nonminimal(num_m * p_cancel, den_m * p_cancel);

    const gnc::StateSpace sys_order3 = gnc::to_fcc(h_nonminimal);
    EXPECT_EQ(sys_order3.num_states(), 3);

    const auto result = gnc::minimal_realization(sys_order3, 1e-9);
    EXPECT_EQ(result.minimal_order, 2U);
    EXPECT_EQ(result.minimal_system.num_states(), 2);
    EXPECT_NEAR(result.minimal_system.D(0, 0), 1.0, 1e-12);
    ASSERT_GE(result.singular_values.size(), 3);
    EXPECT_GT(result.singular_values(0), 1e-3);
    EXPECT_GT(result.singular_values(1), 1e-3);
    EXPECT_LT(result.singular_values(2), 1e-10);

    // Verify H_m(j*omega) === H(j*omega) across frequencies
    const std::vector<double> omegas = {0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0};
    for (const double w : omegas) {
        const std::complex<double> h_ss_min = result.minimal_system.eval_siso_freq(w);
        const std::complex<double> h_tf_min = h_minimal.eval_freq(w);
        const std::complex<double> h_tf_orig = h_nonminimal.eval_freq(w);
        EXPECT_NEAR(std::abs(h_ss_min - h_tf_min), 0.0, 1e-10);
        EXPECT_NEAR(std::abs(h_ss_min - h_tf_orig), 0.0, 1e-10);
    }
}

TEST(HankelTest, HoKalmanReducesRedundantMimoParallelSystem) {
    // Construct a redundant 4-state, 2x2 MIMO system with 2 unobservable/uncontrollable modes
    // and verify Ho-Kalman recovers a minimal order-2 realization preserving G(j*w).
    const gnc::TransferFunction g_shared({1.0, 2.0}, {1.0, 3.0, 2.0});  // (s+2)/((s+1)(s+2)) = 1/(s+1)!
    const gnc::StateSpace ss_nonmin = gnc::to_fcc(g_shared);           // order 2, minimal order 1

    // Coupled 2-input, 2-output system sharing identical dynamics -> minimal order 1
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2, 2);
    A = ss_nonmin.A;
    Eigen::MatrixXd B(2, 2);
    B.col(0) = ss_nonmin.B.col(0);
    B.col(1) = 2.0 * ss_nonmin.B.col(0);
    Eigen::MatrixXd C(2, 2);
    C.row(0) = ss_nonmin.C.row(0);
    C.row(1) = -0.5 * ss_nonmin.C.row(0);
    Eigen::MatrixXd D(2, 2);
    D << 0.0, 0.0, 0.0, 0.0;

    const gnc::StateSpace mimo_nonmin(A, B, C, D);
    const auto res = gnc::minimal_realization(mimo_nonmin, 1e-9);

    EXPECT_EQ(res.minimal_order, 1U);
    EXPECT_EQ(res.minimal_system.num_inputs(), 2);
    EXPECT_EQ(res.minimal_system.num_outputs(), 2);

    const std::vector<double> omegas = {0.1, 1.0, 5.0, 25.0};
    for (const double w : omegas) {
        const std::complex<double> s(0.0, w);
        const Eigen::MatrixXcd err = res.minimal_system.eval_s(s) - mimo_nonmin.eval_s(s);
        EXPECT_LT(err.cwiseAbs().maxCoeff(), 1e-10);
    }
}

}  // namespace
