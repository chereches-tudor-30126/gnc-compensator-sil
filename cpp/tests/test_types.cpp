#include "gnc/types.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <stdexcept>

namespace {

TEST(TypesTest, UnitConversionsAndPhaseWrapping) {
    EXPECT_NEAR(gnc::deg_to_rad(180.0), gnc::kPi, 1e-12);
    EXPECT_NEAR(gnc::rad_to_deg(gnc::kPi / 2.0), 90.0, 1e-12);

    EXPECT_NEAR(gnc::mag_to_db(10.0), 20.0, 1e-12);
    EXPECT_NEAR(gnc::db_to_mag(-3.010299956639812), 0.7071067811865475, 1e-10);
    EXPECT_THROW(static_cast<void>(gnc::mag_to_db(-1.0)), std::invalid_argument);

    EXPECT_NEAR(gnc::wrap_phase_rad(3.0 * gnc::kPi), gnc::kPi, 1e-12);
    EXPECT_NEAR(gnc::wrap_phase_rad(-1.5 * gnc::kPi), 0.5 * gnc::kPi, 1e-12);
    EXPECT_NEAR(gnc::wrap_phase_deg(-270.0), 90.0, 1e-12);
    EXPECT_NEAR(gnc::wrap_phase_deg(540.0), 180.0, 1e-12);
}

TEST(TypesTest, PolynomialHornerEvaluationAndAlgebra) {
    // P(s) = 2s^2 + 3s + 4 (with leading zero stripped automatically)
    const gnc::Polynomial p({0.0, 2.0, 3.0, 4.0});
    EXPECT_EQ(p.degree(), 2U);
    EXPECT_DOUBLE_EQ(p.eval(2.0), 18.0);

    // P(j) = 2(-1) + 3j + 4 = 2 + 3j
    const std::complex<double> val = p.eval(std::complex<double>(0.0, 1.0));
    EXPECT_NEAR(val.real(), 2.0, 1e-12);
    EXPECT_NEAR(val.imag(), 3.0, 1e-12);

    const gnc::Polynomial q({1.0, -1.0});  // s - 1
    const gnc::Polynomial prod = p * q;    // 2s^3 + s^2 + s - 4
    EXPECT_EQ(prod.degree(), 3U);
    EXPECT_DOUBLE_EQ(prod.eval(1.0), 0.0);
    EXPECT_DOUBLE_EQ(prod.eval(2.0), 18.0);
}

TEST(TypesTest, ContinuousTransferFunctionWithDelay) {
    // H(s) = (2 / (s + 1)) * exp(-0.5 * s)
    const gnc::TransferFunction sys({2.0}, {1.0, 1.0}, 0.5);
    EXPECT_EQ(sys.order(), 1U);
    EXPECT_TRUE(sys.is_proper());
    EXPECT_TRUE(sys.is_strictly_proper());
    EXPECT_DOUBLE_EQ(sys.dc_gain(), 2.0);

    const double omega = 1.0;
    const std::complex<double> h_jw = sys.eval_freq(omega);
    // |H(j*1)| = 2 / sqrt(2) = sqrt(2)
    EXPECT_NEAR(std::abs(h_jw), std::sqrt(2.0), 1e-12);
    // angle(H(j*1)) = -pi/4 - 0.5 rad
    const double expected_phase = -gnc::kPi / 4.0 - 0.5;
    EXPECT_NEAR(std::arg(h_jw), expected_phase, 1e-12);

    EXPECT_THROW(
        gnc::TransferFunction({1.0}, {0.0}),
        std::invalid_argument
    );
    EXPECT_THROW(
        gnc::TransferFunction({1.0}, {1.0, 1.0}, -0.1),
        std::invalid_argument
    );
}

TEST(TypesTest, DiscreteTransferFunctionEvaluation) {
    // H(z) = (0.5 * z) / (z - 0.5), Ts = 0.1 s -> DC gain = 0.5 / 0.5 = 1.0
    const gnc::DiscreteTF kd({0.5, 0.0}, {1.0, -0.5}, 0.1);
    EXPECT_EQ(kd.order(), 1U);
    EXPECT_TRUE(kd.is_proper());
    EXPECT_NEAR(kd.dc_gain(), 1.0, 1e-12);

    // At Nyquist frequency omega = pi / Ts, z = -1 -> H(-1) = -0.5 / -1.5 = 1/3
    const std::complex<double> h_nyq = kd.eval_freq(gnc::kPi / 0.1);
    EXPECT_NEAR(h_nyq.real(), 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(h_nyq.imag(), 0.0, 1e-12);
}

TEST(TypesTest, StateSpaceDimensionValidationAndFreqEval) {
    // Integrator + lag: H(s) = 1 / (s + 2)
    Eigen::MatrixXd A(1, 1);
    Eigen::MatrixXd B(1, 1);
    Eigen::MatrixXd C(1, 1);
    Eigen::MatrixXd D(1, 1);
    A << -2.0;
    B << 1.0;
    C << 1.0;
    D << 0.0;

    const gnc::StateSpace ss(A, B, C, D);
    EXPECT_EQ(ss.num_states(), 1);
    EXPECT_EQ(ss.num_inputs(), 1);
    EXPECT_EQ(ss.num_outputs(), 1);
    EXPECT_TRUE(ss.is_siso());

    const std::complex<double> resp = ss.eval_siso_freq(2.0);
    // 1 / (2j + 2) = (2 - 2j) / 8 = 0.25 - 0.25j
    EXPECT_NEAR(resp.real(), 0.25, 1e-12);
    EXPECT_NEAR(resp.imag(), -0.25, 1e-12);

    Eigen::MatrixXd bad_B(2, 1);
    bad_B << 1.0, 0.0;
    EXPECT_THROW(gnc::StateSpace(A, bad_B, C, D), std::invalid_argument);
}

}  // namespace
