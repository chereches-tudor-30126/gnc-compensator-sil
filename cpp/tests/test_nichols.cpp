#include "gnc/nichols.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>

namespace {

TEST(NicholsTest, ConstantMContourMappingSatisfiesClosedLoopMagnitude) {
    // Every point on the M = +3 dB contour must satisfy |L / (1 + L)|_dB == 3.0 dB
    const double target_m_db = 3.0;
    const auto contour = gnc::nichols_m_contour(target_m_db, 180);
    ASSERT_EQ(contour.size(), 180U);

    for (const auto& pt : contour) {
        const double mag_L = gnc::db_to_mag(pt.mag_db);
        const double ph_rad = gnc::deg_to_rad(pt.phase_deg);
        const std::complex<double> L = std::polar(mag_L, ph_rad);
        const std::complex<double> T = L / (std::complex<double>(1.0, 0.0) + L);
        EXPECT_NEAR(gnc::mag_to_db(std::abs(T)), target_m_db, 1e-9);
    }
}

TEST(NicholsTest, CaseI_DetectsCriticalPointSingularity) {
    // TemaTS2_3 Case I (stability boundary): L(s) = 6 / (s*(s+1)*(s+2))
    // At omega = sqrt(2), L(j*sqrt(2)) = -1 + 0j -> (-180 deg, 0 dB) => M_r -> infinity
    const gnc::TransferFunction open_loop({6.0}, {1.0, 3.0, 2.0, 0.0});
    const auto res = gnc::analyze_nichols(open_loop, 0.05, 50.0, 2000);

    EXPECT_TRUE(res.passes_through_critical_point);
    EXPECT_TRUE(std::isinf(res.resonant_peak_mr_db));
    EXPECT_TRUE(std::isinf(res.resonant_peak_mr_linear));
    EXPECT_NEAR(res.resonant_freq_omega_r, std::sqrt(2.0), 1e-2);
}

TEST(NicholsTest, CaseII_ExtractsResonantPeak194dB) {
    // TemaTS2_3 Case II: L(s) = 20 / (s*(s+4)) -> wn = sqrt(20), zeta = 1/sqrt(5)
    // Exact M_r = 1 / (2*zeta*sqrt(1-zeta^2)) = 1.25 = 1.9382 dB (~1.94 dB)
    const gnc::TransferFunction open_loop({20.0}, {1.0, 4.0, 0.0});
    const auto res = gnc::analyze_nichols(open_loop, 0.01, 100.0, 1500);

    EXPECT_FALSE(res.passes_through_critical_point);
    EXPECT_NEAR(res.resonant_peak_mr_db, 1.94, 1e-2);
    EXPECT_NEAR(res.resonant_peak_mr_linear, 1.25, 1e-4);
    EXPECT_NEAR(res.dc_closed_loop_db, 0.0, 1e-12);

    // Exact resonant frequency omega_r = wn * sqrt(1 - 2*zeta^2) = sqrt(20 * 0.6) = sqrt(12)
    EXPECT_NEAR(res.resonant_freq_omega_r, std::sqrt(12.0), 1e-3);

    // Closed-form check: |T(j*w_BW)|_dB == -3.0 dB
    const std::complex<double> L_bw = open_loop.eval_freq(res.bandwidth_omega_bw);
    const std::complex<double> T_bw = L_bw / (std::complex<double>(1.0, 0.0) + L_bw);
    EXPECT_NEAR(gnc::mag_to_db(std::abs(T_bw)), -3.0, 1e-9);
    EXPECT_NEAR(res.bandwidth_omega_bw, 5.9400, 1e-3);
}

TEST(NicholsTest, CaseIII_ExtractsBandwidthRelativeToDcGain) {
    // 1) Integrator loop L(s) = 14.84 / (s*(s+4)) yielding w_BW = 4.81 rad/s (tol 1e-2)
    const gnc::TransferFunction loop_bw({14.84}, {1.0, 4.0, 0.0});
    const auto res_bw = gnc::analyze_nichols(loop_bw, 0.01, 100.0, 1500);
    EXPECT_NEAR(res_bw.bandwidth_omega_bw, 4.81, 1e-2);

    // 2) Type-0 plant where M(0)_dB != 0 dB: L(s) = 4 / (s + 1)
    // Closed-loop T(s) = 4 / (s + 5): DC gain = 0.8 (-1.9382 dB), cutoff at |T(jw)|_dB = M(0)_dB - 3.0 dB
    const gnc::TransferFunction type0_loop({4.0}, {1.0, 1.0});
    const auto res_type0 = gnc::analyze_nichols(type0_loop, 0.01, 100.0, 1500);
    EXPECT_NEAR(res_type0.dc_closed_loop_db, gnc::mag_to_db(0.8), 1e-9);
    const double expected_w_bw = 5.0 * std::sqrt(std::pow(10.0, 3.0 / 10.0) - 1.0);
    EXPECT_NEAR(res_type0.bandwidth_omega_bw, expected_w_bw, 1e-6);
}

}  // namespace
