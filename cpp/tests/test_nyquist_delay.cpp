#include "gnc/nyquist_delay.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

namespace {

TEST(NyquistDelayTest, ExactDelayCriticalGainAndDelayTemaTS1_10) {
    // TemaTS1_10: G(s) = 2 / (s^2 + s + 1)
    const gnc::Polynomial num({2.0});
    const gnc::Polynomial den({1.0, 1.0, 1.0});

    // Case 1: tau_m = 1.0 s -> omega_cr = 1.208 rad/s, k_cr = 0.646
    const gnc::TransferFunction g_delay1(num, den, 1.0);
    const gnc::MarginResult margins = gnc::analyze_margins_with_delay(g_delay1, 1.0);

    EXPECT_NEAR(margins.omega_pc_rad_s, 1.208, 1e-3);
    EXPECT_NEAR(margins.critical_gain, 0.646, 1e-3);
    EXPECT_FALSE(margins.is_stable);  // k = 1 > k_cr = 0.646

    // Case 2: k = 1.0 -> critical delay tau_m* = 0.567 s
    const gnc::TransferFunction g_nodelay(num, den, 0.0);
    const double tau_star = gnc::find_critical_delay(g_nodelay, 1.0);
    EXPECT_NEAR(tau_star, 0.567, 1e-3);

    // Below tau_m* (e.g., tau_m = 0.4 s), k = 1 must be stable
    const gnc::TransferFunction g_stable(num, den, 0.4);
    const gnc::MarginResult stable_margins = gnc::analyze_margins_with_delay(g_stable, 1.0);
    EXPECT_TRUE(stable_margins.is_stable);
    EXPECT_GT(stable_margins.gain_margin_linear, 1.0);
    EXPECT_GT(stable_margins.phase_margin_deg, 0.0);
}

TEST(NyquistDelayTest, PadeApproximationFailsAtLargeDelayAndHighFreq) {
    // Demonstrate phase saturation failure of Pade(1) and Pade(2) at tau_m = 2.5 s
    const double tau_m = 2.5;
    const gnc::TransferFunction plant({2.0}, {1.0, 1.0, 1.0}, 0.0);
    const gnc::TransferFunction exact_delayed({2.0}, {1.0, 1.0, 1.0}, tau_m);
    const gnc::TransferFunction pade1 = plant * gnc::pade_approx(tau_m, 1);
    const gnc::TransferFunction pade2 = plant * gnc::pade_approx(tau_m, 2);

    // At low frequency (omega = 0.1 rad/s), Pade approximates exact delay well
    const auto pts_exact_low = gnc::sample_nyquist(exact_delayed, 0.01, 0.1, 20);
    const auto pts_pade2_low = gnc::sample_nyquist(pade2, 0.01, 0.1, 20);
    EXPECT_NEAR(pts_exact_low.back().phase_deg, pts_pade2_low.back().phase_deg, 0.5);

    // At higher frequency (omega = 4.0 rad/s), exact delay accumulates -w*tau_m = -573 deg,
    // while rational Pade(1) and Pade(2) saturate and diverge severely in phase
    const auto pts_exact = gnc::sample_nyquist(exact_delayed, 0.01, 4.0, 400);
    const auto pts_pade1 = gnc::sample_nyquist(pade1, 0.01, 4.0, 400);
    const auto pts_pade2 = gnc::sample_nyquist(pade2, 0.01, 4.0, 400);

    const double phase_err_p1 = std::abs(pts_exact.back().phase_deg - pts_pade1.back().phase_deg);
    const double phase_err_p2 = std::abs(pts_exact.back().phase_deg - pts_pade2.back().phase_deg);
    EXPECT_GT(phase_err_p1, 300.0);
    EXPECT_GT(phase_err_p2, 150.0);

    // Pade(1) gives noticeably wrong critical gain at tau_m = 2.5 s
    const auto pc_exact = gnc::find_phase_crossover(exact_delayed);
    const auto pc_pade1 = gnc::find_phase_crossover(pade1);
    ASSERT_TRUE(pc_exact.has_value());
    ASSERT_TRUE(pc_pade1.has_value());
    EXPECT_GT(std::abs(pc_exact->omega_rad_s - pc_pade1->omega_rad_s), 0.05);
}

TEST(NyquistDelayTest, ConstantMNCirclesAndIntersectionsTemaTS1_11) {
    // Open-loop system L(s) = 5 / (s*(s+2))
    const gnc::TransferFunction open_loop({5.0}, {1.0, 2.0, 0.0});

    // Verify M-circle geometry formulas
    const auto m_circle = gnc::compute_m_circle(1.25);
    EXPECT_FALSE(m_circle.is_line);
    EXPECT_NEAR(m_circle.center_x, -2.7777777777777777, 1e-12);
    EXPECT_NEAR(m_circle.radius, 2.2222222222222223, 1e-12);
    EXPECT_TRUE(gnc::compute_m_circle(1.0).is_line);

    // Verify N-circle geometry formulas
    const auto n_circle = gnc::compute_n_circle(1.0);
    EXPECT_FALSE(n_circle.is_line);
    EXPECT_NEAR(n_circle.center_x, -0.5, 1e-12);
    EXPECT_NEAR(n_circle.center_y, 0.5, 1e-12);
    EXPECT_NEAR(n_circle.radius, std::sqrt(2.0) / 2.0, 1e-12);

    // M = 1.0 intersections (M = 0 dB line X = -0.5)
    const auto m_hits = gnc::find_m_circle_intersections(open_loop, 1.0, 0.05, 50.0);
    ASSERT_FALSE(m_hits.empty());
    for (const auto& pt : m_hits) {
        EXPECT_NEAR(std::abs(pt.response), 1.0, 1e-10);
        EXPECT_NEAR(pt.magnitude_db, 0.0, 1e-9);
    }

    // N = -1.0 intersections (closed-loop phase = -45 deg or 135 deg)
    const auto n_hits = gnc::find_n_circle_intersections(open_loop, -1.0, 0.05, 50.0);
    ASSERT_FALSE(n_hits.empty());
    for (const auto& pt : n_hits) {
        EXPECT_NEAR(pt.response.imag() / pt.response.real(), -1.0, 1e-10);
    }
}

TEST(NyquistDelayTest, CubicSplineThomasAlgorithmAccuracy) {
    // 1. Exact reproduction of cubic polynomial f(x) = x^3 - 2x + 1?
    // Natural spline has f''(x0) = f''(xn) = 0; test on exact linear/sinusoidal + Bode reconstruction.
    std::vector<double> x = {0.0, 1.0, 2.0, 3.0, 4.0};
    std::vector<double> y(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        y[i] = 2.5 * x[i] - 1.0;  // linear -> natural spline must be exact
    }
    const gnc::CubicSpline linear_spline(x, y);
    EXPECT_NEAR(linear_spline.eval(1.37), 2.5 * 1.37 - 1.0, 1e-12);
    EXPECT_NEAR(linear_spline.eval(3.82), 2.5 * 3.82 - 1.0, 1e-12);

    // 2. Closed-loop frequency response reconstruction from sampled log-omega points
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 0.0});
    const std::size_t n_samples = 80;
    std::vector<double> log_w(n_samples);
    std::vector<double> mag_db(n_samples);
    for (std::size_t i = 0; i < n_samples; ++i) {
        const double lw = -1.0 + 2.5 * static_cast<double>(i) / static_cast<double>(n_samples - 1U);
        log_w[i] = lw;
        const double w = std::pow(10.0, lw);
        const std::complex<double> L = plant.eval_freq(w);
        const std::complex<double> T = L / (std::complex<double>(1.0, 0.0) + L);
        mag_db[i] = gnc::mag_to_db(std::abs(T));
    }

    const gnc::CubicSpline mag_spline(log_w, mag_db);
    // Exact interpolation at knots
    for (std::size_t i = 0; i < n_samples; i += 10) {
        EXPECT_NEAR(mag_spline.eval(log_w[i]), mag_db[i], 1e-12);
    }
    // Query mid-interval frequencies and compare against exact |T(j*w)|_dB
    for (const double w_test : {0.35, 1.15, 2.35, 6.2}) {
        const double interp_db = mag_spline.eval(std::log10(w_test));
        const std::complex<double> L = plant.eval_freq(w_test);
        const double exact_db = gnc::mag_to_db(std::abs(L / (std::complex<double>(1.0, 0.0) + L)));
        EXPECT_NEAR(interp_db, exact_db, 1e-4);
    }
}

}  // namespace
