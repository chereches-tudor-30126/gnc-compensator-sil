#include "gnc/state_space.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

TEST(StateSpaceTest, CanonicalFormsFccAndFcoMatchBiproperTransferFunction) {
    // Minimal RC circuit (TemaTS1_2): H_m(s) = (tau^2*s^2 + 1) / (tau^2*s^2 + 2*tau*s + 1), tau = 0.5 s
    const double tau = 0.5;
    const double tau2 = tau * tau;
    const gnc::TransferFunction hm(
        gnc::Polynomial({tau2, 0.0, 1.0}),
        gnc::Polynomial({tau2, 2.0 * tau, 1.0})
    );

    const gnc::StateSpace fcc = gnc::to_fcc(hm);
    const gnc::StateSpace fco = gnc::to_fco(hm);

    EXPECT_EQ(fcc.num_states(), 2);
    EXPECT_EQ(fco.num_states(), 2);
    EXPECT_NEAR(fcc.D(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(fco.D(0, 0), 1.0, 1e-12);

    const std::vector<double> omegas = {0.01, 0.2, 1.0, 2.0, 5.0, 25.0, 100.0};
    for (const double w : omegas) {
        const std::complex<double> ref = hm.eval_freq(w);
        EXPECT_NEAR(std::abs(fcc.eval_siso_freq(w) - ref), 0.0, 1e-12);
        EXPECT_NEAR(std::abs(fco.eval_siso_freq(w) - ref), 0.0, 1e-12);
    }

    // Improper and delayed transfer functions must be rejected
    const gnc::TransferFunction improper({1.0, 0.0, 1.0}, {1.0, 1.0});
    EXPECT_THROW(static_cast<void>(gnc::to_fcc(improper)), std::invalid_argument);
    const gnc::TransferFunction delayed({1.0}, {1.0, 1.0}, 0.2);
    EXPECT_THROW(static_cast<void>(gnc::to_fcc(delayed)), std::invalid_argument);
}

TEST(StateSpaceTest, ParallelInterconnection3x3MatchesAnalyticalMatrix) {
    // TemaTS1_6: Parallel interconnection of two SISO systems -> 3x3 augmented MIMO system
    const gnc::TransferFunction g1({2.0, 1.0}, {1.0, 3.0, 2.0});   // biproper/strictly proper
    const gnc::TransferFunction g2({1.0, 4.0}, {1.0, 5.0});        // biproper (D2 = 1)

    const gnc::StateSpace ss1 = gnc::to_fcc(g1);
    const gnc::StateSpace ss2 = gnc::to_fco(g2);
    const gnc::StateSpace sys_par = gnc::parallel_interconnect(ss1, ss2);

    EXPECT_EQ(sys_par.num_states(), 3);
    EXPECT_EQ(sys_par.num_inputs(), 3);
    EXPECT_EQ(sys_par.num_outputs(), 3);

    const std::vector<double> omegas = {0.05, 0.5, 1.5, 4.0, 20.0};
    for (const double w : omegas) {
        const std::complex<double> s(0.0, w);
        const Eigen::MatrixXcd h_ss = sys_par.eval_s(s);

        const std::complex<double> v1 = g1.eval_freq(w);
        const std::complex<double> v2 = g2.eval_freq(w);

        Eigen::MatrixXcd h_ref(3, 3);
        h_ref << v1,  v1,      std::complex<double>(0.0, 0.0),
                 v1,  v1 + v2, v2,
                 std::complex<double>(0.0, 0.0), v2, v2;

        const double err = (h_ss - h_ref).cwiseAbs().maxCoeff();
        EXPECT_LT(err, 1e-10);
    }
}

TEST(StateSpaceTest, StateVariableFilterAt159Hz) {
    // TemaTS1_6: R = 10 kOhm, C = 100 nF => omega_0 = 1000 rad/s, f_0 = 159.1549 Hz
    const double R = 10e3;
    const double C = 100e-9;
    const auto svf = gnc::make_state_variable_filter(R, C);

    EXPECT_NEAR(svf.omega_0_rad_s, 1000.0, 1e-9);
    EXPECT_NEAR(svf.f_0_hz, 159.15494309189535, 1e-6);

    const double w0 = svf.omega_0_rad_s;
    const double lpf_db = gnc::mag_to_db(std::abs(svf.lpf.eval_freq(w0)));
    const double bpf_db = gnc::mag_to_db(std::abs(svf.bpf.eval_freq(w0)));
    const double hpf_db = gnc::mag_to_db(std::abs(svf.hpf.eval_freq(w0)));
    const double notch_db = gnc::mag_to_db(std::abs(svf.notch.eval_freq(w0)));

    EXPECT_NEAR(lpf_db, 0.0, 1e-2);
    EXPECT_NEAR(bpf_db, 0.0, 1e-2);
    EXPECT_NEAR(hpf_db, 0.0, 1e-2);
    EXPECT_LT(notch_db, -100.0);

    // Verify SIMO state-space realization matches all 4 transfer functions
    const std::vector<double> omegas = {10.0, 200.0, 1000.0, 5000.0};
    for (const double w : omegas) {
        const Eigen::MatrixXcd y_ss = svf.simo_state_space.eval_s(std::complex<double>(0.0, w));
        EXPECT_NEAR(std::abs(y_ss(0, 0) - svf.lpf.eval_freq(w)), 0.0, 1e-10);
        EXPECT_NEAR(std::abs(y_ss(1, 0) - svf.bpf.eval_freq(w)), 0.0, 1e-10);
        EXPECT_NEAR(std::abs(y_ss(2, 0) - svf.hpf.eval_freq(w)), 0.0, 1e-10);
        EXPECT_NEAR(std::abs(y_ss(3, 0) - svf.notch.eval_freq(w)), 0.0, 1e-10);
    }
}

TEST(StateSpaceTest, SecondOrderMetricsDisambiguateDecayAndOvershoot) {
    // TemaTS1_5: wn = 10 rad/s, zeta = 0.5
    const auto m = gnc::compute_second_order_metrics(10.0, 0.5);

    EXPECT_NEAR(m.decay_rate, 5.0, 1e-12);
    EXPECT_NEAR(m.omega_osc_rad_s, 10.0 * std::sqrt(0.75), 1e-12);
    EXPECT_NEAR(m.period_s, gnc::kTwoPi / m.omega_osc_rad_s, 1e-12);
    EXPECT_NEAR(m.overshoot_ratio, std::exp(-gnc::kPi * 0.5 / std::sqrt(0.75)), 1e-12);
    EXPECT_NEAR(m.overshoot_percent, 100.0 * m.overshoot_ratio, 1e-10);
    EXPECT_NEAR(m.settling_time_2pct_s, 0.8, 1e-12);

    EXPECT_THROW(static_cast<void>(gnc::compute_second_order_metrics(10.0, 1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(gnc::compute_second_order_metrics(-1.0, 0.5)), std::invalid_argument);
}

}  // namespace
