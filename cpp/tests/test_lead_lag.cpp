#include "gnc/lead_lag_tuner.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>

namespace {

TEST(LeadLagTest, CellAnalysisTemaTS2_1) {
    // Lead cell: K(s) = 2 * (3s + 1) / (0.5s + 1)
    const auto lead = gnc::analyze_lead_lag(2.0, 3.0, 0.5);
    EXPECT_NEAR(lead.alpha, 6.0, 1e-12);
    EXPECT_NEAR(lead.omega_m_rad_s, 1.0 / std::sqrt(1.5), 1e-12);
    EXPECT_NEAR(lead.phi_m_deg, gnc::rad_to_deg(std::asin(2.5 / 3.5)), 1e-12);
    EXPECT_GT(lead.phi_m_deg, 0.0);
    EXPECT_NEAR(lead.mag_at_wm_linear, 2.0 * std::sqrt(6.0), 1e-12);
    EXPECT_NEAR(lead.mag_at_wm_db, gnc::mag_to_db(2.0 * std::sqrt(6.0)), 1e-12);

    // Frequency evaluation at omega_m must match phi_m and mag_at_wm
    const std::complex<double> val = lead.tf.eval_freq(lead.omega_m_rad_s);
    EXPECT_NEAR(std::abs(val), lead.mag_at_wm_linear, 1e-12);
    EXPECT_NEAR(gnc::rad_to_deg(std::arg(val)), lead.phi_m_deg, 1e-12);

    // Lag cell: T1 < T2 gives negative phi_m
    const auto lag = gnc::analyze_lead_lag(1.0, 0.5, 2.0);
    EXPECT_LT(lag.phi_m_deg, 0.0);
    EXPECT_NEAR(lag.phi_m_deg, -gnc::rad_to_deg(std::asin(1.5 / 2.5)), 1e-12);
}

TEST(LeadLagTest, GainMarginSynthesisAndInfeasibilityTemaTS2_2) {
    // 1) Gain-margin synthesis: |Hp(j*omega_pc)| * sqrt(alpha) = m_k = 0.5
    // Choose Hp(s) = 1.6 / (s*(s+1)*(0.2*s+1)): omega_pc = sqrt(5) = 2.236 rad/s,
    // |Hp(j*sqrt(5))| = 1.6 / (sqrt(5) * sqrt(6) * sqrt(1.2)) = 0.399...
    // Construct plant matching TemaTS2_2 reference: omega_pc ~ 2.20 rad/s, |Hp(j*w_pc)| ~ 0.11
    // Hp(s) = 1.18 / (s * (0.4545*s + 1) * (0.4545*s + 1)) -> at w = 2.20, angle = -180, |Hp| = 1.18 / (2.2*2) ~ 0.268
    // With Hp(s) = 1.1 / ((s+1)*(s+2)*(0.2s+1)): w_pc = sqrt(12) = 3.464.
    // With Hp(s) = 1.1 / (s*(0.5s+1)*(0.413s+1)): w_pc = 1/sqrt(0.5*0.413) = 2.20 rad/s, |Hp| = 1.1 / (2.2 * 2.209) ~ 0.226
    // Let's use Hp(s) = 0.484 / (s * (0.454545*s + 1)^2): w_pc = 2.20 rad/s, |Hp(j*w_pc)| = 0.110 -> sqrt(alpha) = 0.5/0.11 = 4.545 => T1 = 2.07 s, T2 = 0.10 s
    const double tau = 1.0 / 2.20;
    const gnc::Polynomial den_p = gnc::Polynomial({1.0, 0.0}) * gnc::Polynomial({tau, 1.0}) * gnc::Polynomial({tau, 1.0});
    const gnc::TransferFunction hp(gnc::Polynomial({0.484}), den_p);

    const auto lead_mk = gnc::synthesize_lead_gain_margin(hp, 0.5);
    EXPECT_NEAR(lead_mk.T1, 2.07, 1e-2);
    EXPECT_NEAR(lead_mk.T2, 0.10, 1e-2);
    // Verify exact closed-loop condition |Hp(j*omega_pc) * K(j*omega_pc)| == m_k = 0.5
    const std::complex<double> loop_at_pc =
        hp.eval_freq(lead_mk.omega_m_rad_s) * lead_mk.tf.eval_freq(lead_mk.omega_m_rad_s);
    EXPECT_NEAR(std::abs(loop_at_pc), 0.5, 1e-10);

    // 2) Physical infeasibility check for kc = 1 and target_pm = 45 deg on G(s) = 5 / (s*(s+1)^2)
    const gnc::TransferFunction plant_ts2({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto feas = gnc::check_unity_gain_lead_feasibility(plant_ts2, 45.0);
    EXPECT_FALSE(feas.feasible);
    EXPECT_FALSE(feas.params.has_value());
    EXPECT_LT(feas.max_phase_surplus_deg, 0.0);
    EXPECT_FALSE(feas.diagnostic.empty());

    // Verify feasibility returns true when a mild phase margin is physically achievable with kc = 1
    const gnc::TransferFunction mild_plant({1.0}, {1.0, 2.0, 0.0});  // 1 / (s*(s+2))
    const auto feas_ok = gnc::check_unity_gain_lead_feasibility(mild_plant, 65.0);
    EXPECT_TRUE(feas_ok.feasible);
    ASSERT_TRUE(feas_ok.params.has_value());
    EXPECT_NEAR(feas_ok.params->kc, 1.0, 1e-12);
}

TEST(LeadLagTest, CompleteSynthesisAndMultiMethodC2dTemaTS2_5) {
    // Plant G(s) = 5 / (s * (s + 1)^2), omega_t = 1.0 rad/s, gamma_k = 45 deg
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto comp = gnc::synthesize_lead_lag_with_gain(plant, 1.0, 45.0);

    EXPECT_NEAR(comp.kc, 0.1657, 1e-4);
    EXPECT_NEAR(comp.T1, 2.4142, 1e-4);
    EXPECT_NEAR(comp.T2, 0.4142, 1e-4);

    const gnc::TransferFunction open_loop_c = comp.tf * plant;
    const auto margins_c = gnc::analyze_margins_with_delay(open_loop_c, 1.0);
    EXPECT_NEAR(margins_c.omega_gc_rad_s, 1.0, 1e-6);
    EXPECT_NEAR(margins_c.phase_margin_deg, 45.0, 1e-4);
    EXPECT_TRUE(margins_c.is_stable);

    // Discretize G(s) with ZOH and K(s) with all 6 methods at Ts = 0.1 s
    const double Ts = 0.1;
    const gnc::DiscreteTF g_zoh = gnc::c2d(plant, Ts, gnc::DiscretizationMethod::ZOH);

    const auto k_zoh = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::ZOH);
    const auto k_foh = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::FOH);
    const auto k_fe = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::ForwardEuler);
    const auto k_be = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::BackwardEuler);
    const auto k_tustin = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::Tustin);
    const auto k_prewarp1 = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::TustinPrewarp, 1.0);
    const auto k_prewarp10 = gnc::c2d(comp.tf, Ts, gnc::DiscretizationMethod::TustinPrewarp, 10.0);

    // All 6 methods must preserve exact DC gain K_d(1) == kc
    for (const auto& kd : {k_zoh, k_foh, k_fe, k_be, k_tustin, k_prewarp1, k_prewarp10}) {
        EXPECT_NEAR(kd.dc_gain(), comp.kc, 1e-10);
    }

    // Pre-warped Tustin must match continuous K(j*w_p) identically at w_p
    EXPECT_NEAR(std::abs(k_prewarp1.eval_freq(1.0) - comp.tf.eval_freq(1.0)), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(k_prewarp10.eval_freq(10.0) - comp.tf.eval_freq(10.0)), 0.0, 1e-12);

    // State-space c2d and TF c2d must agree identically on frequency response
    const gnc::StateSpace k_ss = gnc::to_fcc(comp.tf);
    for (const auto method : {
             gnc::DiscretizationMethod::ZOH,
             gnc::DiscretizationMethod::FOH,
             gnc::DiscretizationMethod::ForwardEuler,
             gnc::DiscretizationMethod::BackwardEuler,
             gnc::DiscretizationMethod::Tustin
         }) {
        const auto dss = gnc::discretize_state_space(k_ss, Ts, method);
        const auto dtf = gnc::c2d(comp.tf, Ts, method);
        for (const double w : {0.2, 1.0, 5.0, 15.0}) {
            const std::complex<double> z = std::exp(std::complex<double>(0.0, w * Ts));
            EXPECT_NEAR(std::abs(dss.sys.eval_s(z)(0, 0) - dtf.eval_z(z)), 0.0, 1e-10);
        }
    }

    // Discrete open-loop stability margins: L_d(z) = K(z) * G^zoh(z)
    const auto m_zoh = gnc::analyze_discrete_margins(k_zoh * g_zoh);
    const auto m_foh = gnc::analyze_discrete_margins(k_foh * g_zoh);
    const auto m_fe = gnc::analyze_discrete_margins(k_fe * g_zoh);
    const auto m_be = gnc::analyze_discrete_margins(k_be * g_zoh);
    const auto m_tustin = gnc::analyze_discrete_margins(k_tustin * g_zoh);
    const auto m_pre10 = gnc::analyze_discrete_margins(k_prewarp10 * g_zoh);

    // Verify ZOH phase loss relative to continuous (approx omega_gc * Ts / 2 + K_zoh lag)
    const double zoh_phase_loss_deg = margins_c.phase_margin_deg - m_zoh.phase_margin_deg;
    EXPECT_GT(zoh_phase_loss_deg, 2.0);
    EXPECT_LT(zoh_phase_loss_deg, 8.0);

    // All discrete loops remain closed-loop stable at nominal gain
    for (const auto& m : {m_zoh, m_foh, m_fe, m_be, m_tustin, m_pre10}) {
        EXPECT_TRUE(m.is_stable);
        EXPECT_GT(m.critical_gain, 1.0);
        EXPECT_GT(m.phase_margin_deg, 30.0);
    }

    // Verify FOH & Tustin preserve higher stability margin than ZOH & Backward Euler
    EXPECT_GT(m_tustin.phase_margin_deg, m_zoh.phase_margin_deg);
    EXPECT_GT(m_foh.phase_margin_deg, m_zoh.phase_margin_deg);
}

}  // namespace
