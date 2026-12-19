#include "gnc/hybrid_sil.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

TEST(HybridSilTest, DirectFormIITransposedMatchesDifferenceEquation) {
    // K(z) = (0.5*z - 0.25) / (z - 0.5), Ts = 0.1 s
    // Step response: u[0] = 0.5, u[1] = 0.5, u[2] = 0.5, ... (wait: DC gain = 0.25 / 0.5 = 0.5)
    // Check: y[0] = 0.5*1 = 0.5; y[1] = 0.5*1 - 0.25*1 + 0.5*0.5 = 0.5; ...
    // Test a non-trivial 2nd order filter: H(z) = (z^2 + 0.5z + 0.25) / (z^2 - 0.8z + 0.16)
    const gnc::DiscreteTF tf({1.0, 0.5, 0.25}, {1.0, -0.8, 0.16}, 0.1);
    gnc::DirectFormIIController ctrl(tf);

    std::vector<double> u_hist;
    for (int k = 0; k < 10; ++k) {
        const double e_k = 1.0;
        const double e_1 = (k >= 1) ? 1.0 : 0.0;
        const double e_2 = (k >= 2) ? 1.0 : 0.0;
        const double u_1 = (k >= 1) ? u_hist[static_cast<std::size_t>(k - 1)] : 0.0;
        const double u_2 = (k >= 2) ? u_hist[static_cast<std::size_t>(k - 2)] : 0.0;
        const double expected = e_k + 0.5 * e_1 + 0.25 * e_2 + 0.8 * u_1 - 0.16 * u_2;
        const double actual = ctrl.step(e_k);
        EXPECT_NEAR(actual, expected, 1e-12);
        u_hist.push_back(actual);
    }
}

TEST(HybridSilTest, ZohPhaseLossAndAllMethodsConvergeToUnitStep) {
    // Plant G(s) = 5 / (s * (s + 1)^2), synthesized lead compensator at omega_t = 1.0, gamma_k = 45 deg
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto comp = gnc::synthesize_lead_lag_with_gain(plant, 1.0, 45.0);

    const double Te = 0.1;
    const double dt = 0.001;
    const double duration_s = 25.0;

    // 1. Verify ZOH phase lag at omega_gc = 1.0 rad/s is ~2.9 deg (omega * Te / 2 = 2.865 deg)
    const double zoh_loss_deg = gnc::compute_zoh_phase_loss_deg(plant, Te, 1.0);
    EXPECT_NEAR(zoh_loss_deg, 2.8648, 5e-2);  // ~2.9 deg within 0.05 deg

    // 2. Verify continuous closed-loop & all 6 discretization methods converge to r(t) = 1.0
    const gnc::StateSpace plant_ss = gnc::to_fcc(plant);
    const gnc::StateSpace ctrl_ss = gnc::to_fcc(comp.tf);

    const auto tr_cont = gnc::simulate_continuous_step(plant_ss, ctrl_ss, duration_s, dt);
    const auto sm_cont = gnc::compute_step_metrics(tr_cont);
    EXPECT_LT(sm_cont.steady_state_error, 1e-2);

    const std::vector<gnc::DiscreteTF> discrete_controllers = {
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ZOH),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::FOH),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ForwardEuler),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::BackwardEuler),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::Tustin),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 1.0),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 10.0),
        gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 20.0)
    };

    for (const auto& kd : discrete_controllers) {
        const auto tr = gnc::simulate_hybrid_sil_step(plant_ss, kd, duration_s, dt);
        const auto sm = gnc::compute_step_metrics(tr);
        EXPECT_LT(sm.steady_state_error, 1e-2);
        EXPECT_LT(sm.overshoot_percent, 40.0);
    }
}

TEST(HybridSilTest, TimeDomainCriticalGainSweepMatchesDiscreteNyquist) {
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto comp = gnc::synthesize_lead_lag_with_gain(plant, 1.0, 45.0);
    const double Te = 0.1;

    const gnc::DiscreteTF g_zoh = gnc::c2d(plant, Te, gnc::DiscretizationMethod::ZOH);
    const gnc::DiscreteTF k_zoh = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ZOH);
    const auto margins_d = gnc::analyze_discrete_margins(k_zoh * g_zoh);

    const gnc::StateSpace plant_ss = gnc::to_fcc(plant);
    const double k_cr_time = gnc::sweep_critical_gain_time_domain(
        plant_ss, k_zoh, 1.5, 4.5, 35.0, 0.001, 5e-3
    );

    EXPECT_NEAR(k_cr_time, margins_d.critical_gain, 0.05);
}

TEST(HybridSilTest, CsvExportWritesExpectedHeaderAndRows) {
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto comp = gnc::synthesize_lead_lag_with_gain(plant, 1.0, 45.0);
    const gnc::StateSpace plant_ss = gnc::to_fcc(plant);
    const gnc::StateSpace ctrl_ss = gnc::to_fcc(comp.tf);
    const double Te = 0.1;
    const double dt = 0.001;
    const double duration_s = 1.0;

    const auto tr_cont = gnc::simulate_continuous_step(plant_ss, ctrl_ss, duration_s, dt);
    const auto tr_zoh = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ZOH), duration_s, dt);
    const auto tr_foh = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::FOH), duration_s, dt);
    const auto tr_ef = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ForwardEuler), duration_s, dt);
    const auto tr_eb = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::BackwardEuler), duration_s, dt);
    const auto tr_t = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::Tustin), duration_s, dt);
    const auto tr_w1 = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 1.0), duration_s, dt);
    const auto tr_w10 = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 10.0), duration_s, dt);
    const auto tr_w20 = gnc::simulate_hybrid_sil_step(
        plant_ss, gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 20.0), duration_s, dt);

    const gnc::SilComparisonDataset dataset{
        .time_s = tr_cont.time_s,
        .reference = tr_cont.reference,
        .y_cont = tr_cont.output,
        .y_zoh = tr_zoh.output,
        .y_foh = tr_foh.output,
        .y_ef = tr_ef.output,
        .y_eb = tr_eb.output,
        .y_tustin = tr_t.output,
        .y_tustin_w1 = tr_w1.output,
        .y_tustin_w10 = tr_w10.output,
        .y_tustin_w20 = tr_w20.output
    };

    const auto tmp_path = std::filesystem::temp_directory_path() / "gnc_sil_test_export.csv";
    gnc::export_sil_csv(tmp_path.string(), dataset, 10U);

    std::ifstream ifs(tmp_path);
    ASSERT_TRUE(ifs.is_open());
    std::string header;
    std::getline(ifs, header);
    EXPECT_EQ(header, "t,r,y_cont,y_zoh,y_foh,y_ef,y_eb,y_tustin,y_tustin_w1,y_tustin_w10,y_tustin_w20");

    std::size_t row_count = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) {
            ++row_count;
        }
    }
    EXPECT_EQ(row_count, 101U);  // 0.00 to 1.00 s at 10 ms stride
    ifs.close();
    std::filesystem::remove(tmp_path);
}

}  // namespace
