#include "gnc/hybrid_sil.hpp"
#include "gnc/lead_lag_tuner.hpp"
#include "gnc/nyquist_delay.hpp"
#include "gnc/state_space.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void export_nyquist_delay_csv(const std::string& filepath) {
    const double tau_m = 2.5;
    const gnc::TransferFunction plant({2.0}, {1.0, 1.0, 1.0}, 0.0);
    const gnc::TransferFunction exact_delayed({2.0}, {1.0, 1.0, 1.0}, tau_m);
    const gnc::TransferFunction pade1 = plant * gnc::pade_approx(tau_m, 1);
    const gnc::TransferFunction pade2 = plant * gnc::pade_approx(tau_m, 2);

    const auto pts_exact = gnc::sample_nyquist(exact_delayed, 0.02, 10.0, 600, true);
    const auto pts_pade1 = gnc::sample_nyquist(pade1, 0.02, 10.0, 600, true);
    const auto pts_pade2 = gnc::sample_nyquist(pade2, 0.02, 10.0, 600, true);

    std::ofstream ofs(filepath);
    ofs << "omega,exact_re,exact_im,pade1_re,pade1_im,pade2_re,pade2_im,exact_phase_deg,pade1_phase_deg,pade2_phase_deg\n";
    ofs << std::setprecision(10);
    for (std::size_t i = 0; i < pts_exact.size(); ++i) {
        ofs << pts_exact[i].omega_rad_s << ','
            << pts_exact[i].response.real() << ',' << pts_exact[i].response.imag() << ','
            << pts_pade1[i].response.real() << ',' << pts_pade1[i].response.imag() << ','
            << pts_pade2[i].response.real() << ',' << pts_pade2[i].response.imag() << ','
            << pts_exact[i].phase_deg << ','
            << pts_pade1[i].phase_deg << ','
            << pts_pade2[i].phase_deg << '\n';
    }
}

void export_c2d_nyquist_csv(
    const std::string& filepath,
    const gnc::TransferFunction& open_loop_c,
    const gnc::DiscreteTF& g_zoh,
    const std::vector<std::pair<std::string, gnc::DiscreteTF>>& controllers
) {
    const double w_max = 0.98 * (gnc::kPi / g_zoh.Ts);
    const std::size_t n_pts = 500;
    const double log_min = std::log10(0.05);
    const double log_max = std::log10(w_max);

    std::ofstream ofs(filepath);
    ofs << "omega,cont_re,cont_im";
    for (const auto& [name, kd] : controllers) {
        (void)kd;
        ofs << ',' << name << "_re," << name << "_im";
    }
    ofs << '\n';
    ofs << std::setprecision(10);

    for (std::size_t i = 0; i < n_pts; ++i) {
        const double lw = log_min + (log_max - log_min) * static_cast<double>(i) / static_cast<double>(n_pts - 1U);
        const double w = std::pow(10.0, lw);
        const std::complex<double> lc = open_loop_c.eval_freq(w);
        ofs << w << ',' << lc.real() << ',' << lc.imag();
        const std::complex<double> gz = g_zoh.eval_freq(w);
        for (const auto& [name, kd] : controllers) {
            (void)name;
            const std::complex<double> ld = kd.eval_freq(w) * gz;
            ofs << ',' << ld.real() << ',' << ld.imag();
        }
        ofs << '\n';
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    std::filesystem::path out_dir = ".";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--out-dir") {
            out_dir = argv[i + 1];
        }
    }
    std::filesystem::create_directories(out_dir);

    // Benchmark Plant G(s) = 5 / (s * (s + 1)^2), omega_t = 1.0 rad/s, gamma_k = 45 deg
    const gnc::TransferFunction plant({5.0}, {1.0, 2.0, 1.0, 0.0});
    const auto comp = gnc::synthesize_lead_lag_with_gain(plant, 1.0, 45.0);
    const gnc::TransferFunction open_loop_c = comp.tf * plant;
    const gnc::MarginResult margins_c = gnc::analyze_margins_with_delay(open_loop_c, 1.0);

    const double Te = 0.1;   // 10 Hz controller sampling
    const double dt = 0.001; // 1 kHz continuous plant RK4 integration
    const double Tsim = 15.0;

    const gnc::DiscreteTF g_zoh = gnc::c2d(plant, Te, gnc::DiscretizationMethod::ZOH);
    const gnc::DiscreteTF k_zoh = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ZOH);
    const gnc::DiscreteTF k_foh = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::FOH);
    const gnc::DiscreteTF k_ef = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::ForwardEuler);
    const gnc::DiscreteTF k_eb = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::BackwardEuler);
    const gnc::DiscreteTF k_tustin = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::Tustin);
    const gnc::DiscreteTF k_w1 = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 1.0);
    const gnc::DiscreteTF k_w10 = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 10.0);
    const gnc::DiscreteTF k_w20 = gnc::c2d(comp.tf, Te, gnc::DiscretizationMethod::TustinPrewarp, 20.0);

    const gnc::StateSpace plant_ss = gnc::to_fcc(plant);
    const gnc::StateSpace ctrl_ss = gnc::to_fcc(comp.tf);

    const auto tr_cont = gnc::simulate_continuous_step(plant_ss, ctrl_ss, Tsim, dt);
    const auto tr_zoh = gnc::simulate_hybrid_sil_step(plant_ss, k_zoh, Tsim, dt);
    const auto tr_foh = gnc::simulate_hybrid_sil_step(plant_ss, k_foh, Tsim, dt);
    const auto tr_ef = gnc::simulate_hybrid_sil_step(plant_ss, k_ef, Tsim, dt);
    const auto tr_eb = gnc::simulate_hybrid_sil_step(plant_ss, k_eb, Tsim, dt);
    const auto tr_tustin = gnc::simulate_hybrid_sil_step(plant_ss, k_tustin, Tsim, dt);
    const auto tr_w1 = gnc::simulate_hybrid_sil_step(plant_ss, k_w1, Tsim, dt);
    const auto tr_w10 = gnc::simulate_hybrid_sil_step(plant_ss, k_w10, Tsim, dt);
    const auto tr_w20 = gnc::simulate_hybrid_sil_step(plant_ss, k_w20, Tsim, dt);

    const double zoh_loss = gnc::compute_zoh_phase_loss_deg(plant, Te, 1.0);

    std::cout << "=== gnc-compensator-sil Hybrid Benchmark ===\n"
              << std::fixed << std::setprecision(4)
              << "Synthesized Lead Compensator: kc = " << comp.kc
              << ", T1 = " << comp.T1 << " s, T2 = " << comp.T2 << " s\n"
              << "ZOH Plant Phase Loss @ 1.0 rad/s (Te=0.1 s): " << zoh_loss << " deg\n\n";

    std::cout << std::left << std::setw(16) << "Method"
              << std::right << std::setw(10) << "w_gc"
              << std::setw(10) << "PM [deg]"
              << std::setw(10) << "w_-pi"
              << std::setw(10) << "k_cr"
              << std::setw(10) << "OS [%]"
              << std::setw(10) << "Ts_2% [s]" << '\n';
    std::cout << std::string(76, '-') << '\n';

    auto print_cont = [&]() {
        const auto sm = gnc::compute_step_metrics(tr_cont);
        std::cout << std::left << std::setw(16) << "Continuous"
                  << std::right << std::setw(10) << margins_c.omega_gc_rad_s
                  << std::setw(10) << margins_c.phase_margin_deg
                  << std::setw(10) << margins_c.omega_pc_rad_s
                  << std::setw(10) << margins_c.critical_gain
                  << std::setw(10) << sm.overshoot_percent
                  << std::setw(10) << sm.settling_time_2pct_s << '\n';
    };
    print_cont();

    const std::vector<std::tuple<std::string, gnc::DiscreteTF, gnc::SilTrace>> rows = {
        {"ZOH", k_zoh, tr_zoh},
        {"FOH", k_foh, tr_foh},
        {"FwdEuler", k_ef, tr_ef},
        {"BwdEuler", k_eb, tr_eb},
        {"Tustin", k_tustin, tr_tustin},
        {"Prewarp(w=1)", k_w1, tr_w1},
        {"Prewarp(w=10)", k_w10, tr_w10},
        {"Prewarp(w=20)", k_w20, tr_w20}
    };

    for (const auto& [name, kd, tr] : rows) {
        const auto dm = gnc::analyze_discrete_margins(kd * g_zoh);
        const auto sm = gnc::compute_step_metrics(tr);
        std::cout << std::left << std::setw(16) << name
                  << std::right << std::setw(10) << dm.omega_gc_rad_s
                  << std::setw(10) << dm.phase_margin_deg
                  << std::setw(10) << dm.omega_pc_rad_s
                  << std::setw(10) << dm.critical_gain
                  << std::setw(10) << sm.overshoot_percent
                  << std::setw(10) << sm.settling_time_2pct_s << '\n';
    }

    const gnc::SilComparisonDataset dataset{
        .time_s = tr_cont.time_s,
        .reference = tr_cont.reference,
        .y_cont = tr_cont.output,
        .y_zoh = tr_zoh.output,
        .y_foh = tr_foh.output,
        .y_ef = tr_ef.output,
        .y_eb = tr_eb.output,
        .y_tustin = tr_tustin.output,
        .y_tustin_w1 = tr_w1.output,
        .y_tustin_w10 = tr_w10.output,
        .y_tustin_w20 = tr_w20.output
    };

    const auto sil_csv = (out_dir / "sil_step_comparison.csv").string();
    const auto nyq_delay_csv = (out_dir / "nyquist_delay_pade.csv").string();
    const auto nyq_c2d_csv = (out_dir / "c2d_nyquist_comparison.csv").string();

    gnc::export_sil_csv(sil_csv, dataset, 10U);  // 10 ms export resolution
    export_nyquist_delay_csv(nyq_delay_csv);
    export_c2d_nyquist_csv(
        nyq_c2d_csv,
        open_loop_c,
        g_zoh,
        {
            {"zoh", k_zoh},
            {"foh", k_foh},
            {"ef", k_ef},
            {"eb", k_eb},
            {"tustin", k_tustin},
            {"prewarp10", k_w10}
        }
    );

    std::cout << "\nExported CSV artifacts to: " << std::filesystem::absolute(out_dir).string() << '\n';
    return 0;
}
