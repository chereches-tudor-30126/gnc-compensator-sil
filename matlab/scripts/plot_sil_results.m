%% plot_sil_results.m
% Plots the C++ SIL benchmark CSV datasets in MATLAB.

clear; clc;
script_dir = fileparts(mfilename('fullpath'));
repo_root = fileparts(fileparts(script_dir));
csv_dir = fullfile(repo_root, 'build', 'sil_out');

sil = readtable(fullfile(csv_dir, 'sil_step_comparison.csv'));
nyq_delay = readtable(fullfile(csv_dir, 'nyquist_delay_pade.csv'));
nyq_c2d = readtable(fullfile(csv_dir, 'c2d_nyquist_comparison.csv'));

figure('Name', 'Hybrid SIL Step Response', 'Color', 'w');
plot(sil.t, sil.y_cont, 'k--', 'LineWidth', 1.8); hold on;
plot(sil.t, sil.y_zoh, 'LineWidth', 1.4);
plot(sil.t, sil.y_foh, 'LineWidth', 1.4);
plot(sil.t, sil.y_tustin, 'LineWidth', 1.4);
plot(sil.t, sil.y_tustin_w10, 'LineWidth', 1.4);
yline(1.0, ':k');
grid on; xlabel('Time [s]'); ylabel('Output y(t)');
title('Hybrid SIL Closed-Loop Step Response (T_e = 0.1 s, RK4 dt = 1 ms)');
legend({'Continuous', 'ZOH', 'FOH', 'Tustin', 'Tustin Prewarp (\omega_p=10)'}, 'Location', 'best');

figure('Name', 'Nyquist Delay Exact vs Pade', 'Color', 'w');
plot(nyq_delay.exact_re, nyq_delay.exact_im, 'b', 'LineWidth', 1.8); hold on;
plot(nyq_delay.pade1_re, nyq_delay.pade1_im, 'r--', 'LineWidth', 1.4);
plot(nyq_delay.pade2_re, nyq_delay.pade2_im, 'g-.', 'LineWidth', 1.4);
plot(-1, 0, 'kx', 'MarkerSize', 10, 'LineWidth', 2);
grid on; axis equal; xlabel('Re\{H(j\omega)\}'); ylabel('Im\{H(j\omega)\}');
title('Nyquist Hodograph with Pure Transport Delay (\tau_m = 2.5 s)');
legend({'Exact e^{-j\omega\tau_m}', 'Pade [1/1]', 'Pade [2/2]', '(-1, 0j)'}, 'Location', 'best');

figure('Name', 'Nyquist C2D Comparison', 'Color', 'w');
plot(nyq_c2d.cont_re, nyq_c2d.cont_im, 'k--', 'LineWidth', 1.8); hold on;
plot(nyq_c2d.zoh_re, nyq_c2d.zoh_im, 'LineWidth', 1.4);
plot(nyq_c2d.foh_re, nyq_c2d.foh_im, 'LineWidth', 1.4);
plot(nyq_c2d.tustin_re, nyq_c2d.tustin_im, 'LineWidth', 1.4);
plot(nyq_c2d.prewarp10_re, nyq_c2d.prewarp10_im, 'LineWidth', 1.4);
plot(-1, 0, 'rx', 'MarkerSize', 10, 'LineWidth', 2);
grid on; xlim([-2.0, 0.5]); ylim([-2.0, 0.5]);
xlabel('Re\{L(j\omega)\}'); ylabel('Im\{L(j\omega)\}');
title('Open-Loop Nyquist Near Critical Point (-1, 0j)');
legend({'Continuous', 'ZOH', 'FOH', 'Tustin', 'Prewarp (\omega_p=10)', '(-1, 0j)'}, 'Location', 'best');
