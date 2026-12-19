%% ref_ts2_discretization.m
% Reference validation script for TS2 modules against gnc-compensator-sil (C++20).
% Verifies:
%   1) TemaTS2_3: Nichols resonant peak M_r & -3 dB bandwidth omega_BW
%   2) TemaTS2_5: Analytical lead compensator synthesis & 6-method c2d margins

clear; clc;
fprintf('=== TS2 MATLAB Reference Validation ===\n\n');

%% 1. TemaTS2_3: Nichols Resonance & Bandwidth
% Case I: L(s) = 6 / (s*(s+1)*(s+2)) -> passes through (-180 deg, 0 dB)
L_case1 = tf(6, [1, 3, 2, 0]);
fprintf('[TemaTS2_3 Case I] |1 + L(j*sqrt(2))| = %.3e (M_r -> inf)\n', ...
    abs(1 + evalfr(L_case1, 1j * sqrt(2))));

% Case II: L(s) = 20 / (s*(s+4)) -> M_r = 1.94 dB
L_case2 = tf(20, [1, 4, 0]);
T_case2 = feedback(L_case2, 1);
[gpeak, ~] = getPeakGain(T_case2);
Mr_db = 20 * log10(gpeak);
fprintf('[TemaTS2_3 Case II] M_r = %.4f dB (target 1.94 dB)\n', Mr_db);
assert(abs(Mr_db - 1.94) < 1e-2);

% Case III: L(s) = 14.84 / (s*(s+4)) -> w_BW = 4.81 rad/s (at -3.0 dB)
L_case3 = tf(14.84, [1, 4, 0]);
T_case3 = feedback(L_case3, 1);
w_grid = linspace(0.01, 20, 20000);
mag_db = 20 * log10(abs(squeeze(freqresp(T_case3, w_grid))));
idx_bw = find(mag_db <= -3.0, 1, 'first');
fprintf('[TemaTS2_3 Case III] w_BW (-3.0 dB) = %.4f rad/s (target 4.81 rad/s)\n', w_grid(idx_bw));
assert(abs(w_grid(idx_bw) - 4.81) < 1e-2);

%% 2. TemaTS2_5: Lead Synthesis & Multi-Method Discretization
G = tf(5, conv([1, 0], conv([1, 1], [1, 1])));  % 5 / (s*(s+1)^2)
wt = 1.0;
gamma_k = 45.0;

g_wt = evalfr(G, 1j * wt);
phi_m_deg = (-180.0 + gamma_k) - rad2deg(angle(g_wt));
if phi_m_deg > 90
    phi_m_deg = phi_m_deg - 360;
elseif phi_m_deg < -90
    phi_m_deg = phi_m_deg + 360;
end
alpha = (1 + sind(phi_m_deg)) / (1 - sind(phi_m_deg));
T1 = sqrt(alpha) / wt;
T2 = 1 / (wt * sqrt(alpha));
kc = 1 / (sqrt(alpha) * abs(g_wt));
K = tf(kc * [T1, 1], [T2, 1]);

fprintf('\n[TemaTS2_5] kc = %.4f, T1 = %.4f s, T2 = %.4f s\n', kc, T1, T2);
assert(abs(kc - 0.1657) < 1e-4);
assert(abs(T1 - 2.4142) < 1e-4);
assert(abs(T2 - 0.4142) < 1e-4);

Te = 0.1;
G_zoh = c2d(G, Te, 'zoh');

z = tf('z', Te);
K_zoh = c2d(K, Te, 'zoh');
K_foh = c2d(K, Te, 'foh');
K_ef = minreal(kc * (T1 * (z - 1) / Te + 1) / (T2 * (z - 1) / Te + 1));
K_eb = minreal(kc * (T1 * (z - 1) / (Te * z) + 1) / (T2 * (z - 1) / (Te * z) + 1));
K_tustin = c2d(K, Te, 'tustin');
K_w1 = c2d(K, Te, c2dOptions('Method', 'tustin', 'PrewarpFrequency', 1.0));
K_w10 = c2d(K, Te, c2dOptions('Method', 'tustin', 'PrewarpFrequency', 10.0));
K_w20 = c2d(K, Te, c2dOptions('Method', 'tustin', 'PrewarpFrequency', 20.0));

methods = {'Continuous', 'ZOH', 'FOH', 'FwdEuler', 'BwdEuler', 'Tustin', 'Prewarp(w=1)', 'Prewarp(w=10)', 'Prewarp(w=20)'};
loops = {K*G, K_zoh*G_zoh, K_foh*G_zoh, K_ef*G_zoh, K_eb*G_zoh, K_tustin*G_zoh, K_w1*G_zoh, K_w10*G_zoh, K_w20*G_zoh};

fprintf('\n%-16s %10s %10s %10s %10s\n', 'Method', 'w_gc', 'PM [deg]', 'w_-pi', 'k_cr');
fprintf('%s\n', repmat('-', 1, 60));
for i = 1:numel(methods)
    [Gm, Pm, Wpc, Wgc] = margin(loops{i});
    fprintf('%-16s %10.4f %10.4f %10.4f %10.4f\n', methods{i}, Wgc, Pm, Wpc, Gm);
end
fprintf('\nAll TS2 MATLAB reference checks passed.\n');
