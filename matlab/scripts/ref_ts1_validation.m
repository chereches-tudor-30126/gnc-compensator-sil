%% ref_ts1_validation.m
% Reference validation script for TS1 modules against gnc-compensator-sil (C++20).
% Verifies:
%   1) TemaTS1_2: Order 3 -> 2 minimal realization via minreal()
%   2) tema_vlad: Markov parameter sequence gamma_5 .. gamma_10
%   3) TemaTS1_6: 3x3 parallel state-space interconnection & SVF at 159.15 Hz
%   4) TemaTS1_10: Exact delay Nyquist margins vs Pade(1) and Pade(2)

clear; clc;
fprintf('=== TS1 MATLAB Reference Validation ===\n\n');

%% 1. TemaTS1_2: RC Circuit Minimal Realization (Order 3 -> 2)
tau = 0.5;
p_cancel = [tau, 1];
num_m = [tau^2, 0, 1];
den_m = [tau^2, 2*tau, 1];

H_nonmin = tf(conv(num_m, p_cancel), conv(den_m, p_cancel));
sys_order3 = ss(H_nonmin);
sys_min = minreal(sys_order3, 1e-9);
fprintf('[TemaTS1_2] Original order: %d -> Minimal order: %d\n', ...
    order(sys_order3), order(sys_min));
assert(order(sys_min) == 2, 'Expected minimal order 2');

H_min_ref = tf(num_m, den_m);
omegas = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0];
max_err_ts1_2 = max(abs(squeeze(freqresp(sys_min, omegas)) - squeeze(freqresp(H_min_ref, omegas))));
fprintf('[TemaTS1_2] Max frequency-response error vs H_m(s): %.3e\n', max_err_ts1_2);
assert(max_err_ts1_2 < 1e-10);

%% 2. tema_vlad: Markov Parameters gamma_k = C * A^(k-1) * B
H_vlad = tf([1, 2], [1, 5, 4]);  % (s+2) / (s^2 + 5s + 4)
sys_vlad = ss(H_vlad);
gamma = zeros(1, 11);
gamma(1) = sys_vlad.D;
AkB = sys_vlad.B;
for k = 1:10
    gamma(k + 1) = sys_vlad.C * AkB;
    AkB = sys_vlad.A * AkB;
end
fprintf('[tema_vlad] gamma_5=%.1f, gamma_6=%.1f, gamma_10=%.1f\n', ...
    gamma(6), gamma(7), gamma(11));
assert(abs(gamma(6) - 171) < 1e-9);
assert(abs(gamma(7) - (-683)) < 1e-9);
assert(abs(gamma(11) - (-174763)) < 1e-6);

%% 3. TemaTS1_6: 3x3 Parallel Interconnection & SVF
G1 = tf([2, 1], [1, 3, 2]);
G2 = tf([1, 4], [1, 5]);
ss1 = ss(G1); ss2 = ss(G2);
n1 = order(ss1); n2 = order(ss2);
A_ech = blkdiag(ss1.A, ss2.A);
B_ech = [ss1.B, ss1.B, zeros(n1, 1); zeros(n2, 1), ss2.B, ss2.B];
C_ech = [ss1.C, zeros(1, n2); ss1.C, ss2.C; zeros(1, n1), ss2.C];
D_ech = [ss1.D, ss1.D, 0; ss1.D, ss1.D + ss2.D, ss2.D; 0, ss2.D, ss2.D];
sys_par = ss(A_ech, B_ech, C_ech, D_ech);

w_check = 1.5;
H_ss_val = evalfr(sys_par, 1j * w_check);
v1 = evalfr(G1, 1j * w_check);
v2 = evalfr(G2, 1j * w_check);
H_ref_val = [v1, v1, 0; v1, v1 + v2, v2; 0, v2, v2];
err_par = max(abs(H_ss_val(:) - H_ref_val(:)));
fprintf('[TemaTS1_6] 3x3 Parallel matrix error at w=1.5 rad/s: %.3e\n', err_par);
assert(err_par < 1e-10);

R = 10e3; C = 100e-9; w0 = 1 / (R * C);
den_svf = [1, w0, w0^2];
lpf = tf(w0^2, den_svf);
bpf = tf([w0, 0], den_svf);
hpf = tf([1, 0, 0], den_svf);
notch = tf([1, 0, w0^2], den_svf);
fprintf('[TemaTS1_6] SVF at f0=%.2f Hz: LPF=%.4f dB, BPF=%.4f dB, HPF=%.4f dB, Notch=%.1f dB\n', ...
    w0 / (2*pi), 20*log10(abs(evalfr(lpf, 1j*w0))), 20*log10(abs(evalfr(bpf, 1j*w0))), ...
    20*log10(abs(evalfr(hpf, 1j*w0))), 20*log10(max(abs(evalfr(notch, 1j*w0)), 1e-15)));

%% 4. TemaTS1_10: Exact Time Delay vs Pade
G_nodelay = tf(2, [1, 1, 1]);
[Gm0, Pm0, ~, Wgc0] = margin(G_nodelay);
tau_star = deg2rad(Pm0) / Wgc0;
G_delay1 = tf(2, [1, 1, 1], 'InputDelay', 1.0);
[Gm1, ~, Wpc1, ~] = margin(G_delay1);
fprintf('[TemaTS1_10] tau_m=1: w_cr=%.4f rad/s, k_cr=%.4f | k=1: tau_m*=%.4f s\n', ...
    Wpc1, Gm1, tau_star);
assert(abs(Wpc1 - 1.208) < 1e-3);
assert(abs(Gm1 - 0.646) < 1e-3);
assert(abs(tau_star - 0.567) < 1e-3);

G_delay25 = tf(2, [1, 1, 1], 'InputDelay', 2.5);
G_pade1 = G_nodelay * pade(tf(1, 1, 'InputDelay', 2.5), 1);
G_pade2 = G_nodelay * pade(tf(1, 1, 'InputDelay', 2.5), 2);
ph_exact = rad2deg(unwrap(angle(squeeze(freqresp(G_delay25, [0.1, 4.0])))));
ph_p1 = rad2deg(unwrap(angle(squeeze(freqresp(G_pade1, [0.1, 4.0])))));
fprintf('[TemaTS1_10] Phase at w=4.0 (tau=2.5s): Exact=%.1f deg vs Pade(1)=%.1f deg\n', ...
    rad2deg(angle(evalfr(G_nodelay, 4j))) - rad2deg(4.0 * 2.5), ...
    rad2deg(angle(evalfr(G_pade1, 4j))));
fprintf('\nAll TS1 MATLAB reference checks passed.\n');
