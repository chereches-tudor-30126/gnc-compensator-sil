# Mathematical Reference & Errata Resolution

This document summarizes the mathematical formulations implemented in `gnc-compensator-sil` and documents the rigorous errata resolutions applied during verification.

## 1. LTI State-Space & Ho-Kalman Minimal Realization

### 1.1 Biproper Canonical Realizations (CCF / OCF)
Given a proper SISO transfer function normalized to monic denominator:
$$H(s) = \frac{b_n s^n + b_{n-1} s^{n-1} + \dots + b_0}{s^n + a_{n-1} s^{n-1} + \dots + a_0} = D + \frac{\sum_{k=0}^{n-1} (b_k - D a_k) s^k}{s^n + \sum_{k=0}^{n-1} a_k s^k}, \quad D = b_n$$
The Controllable Canonical Form (CCF) sets $\tilde{b}_k = b_k - b_n a_k$, and the Observable Canonical Form (OCF) is its exact dual $(A^T, C^T, B^T, D)$.

### 1.2 RC Circuit Order Reduction ($3 \to 2$) — Erratum Resolution
A non-minimal 3rd-order RC bridge topology with a pole-zero cancellation at $s = -1/\tau$ simplifies to:
$$H_m(s) = \frac{\tau^2 s^2 + 1}{\tau^2 s^2 + 2\tau s + 1} = 1 + \frac{-\frac{2}{\tau}s}{s^2 + \frac{2}{\tau}s + \frac{1}{\tau^2}}$$
*(Corrected from an earlier source typographical sign error $-\frac{1}{\tau^2}$ in the numerator.)* All passive RC diagonal state-matrix terms retain negative signs for physical stability, validated against $C(sI - A)^{-1}B + D \equiv H(s)$.

### 1.3 Ho-Kalman SVD Realization
From MIMO Markov parameters $\gamma_0 = D$ and $\gamma_k = C A^{k-1} B$ ($k \ge 1$), block Hankel matrices $H_0, H_1 \in \mathbb{R}^{(Lp) \times (Lm)}$ are constructed:
$$(H_0)_{i,j} = \gamma_{i+j+1}, \qquad (H_1)_{i,j} = \gamma_{i+j+2}$$
Taking $H_0 = U \Sigma V^T$ via `Eigen::JacobiSVD` and retaining $\sigma_i > \text{tol}$ ($n'$ modes):
$$C_m = \left(U_1 \Sigma_1^{1/2}\right)_{0:p-1, :}, \quad B_m = \left(\Sigma_1^{1/2} V_1^T\right)_{:, 0:m-1}, \quad A_m = \Sigma_1^{-1/2} U_1^T H_1 V_1 \Sigma_1^{-1/2}, \quad D_m = \gamma_0$$

### 1.4 Second-Order Metric Disambiguation
To avoid symbol overload on $\sigma$, time-domain metrics explicitly separate:
- **Envelope decay rate:** $\sigma_{\text{decay}} = \xi \omega_n$ `[1/s]`
- **Fractional overshoot ratio:** $\sigma_{\text{os}} = \exp\left(-\frac{\pi\xi}{\sqrt{1-\xi^2}}\right)$ `[-]`

---

## 2. Frequency Domain, Transport Delay & Nichols Analysis

### 2.1 Exact Transport Delay vs. Padé Approximants
The delayed open-loop frequency response is evaluated exactly as:
$$H(j\omega) = \frac{N(j\omega)}{D(j\omega)} e^{-j\omega\tau_m}$$
Rational phase $\phi_{\text{rat}}(\omega) = \arg(G(j\omega))$ is unwrapped independently of $-\omega\tau_m$ so large delays never trigger $2\pi$ phase-unwrapping artifacts during bisection for $\omega_{cr}$, $k_{cr} = 1/|H(j\omega_{cr})|$, or critical delay $\tau_m^* = \frac{\pi + \phi_{\text{rat}}(\omega_{gc})}{\omega_{gc}}$.

### 2.2 Constant $M/N$ Circles & $O(N)$ Cubic Spline
For $L(j\omega) = X + jY$ and closed-loop $T = L/(1+L)$:
- **Constant-$M$ circle ($|T| = M \neq 1$):** center $\left(-\frac{M^2}{M^2-1}, 0\right)$, radius $\frac{M}{|M^2-1|}$.
- **Constant-$N$ circle ($\operatorname{Im}(T)/\operatorname{Re}(T) = N \neq 0$):** center $\left(-\frac{1}{2}, \frac{1}{2N}\right)$, radius $\frac{\sqrt{N^2+1}}{2|N|}$.
- **Natural Cubic Spline:** tridiagonal second-derivative system solved in $O(N)$ via the Thomas algorithm.

---

## 3. Lead-Lag Synthesis & Multi-Method Discretization

### 3.1 Analytical Lead-Lag Compensator
For $K(s) = k_c \frac{T_1 s + 1}{T_2 s + 1}$ with $\alpha = T_1 / T_2$:
$$\omega_m = \frac{1}{\sqrt{T_1 T_2}}, \qquad \phi_m = \arcsin\left(\frac{T_1 - T_2}{T_1 + T_2}\right), \qquad |K(j\omega_m)| = k_c \sqrt{\alpha}$$

### 3.2 Unity-Gain ($k_c = 1$) Physical Infeasibility
At any candidate crossover $\omega_t$ with $|G(j\omega_t)| < 1$, imposing $|K(j\omega_t)G(j\omega_t)| = 1$ with $k_c = 1$ fixes $\alpha = 1 / |G(j\omega_t)|^2$, yielding maximum available lead:
$$\phi_{\text{avail}}(\omega_t) = \arcsin\left(\frac{1 - |G(j\omega_t)|^2}{1 + |G(j\omega_t)|^2}\right)$$
Whenever $\phi_{\text{avail}}(\omega_t) < (-\pi + \gamma_k) - \angle G(j\omega_t)$ across the entire $|G| < 1$ domain, $k_c = 1$ is physically infeasible and adjustable attenuation $k_c < 1$ is required.

### 3.3 Continuous-to-Discrete (`c2d`) Formulations
1. **ZOH / FOH:** Van Loan augmented block matrix exponential (`Eigen::MatrixExponential`).
2. **Forward Euler:** $s \leftarrow \frac{z - 1}{T_e}$.
3. **Backward Euler:** $s \leftarrow \frac{z - 1}{T_e z}$.
4. **Tustin (Bilinear):** $s \leftarrow \frac{2}{T_e}\frac{z - 1}{z + 1}$.
5. **Pre-warped Tustin:** $s \leftarrow \frac{\omega_p}{\tan(\omega_p T_e / 2)}\frac{z - 1}{z + 1}$, guaranteeing exact frequency-response parity at $\omega = \omega_p$.
