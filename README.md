# gnc-compensator-sil

**Analytical Lead-Lag Synthesis, Frequency-Domain Analyzer & Hybrid Software-in-the-Loop (SIL) Simulator**

> **Status:** Initial repository bootstrap. Core C++20/Eigen3 library, GoogleTest validation suite, MATLAB/Simulink parity scripts, and Python visualization tools are under active development.

## Overview

`gnc-compensator-sil` is a deterministic C++20 control systems engineering library and SIL simulation framework covering the end-to-end GNC design and verification pipeline:

1. **LTI Modeling & Minimal Realization:** Canonical forms (CCF/OCF), MIMO parallel interconnections, state-variable filters (LPF/BPF/HPF/Notch), and Ho-Kalman SVD Hankel minimal realization.
2. **Frequency-Domain Analysis & Time Delay:** Exact Nyquist analysis with $e^{-j\omega\tau_m}$ (vs. Padé approximations), $M/N$ circles with cubic spline interpolation, and Nichols chart extraction of $M_r$ and $\omega_{BW}$.
3. **Analytical Lead-Lag Auto-Tuner & Discretization:** Gain/phase-margin lead-lag synthesis, physical infeasibility detection ($k_c = 1$), and multi-method `c2d` discretization (ZOH, FOH, Forward/Backward Euler, Tustin, Pre-warped Tustin).
4. **Hybrid SIL Simulator:** Multi-rate closed-loop simulation integrating continuous plant dynamics via 4th-order Runge-Kutta (RK4) at $1\text{ kHz}$ with a discrete controller $K(z)$ sampled at $T_e = 0.1\text{ s}$ (ZOH).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
