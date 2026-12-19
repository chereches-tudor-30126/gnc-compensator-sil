# gnc-compensator-sil

**Analytical Lead-Lag Synthesis, Frequency-Domain Analyzer & Hybrid Software-in-the-Loop (SIL) Simulator**

[![C++20 CI](https://github.com/chereches-tudor-30126/gnc-compensator-sil/actions/workflows/ci.yml/badge.svg)](https://github.com/chereches-tudor-30126/gnc-compensator-sil/actions/workflows/ci.yml)
![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)
![Eigen3](https://img.shields.io/badge/Eigen-3.4.0-blue)
![GoogleTest](https://img.shields.io/badge/GoogleTest-v1.15.2-green)
![MATLAB Parity](https://img.shields.io/badge/MATLAB%2FSimulink-R2025b%20Verified-orange)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Executive Overview

`gnc-compensator-sil` is a deterministic, allocation-free **C++20 / Eigen3** flight & motion control library and **Software-in-the-Loop (SIL)** simulation framework implementing an end-to-end Guidance, Navigation & Control (GNC) design and Verification & Validation (V&V) pipeline:

1. **LTI Modeling & Minimal Realization:** Canonical state-space forms (CCF/OCF with direct feedthrough $D \neq 0$), $3\times 3$ MIMO parallel interconnections, second-order State-Variable Filters (LPF/BPF/HPF/Notch), Markov sequence extrapolation, and Ho-Kalman SVD minimal realization.
2. **Frequency-Domain Analysis & Transport Delay:** Generalized Nyquist analysis using the exact delay operator $e^{-j\omega\tau_m}$ (contrasted with Padé approximations), $M/N$ circles with $O(N)$ Thomas-algorithm cubic spline interpolation, and Nichols chart extraction of $M_r$ and $\omega_{BW}$.
3. **Analytical Lead-Lag Auto-Tuner & Multi-Method `c2d`:** Gain-margin and phase-margin synthesis, physical infeasibility detection for unity-gain ($k_c = 1$) lead stages, and 6 discretization methods (ZOH, FOH, Forward Euler, Backward Euler, Tustin, Pre-warped Tustin).
4. **Multi-Rate Hybrid SIL Simulator:** Closed-loop `A/D -> K(z) -> ZOH -> G(s)` simulation integrating continuous plant dynamics via 4th-order Runge-Kutta (RK4) at $dt = 1\text{ ms}$ ($1\text{ kHz}$) with a Direct Form II Transposed discrete controller $K(z)$ running at $T_e = 0.1\text{ s}$ ($10\text{ Hz}$), cross-validated against **MATLAB/Simulink R2025b** to `< 5e-10` max error.

---

## System Architecture

```mermaid
flowchart LR
    A["LTI & Hankel Module\n(CCF/OCF, 3x3 MIMO, SVF,\nHo-Kalman SVD)"] --> B["Frequency & Delay Analyzer\n(Exact e^-jw*tau, Pade,\nM/N Spline, Nichols Mr/wBW)"]
    B --> C["Lead-Lag Auto-Tuner & c2d\n(Feasibility Check, kc/T1/T2,\nZOH/FOH/Euler/Tustin/Prewarp)"]
    C --> D["Hybrid SIL Simulator\n(RK4 1 kHz + Direct Form II\nZOH 10 Hz + CSV Export)"]
    D --> E["V&V Parity & Visualization\n(GoogleTest, MATLAB/Simulink,\nPython 300 DPI Plots)"]
```

---

## Repository Structure

```text
gnc-compensator-sil/
├── .github/workflows/ci.yml              # Linux (GCC Release, Clang ASan/UBSan) & Windows MSVC CI
├── CMakeLists.txt                        # C++20 strict build + FetchContent (Eigen 3.4.0, GTest v1.15.2)
├── cpp/
│   ├── include/gnc/
│   │   ├── types.hpp                     # Polynomial (Horner), TransferFunction, DiscreteTF, StateSpace
│   │   ├── state_space.hpp               # CCF/OCF, 3x3 parallel MIMO, SVF factory, 2nd-order metrics
│   │   ├── hankel_reduction.hpp          # Markov extraction, recurrence extrapolation, Ho-Kalman SVD
│   │   ├── nyquist_delay.hpp             # Exact delay Nyquist, Pade [N/N], M/N circles, O(N) CubicSpline
│   │   ├── nichols.hpp                   # Nichols M-contours, M_r peak + singularity, -3 dB w_BW
│   │   ├── lead_lag_tuner.hpp            # Lead-lag synthesis, kc=1 feasibility, 6-method c2d
│   │   └── hybrid_sil.hpp                # Multi-rate RK4 + ZOH + Direct Form II + gain sweep + CSV
│   ├── src/
│   │   └── main_sil_demo.cpp             # `sil_benchmark` CLI executable exporting CSV datasets
│   └── tests/                            # 27 deterministic GoogleTest cases across 7 test files
├── matlab/
│   ├── scripts/
│   │   ├── ref_ts1_validation.m          # TS1 MATLAB Control System Toolbox parity suite
│   │   ├── ref_ts2_discretization.m      # TS2 Nichols & 6-method c2d parity suite
│   │   └── plot_sil_results.m            # MATLAB visualization of C++ SIL CSVs
│   └── simulink/
│       ├── build_and_verify_hybrid_sil.m # Programmatic Simulink builder & numerical parity check
│       └── hybrid_loop_ts2_5.slx         # Simulink R2025b hybrid multi-rate loop model
├── scripts/
│   └── plot_sil_results.py               # Python (matplotlib/numpy) 300 DPI figure generator
└── docs/
    ├── theory_notes.md                   # Mathematical derivations & resolved errata
    └── figures/                          # Exported publication figures
```

---

## Key Benchmark Results & Discretization Trade-offs

Benchmark case: $G(s) = \frac{5}{s(s+1)^2}$, desired crossover $\omega_t = 1.0\text{ rad/s}$, target phase margin $\gamma_k = 45^\circ$, controller sampling $T_e = 0.1\text{ s}$ ($10\text{ Hz}$), continuous RK4 step $dt = 0.001\text{ s}$ ($1\text{ kHz}$).

Synthesized compensator:
$$K(s) = 0.1657 \frac{2.4142 s + 1}{0.4142 s + 1}, \qquad \phi_m = 45^\circ, \; \omega_m = 1.0\text{ rad/s}$$

| Method | $\omega_{gc}$ `[rad/s]` | Phase Margin `[deg]` | $\omega_{-\pi}$ `[rad/s]` | Critical Gain $k_{cr}$ | Overshoot `[%]` | $T_{s,2\%}$ `[s]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Continuous** | `1.0000` | `45.0000` | `2.0582` | `3.3727` | `20.70` | `8.317` |
| **ZOH** | `1.0679` | `39.8653` | `1.9143` | `2.6481` | `25.56` | `10.726` |
| **FOH** | `1.0001` | `42.0458` | `1.8835` | `2.8189` | `24.22` | `10.886` |
| **Forward Euler** | `0.9994` | `44.2306` | `1.9804` | `3.0291` | `21.94` | `8.369` |
| **Backward Euler** | `0.9995` | `40.1775` | `1.8083` | `2.6645` | `26.17` | `11.249` |
| **Tustin** | `1.0001` | `42.1271` | `1.8869` | `2.8261` | `24.14` | `10.868` |
| **Pre-warped ($\omega_p = 1$)** | `0.9997` | `42.1546` | `1.8873` | `2.8285` | `24.11` | `10.865` |
| **Pre-warped ($\omega_p = 10$)** | `0.9522` | `44.8120` | `1.9247` | `3.0962` | `21.98` | `8.735` |
| **Pre-warped ($\omega_p = 20$)** | `0.7894` | `50.0600` | `2.0513` | `4.4042` | `17.83` | `7.730` |

### Visual Analysis

#### 1. Exact Transport Delay vs. Padé Approximations ($\tau_m = 2.5\text{ s}$)
![Nyquist Delay vs Pade](docs/figures/nyquist_delay_vs_pade.png)

#### 2. Open-Loop Discrete Nyquist Near $(-1, 0j)$ ($T_e = 0.1\text{ s}$)
![Nyquist C2D Comparison](docs/figures/nyquist_c2d_comparison.png)

#### 3. Multi-Rate Hybrid SIL Closed-Loop Step Response
![Hybrid SIL Step Response](docs/figures/sil_step_response.png)

---

## Key Engineering Insights

1. **Rational Padé Failure Under Large Delays:** At $\tau_m = 2.5\text{ s}$, rational $[1/1]$ and $[2/2]$ Padé approximations saturate at finite asymptotic phase angles ($-180^\circ$ and $-360^\circ$ for the delay term alone), whereas the true delay $e^{-j\omega\tau_m}$ accumulates unbounded linear phase lag $-\omega\tau_m$. Evaluating $G(j\omega)e^{-j\omega\tau_m}$ directly with decoupled rational phase unwrapping eliminates phase-crossover errors.
2. **Physical Infeasibility of Unity-Gain ($k_c = 1$) Lead Compensation:** On $G(s) = \frac{5}{s(s+1)^2}$ with $\gamma_k = 45^\circ$, imposing $|K(j\omega_t)G(j\omega_t)| = 1$ at $k_c = 1$ forces $\omega_t$ into the attenuation region $|G| < 1$ where the plant's phase lag already exceeds $-202^\circ$. No single lead cell can supply sufficient phase boost without attenuating gain ($k_c = 0.1657 < 1$).
3. **ZOH Phase Loss & Pre-Warping Trade-off:** Discretizing the actuator path via ZOH at $T_e = 0.1\text{ s}$ introduces $2.8648^\circ$ ($\approx \omega_{gc} T_e / 2$) phase lag at $\omega_{gc} = 1\text{ rad/s}$, shrinking phase margin from $45^\circ$ to $39.87^\circ$ and reducing $k_{cr}$ from $3.3727$ to $2.6481$. Pre-warping Tustin at higher frequencies ($\omega_p = 10, 20\text{ rad/s}$) recovers and increases phase margin ($44.8^\circ, 50.1^\circ$) by trading off crossover bandwidth ($\omega_{gc} = 0.95, 0.79\text{ rad/s}$).

---

## Validation Matrix (C++20 vs. MATLAB / Simulink R2025b)

| Suite | Benchmark / Reference | Validated Result | Error / Tolerance |
| :--- | :--- | :--- | :--- |
| `test_state_space` | $3\times 3$ Parallel MIMO & SVF ($159.15\text{ Hz}$) | Matrix parity + LPF/BPF/HPF $= 0\text{ dB}$, Notch $< -100\text{ dB}$ | $< 10^{-10}$ (MATLAB: $6.94\times 10^{-18}$) |
| `test_hankel` | Markov recurrence & RC $3 \to 2$ SVD | $\gamma_5=171 \dots \gamma_{10}=-174763$; order $3 \to 2$ | $< 10^{-9}$ / $< 10^{-10}$ |
| `test_nyquist_delay` | Exact delay $G(s)=\frac{2}{s^2+s+1}$ | $\tau_m=1 \Rightarrow \omega_{cr}=1.208, k_{cr}=0.646$; $\tau_m^*=0.567\text{ s}$ | $< 10^{-3}$ |
| `test_nichols` | Critical singularity, $M_r$, $\omega_{BW}$ | $M_r \to \infty$, $M_r = 1.94\text{ dB}$, $\omega_{BW} = 4.81\text{ rad/s}$ | $< 10^{-2}$ |
| `test_lead_lag` | $m_k = 0.5$, infeasibility, 6-method `c2d` | $T_1=2.07\text{ s}, T_2=0.10\text{ s}$; $k_c=0.1657, T_1=2.4142, T_2=0.4142$ | $< 10^{-10}$ vs state-space `c2d` |
| `test_hybrid_sil` | Multi-rate RK4 + ZOH vs Simulink `ode4` | ZOH phase loss $= 2.8648^\circ$; all 8 variants converge | **Simulink max error $= 4.996 \times 10^{-10}$** |

---

## Quickstart: Build, Test & Benchmark

### Prerequisites
- CMake $\ge 3.20$
- C++20 compiler: GCC 11+, Clang 14+, or MSVC 2022 (`v19.44+`)
- Git (used by CMake `FetchContent` for `Eigen 3.4.0` and `GoogleTest v1.15.2`)
- Optional: Python 3 (`matplotlib`, `numpy`) and MATLAB/Simulink R2025b for plots and parity scripts

### Build & Run Tests (Linux / macOS)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGNC_WARNINGS_AS_ERRORS=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Build & Run Tests (Windows MSVC + Ninja / VS2022)

```powershell
cmake -B build -G "Visual Studio 17 2022" -A x64 -DGNC_WARNINGS_AS_ERRORS=ON
cmake --build build --config Release -j
ctest --test-dir build -C Release --output-on-failure
```

### Run SIL Benchmark & Regenerate Figures

```bash
./build/sil_benchmark --out-dir build/sil_out
python scripts/plot_sil_results.py --csv-dir build/sil_out --out-dir docs/figures
```

### Run MATLAB & Simulink Parity Verification

```matlab
run('matlab/scripts/ref_ts1_validation.m');
run('matlab/scripts/ref_ts2_discretization.m');
addpath('matlab/simulink');
build_and_verify_hybrid_sil('build/sil_out/sil_step_comparison.csv');
```

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
