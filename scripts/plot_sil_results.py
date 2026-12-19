"""Generate portfolio-grade Nyquist and Hybrid SIL figures from C++ benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_csv_columns(path: Path) -> Dict[str, np.ndarray]:
    """Loads a headered CSV file into a dictionary of float64 NumPy arrays."""
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        cols: Dict[str, List[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(float(row[name]))
    return {name: np.asarray(vals, dtype=np.float64) for name, vals in cols.items()}


def configure_style() -> None:
    """Applies clean engineering plot defaults."""
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def plot_nyquist_delay_vs_pade(data: Dict[str, np.ndarray], out_path: Path) -> None:
    """Plots exact e^{-j*w*tau_m} vs Pade [1/1] and [2/2] at tau_m = 2.5 s."""
    fig, (ax_nyq, ax_ph) = plt.subplots(1, 2, figsize=(12.0, 4.8))

    # Left panel: Nyquist plane
    ax_nyq.plot(data["exact_re"], data["exact_im"], color="#1f77b4", lw=2.0, label="Exact $e^{-j\\omega\\tau_m}$")
    ax_nyq.plot(data["pade1_re"], data["pade1_im"], color="#d62728", ls="--", lw=1.6, label="Padé [1/1]")
    ax_nyq.plot(data["pade2_re"], data["pade2_im"], color="#2ca02c", ls="-.", lw=1.6, label="Padé [2/2]")
    ax_nyq.scatter([-1.0], [0.0], color="black", marker="x", s=70, zorder=5, label="Critical Point (-1, 0j)")
    theta = np.linspace(0.0, 2.0 * np.pi, 300)
    ax_nyq.plot(np.cos(theta), np.sin(theta), color="gray", ls=":", lw=1.0, alpha=0.7)
    ax_nyq.set_xlim(-2.2, 2.3)
    ax_nyq.set_ylim(-2.2, 1.5)
    ax_nyq.set_aspect("equal", adjustable="box")
    ax_nyq.set_xlabel(r"$\mathrm{Re}\{H(j\omega)\}$")
    ax_nyq.set_ylabel(r"$\mathrm{Im}\{H(j\omega)\}$")
    ax_nyq.set_title(r"Nyquist Hodograph ($\tau_m = 2.5\ \mathrm{s}$)")
    ax_nyq.legend(loc="lower right")

    # Right panel: Unwrapped phase comparison
    w = data["omega"]
    ax_ph.semilogx(w, data["exact_phase_deg"], color="#1f77b4", lw=2.0, label="Exact $e^{-j\\omega\\tau_m}$")
    ax_ph.semilogx(w, data["pade1_phase_deg"], color="#d62728", ls="--", lw=1.6, label="Padé [1/1] (saturates)")
    ax_ph.semilogx(w, data["pade2_phase_deg"], color="#2ca02c", ls="-.", lw=1.6, label="Padé [2/2] (saturates)")
    ax_ph.axhline(-180.0, color="black", ls=":", lw=1.0, label=r"$-180^\circ$ stability line")
    ax_ph.set_ylim(-1000.0, 30.0)
    ax_ph.set_xlabel(r"Angular Frequency $\omega\ [\mathrm{rad/s}]$")
    ax_ph.set_ylabel("Unwrapped Phase [deg]")
    ax_ph.set_title("Phase Saturation Failure of Rational Padé Approximations")
    ax_ph.legend(loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_nyquist_c2d_comparison(data: Dict[str, np.ndarray], out_path: Path) -> None:
    """Plots open-loop Nyquist curves for Continuous vs 6 c2d discretization methods."""
    fig, ax = plt.subplots(figsize=(7.5, 6.0))

    ax.plot(data["cont_re"], data["cont_im"], color="black", lw=2.2, ls="--", label="Continuous L(s)")
    ax.plot(data["zoh_re"], data["zoh_im"], color="#d62728", lw=1.7, label="ZOH")
    ax.plot(data["foh_re"], data["foh_im"], color="#1f77b4", lw=1.7, label="FOH")
    ax.plot(data["ef_re"], data["ef_im"], color="#ff7f0e", lw=1.4, ls=":", label="Forward Euler")
    ax.plot(data["eb_re"], data["eb_im"], color="#8c564b", lw=1.4, ls="-.", label="Backward Euler")
    ax.plot(data["tustin_re"], data["tustin_im"], color="#2ca02c", lw=1.7, label="Tustin")
    ax.plot(data["prewarp10_re"], data["prewarp10_im"], color="#9467bd", lw=1.7, label=r"Pre-warped Tustin ($\omega_p=10$)")

    theta = np.linspace(0.0, 2.0 * np.pi, 300)
    ax.plot(np.cos(theta), np.sin(theta), color="gray", ls=":", lw=1.0, alpha=0.7, label="Unit Circle |L|=1")
    ax.scatter([-1.0], [0.0], color="red", marker="x", s=80, zorder=6, label="Critical Point (-1, 0j)")

    ax.set_xlim(-1.6, 0.4)
    ax.set_ylim(-1.6, 0.3)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\mathrm{Re}\{L(e^{j\omega T_e})\}$")
    ax.set_ylabel(r"$\mathrm{Im}\{L(e^{j\omega T_e})\}$")
    ax.set_title(r"Discrete Loop Nyquist Comparison ($T_e = 0.1\ \mathrm{s}$) Near $(-1, 0j)$")
    ax.legend(loc="lower right", ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sil_step_response(data: Dict[str, np.ndarray], out_path: Path) -> None:
    """Plots Hybrid SIL closed-loop step responses across continuous and discrete controllers."""
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    t = data["t"]

    ax.plot(t, data["r"], color="gray", ls=":", lw=1.1, label="Reference r(t) = 1")
    ax.plot(t, data["y_cont"], color="black", ls="--", lw=2.2, label="Continuous Reference")
    ax.plot(t, data["y_zoh"], color="#d62728", lw=1.6, label="ZOH")
    ax.plot(t, data["y_foh"], color="#1f77b4", lw=1.6, label="FOH")
    ax.plot(t, data["y_ef"], color="#ff7f0e", lw=1.3, alpha=0.85, label="Forward Euler")
    ax.plot(t, data["y_eb"], color="#8c564b", lw=1.3, alpha=0.85, label="Backward Euler")
    ax.plot(t, data["y_tustin"], color="#2ca02c", lw=1.6, label="Tustin")
    ax.plot(t, data["y_tustin_w10"], color="#9467bd", lw=1.6, label=r"Tustin Prewarp ($\omega_p=10$)")
    ax.plot(t, data["y_tustin_w20"], color="#17becf", lw=1.6, label=r"Tustin Prewarp ($\omega_p=20$)")

    ax.set_xlim(0.0, 15.0)
    ax.set_ylim(0.0, 1.35)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Closed-Loop Output y(t)")
    ax.set_title(r"Hybrid Multi-Rate SIL Step Response ($dt = 1\ \mathrm{ms}$ RK4, $T_e = 0.1\ \mathrm{s}$ ZOH)")
    ax.legend(loc="lower right", ncol=2)

    # Zoomed inset around overshoot peak (t in [1.5, 6.0])
    ax_ins = ax.inset_axes([0.48, 0.42, 0.47, 0.44])
    mask = (t >= 1.5) & (t <= 6.0)
    ax_ins.plot(t[mask], data["y_cont"][mask], color="black", ls="--", lw=1.8)
    ax_ins.plot(t[mask], data["y_zoh"][mask], color="#d62728", lw=1.4)
    ax_ins.plot(t[mask], data["y_foh"][mask], color="#1f77b4", lw=1.4)
    ax_ins.plot(t[mask], data["y_tustin"][mask], color="#2ca02c", lw=1.4)
    ax_ins.plot(t[mask], data["y_tustin_w10"][mask], color="#9467bd", lw=1.4)
    ax_ins.plot(t[mask], data["y_tustin_w20"][mask], color="#17becf", lw=1.4)
    ax_ins.axhline(1.0, color="gray", ls=":", lw=0.9)
    ax_ins.set_title("Peak Overshoot Zoom", fontsize=8.5)
    ax_ins.tick_params(labelsize=7.5)
    ax.indicate_inset_zoom(ax_ins, edgecolor="gray", alpha=0.6)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot gnc-compensator-sil CSV outputs.")
    parser.add_argument("--csv-dir", type=Path, default=Path("build/sil_out"), help="Directory containing C++ CSV exports")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"), help="Output directory for PNG figures")
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    nyq_delay = load_csv_columns(args.csv_dir / "nyquist_delay_pade.csv")
    nyq_c2d = load_csv_columns(args.csv_dir / "c2d_nyquist_comparison.csv")
    sil_step = load_csv_columns(args.csv_dir / "sil_step_comparison.csv")

    p1 = args.out_dir / "nyquist_delay_vs_pade.png"
    p2 = args.out_dir / "nyquist_c2d_comparison.png"
    p3 = args.out_dir / "sil_step_response.png"

    plot_nyquist_delay_vs_pade(nyq_delay, p1)
    plot_nyquist_c2d_comparison(nyq_c2d, p2)
    plot_sil_step_response(sil_step, p3)

    print(f"Generated figures:\n  - {p1}\n  - {p2}\n  - {p3}")


if __name__ == "__main__":
    main()
