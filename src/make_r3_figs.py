#!/usr/bin/env python3
"""Generate publication-grade PDF figures for Section 7 from cyl_3d_results_r3.json."""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
        "mathtext.fontset": "cm",
    })


def make_cutoff_figure(data, out_path):
    """Plot IC-HF3 (M_s = 48) scaling across below-Lambda, above-Lambda, and above-Lambda_bal."""
    hf3 = data["exp2_high_freq_cutoff"]["IC_HF3_snapshot"]
    slopes = data["exp2_high_freq_cutoff"]["IC_HF3_slopes"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True)
    panels = [
        (axes[0], "kz0", r"$k_z = 0$ (no Donnell floor)", -1.0, r"$h^{-1}$",
         slopes["kz0_f0_I_comm"], slopes["kz0_f0_I_res_Lam"], slopes["kz0_f1_Lbal_I_res"]),
        (axes[1], "kz1", r"$k_z = 1$ (Airy-peak floor)", -0.5, r"$h^{-1/2}$",
         slopes["kz1_f0_I_comm"], slopes["kz1_f0_I_res_Lam"], slopes["kz1_f1_Lbal_I_res"]),
    ]

    for ax, key, title, ref_comm_exp, ref_comm_lbl, s_comm, s_res, s_bal in panels:
        rows = hf3[key]
        h = np.array([r["h"] for r in rows], dtype=float)
        ic_f0 = np.array([r["f0"]["I_comm_over_E"] for r in rows], dtype=float)
        ir_f0 = np.array([r["f0"]["I_res_Lam_over_E"] for r in rows], dtype=float)
        ir_f1 = np.array([r["f1"]["I_res_Lam_over_E"] for r in rows], dtype=float)
        ir_bal = np.array([r["f1_above_Lbal"]["I_res_Lbal_over_E"] for r in rows], dtype=float)

        ax.loglog(h, ic_f0, "o-", color="#c0392b", lw=1.6, ms=5,
                  label=rf"Raw $|\mathcal{{I}}_{{\mathrm{{comm}}}}|/E$ ($f_0$, {s_comm:+.3f})")
        ax.loglog(h, ir_f1, "s-", color="#e67e22", lw=1.5, ms=4.8,
                  label=r"$|\mathcal{I}_{\mathrm{res}}(\Lambda)|/E$ ($f_1$, $O(1)$)")
        ax.loglog(h, ir_bal, "^-", color="#2980b9", lw=1.6, ms=5.2,
                  label=rf"$|\mathcal{{I}}_{{\mathrm{{res}}}}(\Lambda_{{\mathrm{{bal}}}})|/E$ ({s_bal:+.3f})")
        ax.loglog(h, ir_f0, "D-", color="#1e8449", lw=1.6, ms=4.6,
                  label=rf"$|\mathcal{{I}}_{{\mathrm{{res}}}}(\Lambda)|/E$ ($f_0$, {s_res:+.3f})")

        h_ref = np.array([h.min() * 0.85, h.max() * 1.15])
        ax.loglog(h_ref, ic_f0[0] * (h_ref / h[0]) ** ref_comm_exp * 1.30,
                  "--", color="#c0392b", alpha=0.55, lw=1.0, label=rf"Ref. {ref_comm_lbl}")
        ax.loglog(h_ref, ir_bal[0] * (h_ref / h[0]) ** (1.0 / 3.0) * 0.70,
                  "-.", color="#2980b9", alpha=0.6, lw=1.0, label=r"Ref. $h^{1/3}$")
        ax.loglog(h_ref, ir_f0[0] * (h_ref / h[0]) ** 1.0 * 0.62,
                  ":", color="#1e8449", alpha=0.8, lw=1.2, label=r"Ref. $h^{1}$")

        ax.set_title(title, pad=6)
        ax.set_xlabel(r"Thickness parameter $h$")
        ax.invert_xaxis()
        ax.set_xticks(h)
        ax.set_xticklabels([f"{val:.3g}" for val in h])
        ax.minorticks_off()
        ax.set_ylim(3e-4, 1.8e2)
        ax.legend(loc="upper left",
                  bbox_to_anchor=(0.0, -0.18), frameon=True, framealpha=0.95,
                  edgecolor="#cccccc", ncol=2, fontsize=7.6)

    axes[0].set_ylabel(r"Normalized commutator / residual ($/E$)")
    fig.suptitle(
        "3D Legendre $P_0$\u2013$P_3$ High-Frequency Cutoff Regimes (IC-HF3, $M_s = 48$)",
        y=0.99, fontsize=10.5
    )
    fig.subplots_adjust(wspace=0.10, bottom=0.33, top=0.88)
    fig.savefig(out_path)
    plt.close(fig)


def make_rankjump_figure(data, out_path):
    """Plot exp3a 9.171 h^{-3/2} rank-jump blow-up against exp2 uniform stability."""
    exp3a = data["exp3a_flat_to_curved_3d"]
    h3a = np.array([r["h"] for r in exp3a["rows"]], dtype=float)
    E3a = np.array([r["maxE_over_E0"] for r in exp3a["rows"]], dtype=float)
    scaled3a = np.array([r["h_3_2_scaled"] for r in exp3a["rows"]], dtype=float)
    slope3a = exp3a["log_slope"]

    exp2 = data["exp2_dynamics"]["cases"]
    h2 = np.array([r["h"] for r in exp2["a_low_circ_kz1"]], dtype=float)
    E_low = np.array([r["max_E_over_E0"] for r in exp2["a_low_circ_kz1"]], dtype=float)
    E_hyb = np.array([r["max_E_over_E0"] for r in exp2["c_hybrid_circ_kz1"]], dtype=float)
    E_var_hyb = np.array([r["max_E_over_E0"] for r in data["exp2_variable_kap0"]["hybrid_kz1"]], dtype=float)

    hf2 = data["exp2_high_freq_cutoff"]["IC_HF2_dynamic"]
    h_hf2 = np.array([r["h"] for r in hf2], dtype=float)
    E_hf2 = np.array([r["max_E_over_E0"] for r in hf2], dtype=float)

    exp3 = data["exp3_inflection"]["rows"]
    h3 = np.array([r["h"] for r in exp3], dtype=float)
    E_inf0 = np.array([r["from_t0_maxE_over_E0"] for r in exp3], dtype=float)

    fig = plt.figure(figsize=(9.4, 4.1))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], wspace=0.28, hspace=0.40)

    ax_main = fig.add_subplot(gs[:, 0])
    ax_pref = fig.add_subplot(gs[0, 1])
    ax_zoom = fig.add_subplot(gs[1, 1])

    # Panel (a): Log-log comparison of exp3a blow-up vs constant-rank stability
    ax_main.loglog(h3a, E3a, "o-", color="#c0392b", lw=1.8, ms=5.5,
                   label=rf"exp3a ($\kappa(t)=t$, slope ${slope3a:.3f}$)")
    h_ref = np.array([0.0045, 0.11])
    ax_main.loglog(h_ref, 9.1705 * h_ref ** (-1.5), "--", color="#7f1d1d", lw=1.1,
                   label=r"Asymptote $9.171\,h^{-3/2}$")
    ax_main.loglog(h3, E_inf0, "^-", color="#8e44ad", lw=1.3, ms=4.5,
                   label=r"exp3 transverse inflection ($t=0$)")
    ax_main.loglog(h2, E_hyb, "s-", color="#2980b9", lw=1.4, ms=4.5,
                   label=r"exp2 hybrid Airy ($\kappa_0=1$)")
    ax_main.loglog(h2, E_low, "D-", color="#1e8449", lw=1.3, ms=4.2,
                   label=r"exp2 low bending ($\kappa_0=1$)")
    ax_main.loglog(h_hf2, E_hf2, "v-", color="#16a085", lw=1.3, ms=4.5,
                   label=r"IC-HF2 dynamic ($M_s=32$)")

    ax_main.invert_xaxis()
    ax_main.set_xticks(h3a)
    ax_main.set_xticklabels([f"{val:.3g}" for val in h3a])
    ax_main.minorticks_off()
    ax_main.set_ylim(0.7, 6e4)
    ax_main.set_xlabel(r"Thickness parameter $h$")
    ax_main.set_ylabel(r"$\max_t\, E(t)/E(0)$")
    ax_main.set_title(r"(a) Rank-jump blow-up vs. constant-rank $O(1)$ stability", pad=6)
    ax_main.legend(loc="center left", bbox_to_anchor=(0.02, 0.28), frameon=True,
                   framealpha=0.94, edgecolor="#cccccc")

    # Panel (b) top: h^{3/2} prefactor convergence to 9.171
    ax_pref.semilogx(h3a, scaled3a, "o-", color="#c0392b", lw=1.6, ms=5.0,
                     label=r"$h^{3/2}\max_t E(t)/E(0)$")
    ax_pref.axhline(9.1705, ls="--", color="#555555", lw=1.0, label=r"Limit $9.171$")
    ax_pref.invert_xaxis()
    ax_pref.set_xticks(h3a)
    ax_pref.set_xticklabels([f"{val:.3g}" for val in h3a])
    ax_pref.minorticks_off()
    ax_pref.set_ylim(9.05, 10.08)
    ax_pref.set_ylabel(r"$h^{3/2}\max_t E/E_0$")
    ax_pref.set_title(r"(b) exp3a asymptotic prefactor", pad=4)
    ax_pref.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#cccccc")

    # Panel (c) bottom: Zoom on uniformly bounded constant-rank runs
    ax_zoom.semilogx(h2, E_low, "D-", color="#1e8449", lw=1.4, ms=4.2, label=r"$\kappa_0=1$ low")
    ax_zoom.semilogx(h2, E_hyb, "s-", color="#2980b9", lw=1.4, ms=4.2, label=r"$\kappa_0=1$ hybrid")
    ax_zoom.semilogx(h2, E_var_hyb, "o--", color="#d35400", lw=1.2, ms=3.8, label=r"$\kappa_0(s)$ hybrid")
    ax_zoom.semilogx(h_hf2, E_hf2, "v-", color="#16a085", lw=1.4, ms=4.5, label=r"IC-HF2 ($M_s=32$)")
    ax_zoom.invert_xaxis()
    ax_zoom.set_xticks(h2)
    ax_zoom.set_xticklabels([f"{val:.3g}" for val in h2])
    ax_zoom.minorticks_off()
    ax_zoom.set_ylim(0.98, 1.38)
    ax_zoom.set_xlabel(r"Thickness parameter $h$")
    ax_zoom.set_ylabel(r"$\max_t\, E/E_0$")
    ax_zoom.set_title(r"(c) Zoom on constant-rank dynamics", pad=4)
    ax_zoom.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#cccccc", ncol=2, fontsize=7.3)

    fig.savefig(out_path)
    plt.close(fig)


def main():
    configure_style()
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    json_path = repo_root / "results" / "cyl_3d_results_r3.json"
    figs_dir = repo_root / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cutoff_out = figs_dir / "fig_r3_cutoff.pdf"
    rankjump_out = figs_dir / "fig_r3_rankjump.pdf"
    make_cutoff_figure(data, cutoff_out)
    make_rankjump_figure(data, rankjump_out)
    print(f"Generated {cutoff_out}")
    print(f"Generated {rankjump_out}")


if __name__ == "__main__":
    main()
