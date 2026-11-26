"""Plot a high-resolution top-down view (PNG) of the final 18-tooth 3D confocal X-cut 72-deg TFLN grating coupler."""

import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, Patch
from matplotlib.lines import Line2D

import config as cfg
import step3_3d_verify as s3


def _draw_solids(ax, solids):
    """Draw 30-deg slanted sidewall footprints (y=0.2 um) and top ridges (y=0.4 um) in (x, z)."""
    for solid in solids:
        v_um = np.asarray(solid["vertices_m"], dtype=float) * 1e6
        n = len(v_um) // 2
        floor_xz = v_um[:n][:, [0, 2]]
        top_xz = v_um[n:][:, [0, 2]]

        ax.add_patch(Polygon(
            floor_xz, closed=True, facecolor="#6baed6", edgecolor="#2171b5", linewidth=0.45, zorder=2
        ))
        ax.add_patch(Polygon(
            top_xz, closed=True, facecolor="#08519c", edgecolor="#08306b", linewidth=0.45, zorder=3
        ))


def main():
    s1 = json.loads((cfg.DATA_DIR / "step1_physics_check.json").read_text(encoding="utf-8"))
    s3_res = json.loads((cfg.DATA_DIR / "3d_final_results.json").read_text(encoding="utf-8"))
    s2_des = json.loads((cfg.DATA_DIR / "2d_optimized_design.json").read_text(encoding="utf-8"))
    s3_chk = json.loads((cfg.DATA_DIR / "step3_checks.json").read_text(encoding="utf-8"))

    des = s3_res["final_design"]
    teeth_um = np.asarray(des["teeth_um"], dtype=float)
    gaps_um = np.asarray(des["gaps_um"], dtype=float)
    r0_um = float(des["r0_um"])
    half_angle_deg = float(des["half_angle_deg"])
    n_eff_avg = float(des["n_eff_avg"])
    theta_2d = float(s2_des["final_1038nm"]["theta_opt_deg"])

    n400_o = float(s1["check_1b_slab_modes"]["slab_modes"]["400nm"]["90deg"]["neff"])
    n400_e = float(s1["check_1b_slab_modes"]["slab_modes"]["400nm"]["0deg"]["neff"])
    n200_o = float(s1["check_1b_slab_modes"]["slab_modes"]["200nm"]["90deg"]["neff"])
    n200_e = float(s1["check_1b_slab_modes"]["slab_modes"]["200nm"]["0deg"]["neff"])
    navg_o = 0.5 * (n400_o + n200_o)
    navg_e = 0.5 * (n400_e + n200_e)

    c3f = s3_chk["check_3f_2d_vs_3d_and_tolerance"]
    c3a = s3_chk["check_3a_topology_and_cad"]
    c3b = s3_chk["check_3b_input_mode_purity"]
    xf_um = float(c3f["x_f_opt_um"])
    zf_um = float(c3f["z_f_walkoff_um"])
    eta_3d = float(c3f["eta_3d_1038"])
    theta_3d = float(c3f["theta_3d_deg"])

    solids, ginfo = s3.build_3d_solids(
        teeth_um, gaps_um, r0_um, half_angle_deg, theta_2d, n_eff_avg,
        x_min_struct_um=-3.0, n_seg=48,
        n400_o=n400_o, n400_e=n400_e, navg_o=navg_o, navg_e=navg_e
    )

    fig, (ax_full, ax_zoom) = plt.subplots(
        1, 2, figsize=(15.0, 6.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.patch.set_facecolor("white")

    ax_full.set_facecolor("#eef4fb")
    _draw_solids(ax_full, solids)

    phi_rad = math.radians(half_angle_deg)
    r_ray = ginfo["last_tooth_end_x0_um"] + 0.6
    for sgn in (-1.0, 1.0):
        ax_full.plot(
            [0.0, r_ray * math.cos(phi_rad)],
            [0.0, sgn * r_ray * math.sin(phi_rad)],
            color="#636363", ls=":", lw=0.9, zorder=4,
        )

    fiber_circ = Circle(
        (xf_um, zf_um),
        radius=cfg.FIBER_WAIST_W0_M * 1e6,
        fill=False, edgecolor="#d62728", linestyle="--", linewidth=1.8, zorder=5,
    )
    ax_full.add_patch(fiber_circ)
    ax_full.plot(xf_um, zf_um, marker="*", color="#d62728", markersize=11, zorder=6)

    ax_full.annotate(
        "Input Rib WG\n750 nm top / 981 nm bot\n(TE₀, n_eff = %.3f)" % float(c3b["neff"]),
        xy=(-1.4, 0.35), xytext=(-2.4, 4.5), fontsize=8.8, ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9ecae1", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.1), zorder=7,
    )
    ax_full.annotate(
        "Fiber 1/e² Waist (w₀ = 3.3 µm)\nCenter: (x=%.2f, z=%.2f) µm\nθ = %+.2f° (Forward), η₃D = %.2f%%"
        % (xf_um, zf_um, theta_3d, eta_3d * 100.0),
        xy=(min(xf_um + 1.5, float(ginfo["last_tooth_end_x0_um"]) - 0.5), zf_um + 2.6),
        xytext=(max(5.5, xf_um - 2.0), 5.6),
        fontsize=8.8, ha="left", color="#a50f15",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fc9272", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), zorder=7,
    )
    ax_full.text(
        11.0, -7.2,
        "%d Confocal Elliptical Teeth (SiO₂ BOX = %.2f µm, No Au Mirror)\nR₀ = %.2f µm, Half-Angle = ±%.1f°"
        % (len(teeth_um), float(s2_des["box_um"]), r0_um, half_angle_deg),
        fontsize=8.6, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9ecae1", alpha=0.94), zorder=7,
    )

    cx, cy = -0.3, -6.0
    len_a = 1.65
    th_y = math.radians(-72.0)
    th_z = math.radians(18.0)
    ax_full.annotate("", xy=(cx + len_a * math.cos(th_y), cy + len_a * math.sin(th_y)), xytext=(cx, cy),
                     arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.6), zorder=7)
    ax_full.annotate("", xy=(cx + len_a * math.cos(th_z), cy + len_a * math.sin(th_z)), xytext=(cx, cy),
                     arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.6), zorder=7)
    ax_full.text(cx + 1.15 * len_a * math.cos(th_y) - 0.2, cy + 1.15 * len_a * math.sin(th_y) - 0.35,
                 "Crystal Y (72°)", fontsize=7.8, color="#2ca02c", fontweight="bold", zorder=7)
    ax_full.text(cx + 1.05 * len_a * math.cos(th_z) + 0.1, cy + 1.05 * len_a * math.sin(th_z) + 0.05,
                 "Crystal Z (18°)", fontsize=7.8, color="#9467bd", fontweight="bold", zorder=7)
    ax_full.text(cx, cy + 1.25, "X-cut Crystal Axes", fontsize=8.0, fontweight="bold", color="#333333", ha="center", zorder=7)

    x_max_full = max(21.0, float(ginfo["last_tooth_end_x0_um"]) + 2.0, xf_um + 4.5)
    ax_full.set_xlim(-3.0, x_max_full)
    ax_full.set_ylim(-9.0, 9.0)
    ax_full.set_aspect("equal", adjustable="box")
    ax_full.set_xlabel("Propagation x (µm)", fontsize=10.5)
    ax_full.set_ylabel("Lateral z (µm)", fontsize=10.5)
    ax_full.set_title("Top-Down Layout (18-Tooth X-cut 72° TFLN Confocal GC)", fontsize=11.5, fontweight="bold")
    ax_full.grid(True, color="#d0dce8", linestyle="-", linewidth=0.5, zorder=1)

    ax_zoom.set_facecolor("#eef4fb")
    _draw_solids(ax_zoom, solids)
    t_min_nm = float(np.min(teeth_um) * 1e3)
    t_max_nm = float(np.max(teeth_um) * 1e3)
    g_min_nm = float(np.min(gaps_um) * 1e3)
    g_max_nm = float(np.max(gaps_um) * 1e3)
    ax_zoom.text(
        r0_um - 0.15, -1.62,
        "Tooth top: %.0f–%.0f nm  |  30° sidewall = 115.5 nm/side\n"
        "Top gap: %.0f–%.0f nm (apodized)  |  Min floor gap = %.1f nm"
        % (t_min_nm, t_max_nm, g_min_nm, g_max_nm, float(c3a["min_floor_gap_center_nm"])),
        fontsize=8.3, ha="left",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#9ecae1", alpha=0.95), zorder=7,
    )
    ax_zoom.set_xlim(r0_um - 0.3, r0_um + 4.2)
    ax_zoom.set_ylim(-1.85, 1.85)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xlabel("Propagation x (µm)", fontsize=10.5)
    ax_zoom.set_ylabel("Lateral z (µm)", fontsize=10.5)
    ax_zoom.set_title("Zoomed Detail: Taper & First Confocal Teeth", fontsize=11.5, fontweight="bold")
    ax_zoom.grid(True, color="#d0dce8", linestyle="-", linewidth=0.5, zorder=1)

    legend_items = [
        Patch(facecolor="#eef4fb", edgecolor="#b0c4de", label="200 nm Residual LN Slab (y = 0–200 nm)"),
        Patch(facecolor="#6baed6", edgecolor="#2171b5", label="30° Sidewall Foot (y = 200 nm)"),
        Patch(facecolor="#08519c", edgecolor="#08306b", label="400 nm LN Ridge Top (y = 400 nm)"),
        Line2D([0], [0], color="#d62728", ls="--", lw=1.8, marker="*", ms=9, label="Fiber Mode Waist (w₀ = 3.3 µm)"),
    ]
    fig.legend(
        handles=legend_items, loc="lower center", ncol=4, frameon=True,
        facecolor="white", edgecolor="#cccccc", fontsize=9.2, bbox_to_anchor=(0.5, 0.01),
    )

    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.96])
    out_png = cfg.FIGURES_DIR / "gc3d_top_view.png"
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print("Saved top-down view:", out_png)


if __name__ == "__main__":
    main()
