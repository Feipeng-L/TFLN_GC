"""Step 2: 18-tooth 2D FDTD Si-substrate (no Au mirror) sweep, smooth apodized seed optimization, and full 2D checks."""

import argparse
import csv
import json
import time
from typing import Tuple
import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import lumerical_utils as lu

N_TEETH_2D = cfg.N_TEETH  # 18 teeth, 17 trenches
ANCHOR_TOOTH0_UM = 0.350


def params_from_smooth(vec: np.ndarray, n_teeth: int = N_TEETH_2D) -> Tuple[np.ndarray, np.ndarray]:
    """Map smooth parameters [pitch0, c1, c2, g_start, g_end, gamma] -> (teeth_um, gaps_um) with anchored tooth[0]."""
    pitch0, c1, c2, g_start, g_end, gamma = [float(x) for x in vec[:6]]
    u_g = np.linspace(0.0, 1.0, n_teeth - 1)
    gaps = g_start + (g_end - g_start) * (u_g ** gamma)
    gaps = np.clip(gaps, cfg.SAFE_MIN_GAP_TOP_UM, cfg.MAX_GAP_TOP_UM)

    u_p = np.linspace(0.0, 1.0, n_teeth)
    pitches = pitch0 + c1 * u_p + c2 * (u_p ** 2)
    teeth = np.empty(n_teeth, dtype=float)
    teeth[:-1] = pitches[:-1] - gaps
    teeth[-1] = pitches[-1] - gaps[-1]
    teeth = np.clip(teeth, cfg.MIN_TOOTH_TOP_UM + 0.001, cfg.MAX_TOOTH_TOP_UM)
    teeth[0] = ANCHOR_TOOTH0_UM
    return teeth, gaps


def setup_2d_base(fdtd, n_freq: int = 1, save_field_xy: bool = False,
                  dx_nm: float = 25.0, dy_nm: float = None,
                  mesh_refinement: str = "staircase",
                  sim_time_fs: float = 1100.0, auto_shutoff: float = 1e-4,
                  lam_eval_m: float = cfg.LAMBDA_C_M,
                  box_um: float = 4.70):
    """Build reusable 18-tooth 2D FDTD project on Si substrate (no Au mirror) with Sellmeier materials."""
    fdtd.newproject()
    fdtd.switchtolayout()
    lu.install_sellmeier_const_materials(fdtd, lam_m=lam_eval_m)
    lu.ensure_rotation_attribute(fdtd, cfg.CRYSTAL_ANGLE_FROM_Y_DEG, cfg.ROT_ATTR_NAME)

    box_m = float(box_um) * 1e-6
    fdtd.addfdtd(dimension="2D",
                 x_min=-5.5e-6, x_max=23.0e-6,
                 y_min=-box_m - 0.8e-6, y_max=2.0e-6,
                 simulation_time=sim_time_fs * 1e-15,
                 auto_shutoff_min=auto_shutoff)
    fdtd.setnamed("FDTD", "mesh accuracy", 3)
    fdtd.setnamed("FDTD", "mesh refinement", mesh_refinement)
    lu.configure_cpu(fdtd)

    fdtd.addrect(name="Si_substrate", x_min=-9.0e-6, x_max=28.0e-6,
                 y_min=-box_m - 2.0e-6, y_max=-box_m, material=cfg.MAT_SI_NAME)
    fdtd.addrect(name="SiO2_BOX", x_min=-9.0e-6, x_max=28.0e-6,
                 y_min=-box_m, y_max=0.0, material=cfg.MAT_SIO2_NAME)

    fdtd.addpoly(name="grating_poly")
    fdtd.setnamed("grating_poly", "x", 0.0)
    fdtd.setnamed("grating_poly", "y", 0.0)
    fdtd.setnamed("grating_poly", "material", cfg.MAT_LN_NAME)
    fdtd.setnamed("grating_poly", "grid attribute name", cfg.ROT_ATTR_NAME)

    dx = dx_nm * 1e-9
    dy = (dy_nm if dy_nm is not None else dx_nm) * 1e-9
    fdtd.addmesh(name="grating_mesh", x_min=-5.5e-6, x_max=23.0e-6,
                 y_min=-0.04e-6, y_max=0.44e-6,
                 override_x_mesh=True, override_y_mesh=True, dx=dx, dy=dy)
    fdtd.addmesh(name="box_y_mesh", x_min=-5.5e-6, x_max=23.0e-6,
                 y_min=-box_m - 0.1e-6, y_max=0.0,
                 override_x_mesh=False, override_y_mesh=True, dy=50e-9)

    fdtd.setglobalsource("wavelength start", cfg.LAMBDA_MIN_M)
    fdtd.setglobalsource("wavelength stop", cfg.LAMBDA_MAX_M)
    fdtd.setglobalsource("optimize for short pulse", False)
    fdtd.setglobalmonitor("use source limits", True)
    fdtd.setglobalmonitor("use wavelength spacing", True)
    fdtd.setglobalmonitor("frequency points", int(n_freq))

    fdtd.addmode(name="source", injection_axis="x-axis", direction="Forward",
                 x=-3.0e-6, y=0.2e-6, y_span=2.8e-6,
                 mode_selection="fundamental TM mode")

    fdtd.addpower(name="grating_up", monitor_type="Linear X",
                  y=cfg.MONITOR_Y_M, x_min=-2.5e-6, x_max=21.5e-6)
    fdtd.addpower(name="wg_refl", monitor_type="Linear Y",
                  x=-4.0e-6, y=0.2e-6, y_span=3.0e-6)
    fdtd.addpower(name="wg_through", monitor_type="Linear Y",
                  x=21.8e-6, y=0.2e-6, y_span=3.0e-6)
    fdtd.addpower(name="down_loss", monitor_type="Linear X",
                  y=-box_m - 0.15e-6, x_min=-4.0e-6, x_max=21.8e-6)
    fdtd.addpower(name="field_xy", monitor_type="2D Z-normal", z=0.0,
                  x_min=-4.2e-6, x_max=21.5e-6, y_min=-box_m - 0.35e-6, y_max=1.6e-6,
                  override_global_monitor_settings=True, frequency_points=1)
    fdtd.setnamed("field_xy", "enabled", bool(save_field_xy))


def update_box_height(fdtd, box_um: float) -> None:
    """Update SiO2 BOX thickness and Si substrate / down_loss / box_y_mesh positions cleanly."""
    box_m = float(box_um) * 1e-6
    fdtd.setnamed("FDTD", "y min", -box_m - 0.8e-6)
    fdtd.setnamed("Si_substrate", "y min", -box_m - 2.0e-6)
    fdtd.setnamed("Si_substrate", "y max", -box_m)
    fdtd.setnamed("SiO2_BOX", "y min", -box_m)
    fdtd.setnamed("box_y_mesh", "y min", -box_m - 0.1e-6)
    fdtd.setnamed("down_loss", "y", -box_m - 0.15e-6)


def eval_2d_design(fdtd, teeth_um: np.ndarray, gaps_um: np.ndarray,
                   box_um: float = 4.70,
                   theta_range: Tuple[float, float] = (8.0, 34.0),
                   freq_idx: int = 0,
                   work_fsp=None) -> dict:
    """Update polygon + BOX, run 2D FDTD, and extract fiber coupling metrics."""
    verts, gmetrics = lu.build_2d_grating_polygon(teeth_um, gaps_um, x0_um=0.0, x_begin_um=-8.0, x_end_um=27.0)
    fdtd.switchtolayout()
    update_box_height(fdtd, box_um)
    fdtd.setnamed("grating_poly", "vertices", verts)
    if work_fsp is None:
        work_fsp = cfg.FSP_DIR / "_work_2d_opt.fsp"
    lu.run_cpu_fdtd(fdtd, work_fsp)

    status = int(np.asarray(fdtd.getresult("FDTD", "status")).flat[0])
    t_up_ds = fdtd.getresult("grating_up", "T")
    lam_arr = np.asarray(t_up_ds["lambda"]).ravel()
    f_arr = lu.C0 / lam_arr
    src_p_arr = np.asarray([float(np.real(fdtd.sourcepower(float(f)))) for f in f_arr], dtype=float)

    t_up_arr = np.asarray(t_up_ds["T"]).ravel()
    r_back_arr = -np.asarray(fdtd.getresult("wg_refl", "T")["T"]).ravel()
    t_thru_arr = np.asarray(fdtd.getresult("wg_through", "T")["T"]).ravel()
    t_down_arr = -np.asarray(fdtd.getresult("down_loss", "T")["T"]).ravel()

    eh = fdtd.getresult("grating_up", "E")
    hh = fdtd.getresult("grating_up", "H")
    x_m = np.asarray(eh["x"]).ravel()
    E = np.asarray(eh["E"]).reshape(len(x_m), len(lam_arr), 3)
    H = np.asarray(hh["H"]).reshape(len(x_m), len(lam_arr), 3)

    fi = int(freq_idx)
    lam_c = float(lam_arr[fi])
    p_src = float(src_p_arr[fi])
    ez, ex = E[:, fi, 2], E[:, fi, 0]
    hx, hz = H[:, fi, 0], H[:, fi, 2]

    th_grid = np.linspace(theta_range[0], theta_range[1], 53)
    xf_grid = np.linspace(0.0, 15.0e-6, 61)
    ov = lu.compute_2d_fiber_overlap(x_m, ez, hx, ex, hz, p_src, lam_c,
                                     cfg.FIBER_WAIST_W0_M, th_grid, xf_grid)

    total_power = float(t_up_arr[fi] + t_down_arr[fi] + r_back_arr[fi] + t_thru_arr[fi])
    return {
        "status": status,
        "lam_nm": lam_c * 1e9,
        "eta_2d": float(ov["eta"]),
        "theta_opt_deg": float(ov["theta_deg"]),
        "x_f_um": float(ov["x_f_um"]),
        "T_up": float(t_up_arr[fi]),
        "T_down_Si": float(t_down_arr[fi]),
        "R_back": float(r_back_arr[fi]),
        "T_thru": float(t_thru_arr[fi]),
        "energy_sum": total_power,
        "p_mon_over_src": float(ov["p_mon_over_src"]),
        "geom": gmetrics,
    }


def phase_2a_sweep(fdtd) -> Tuple[list, dict, float]:
    """Full-angle 18-tooth uniform sweep (backward + forward 10-31 deg) on fixed 4.70 um SiO2 BOX."""
    print("\n--- Phase 2A: 18-Tooth Full-Angle Uniform Sweep (4.70 um SiO2 BOX, No Au Mirror) ---", flush=True)
    box_um = round(cfg.BOX_THICKNESS_M * 1e6, 3)
    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=25.0, sim_time_fs=1100.0, auto_shutoff=1e-4, box_um=box_um)
    rows = []
    best_row = None

    sweep_specs = [("backward_check", p, 0.38, (-28.0, -8.0)) for p in (490.0, 510.0)]
    for p in (560.0, 580.0, 600.0, 640.0, 680.0, 700.0, 715.0, 725.0, 735.0, 745.0):
        for ff in (0.38, 0.46):
            sweep_specs.append(("forward_10_31deg", p, ff, (8.0, 34.0)))

    for sweep_tag, pitch_nm, ff, th_rng in sweep_specs:
        tooth_nm = pitch_nm * ff
        gap_nm = pitch_nm * (1.0 - ff)
        if tooth_nm < cfg.MIN_TOOTH_TOP_UM * 1e3 + 1.0 or gap_nm < cfg.SAFE_MIN_GAP_TOP_UM * 1e3:
            continue
        teeth = np.full(N_TEETH_2D, tooth_nm * 1e-3)
        gaps = np.full(N_TEETH_2D - 1, gap_nm * 1e-3)
        res = eval_2d_design(fdtd, teeth, gaps, box_um=box_um, theta_range=th_rng)
        row = {
            "sweep": sweep_tag, "box_um": box_um, "pitch_nm": pitch_nm, "ff": ff,
            "tooth_top_nm": tooth_nm, "gap_top_nm": gap_nm,
            "T_up": res["T_up"], "T_down_Si": res["T_down_Si"], "R_back": res["R_back"],
            "T_thru": res["T_thru"], "eta_2d": res["eta_2d"],
            "theta_opt_deg": res["theta_opt_deg"], "x_f_um": res["x_f_um"],
        }
        rows.append(row)
        print("  [%s P=%d ff=%.2f] T_up=%.3f, T_dn=%.3f, R=%.3f, T_th=%.3f | eta=%.3f @ %+.2f deg" % (
            sweep_tag, pitch_nm, ff, res["T_up"], res["T_down_Si"], res["R_back"],
            res["T_thru"], res["eta_2d"], res["theta_opt_deg"]), flush=True)
        if sweep_tag == "forward_10_31deg":
            score_r = res["eta_2d"] - 0.15 * max(0.0, res["theta_opt_deg"] - 29.0) - 0.15 * max(0.0, 10.0 - res["theta_opt_deg"])
            if best_row is None or score_r > best_row["_score"]:
                best_row = dict(row)
                best_row["_score"] = score_r

    best_box = float(best_row["box_um"])
    best_row.pop("_score", None)
    lu.save_csv(cfg.DATA_DIR / "2d_uniform_sweep.csv", list(rows[0].keys()), rows)
    return rows, best_row, best_box


def phase_2b_optimize(fdtd, sweep_rows: list, best_uniform: dict, best_box: float) -> dict:
    """Optimize 18-tooth Window 2 smooth apodized/chirped seed on fixed 4.70 um BOX targeting 27.5-29.0 deg forward tilt."""
    print("\n--- Phase 2B: 18-Tooth Window 2 (27.5-29.0 deg) Forward-Tilt Apodized Seed Optimization ---", flush=True)
    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=20.0, mesh_refinement="conformal variant 0",
                  sim_time_fs=1100.0, auto_shutoff=1e-4, box_um=best_box)

    bounds = [
        (0.705, 0.755),   # pitch0_um (Window 2 constructive peak)
        (-0.015, 0.045),  # c1_um
        (-0.025, 0.025),  # c2_um
        (0.295, 0.365),   # g_start_um
        (0.440, 0.565),   # g_end_um
        (0.45, 1.30),     # gamma
        (best_box, best_box),
    ]

    seeds = [np.array([0.728, 0.015, 0.0, 0.295, 0.500, 0.65, best_box], dtype=float)]

    history = []
    best_state = {"score": -1e9, "eta": -1.0, "vec": seeds[0].copy(), "teeth": None, "gaps": None, "box_um": best_box, "res": None}

    def obj_smooth(vec):
        v = np.clip(np.asarray(vec, dtype=float), [b[0] for b in bounds], [b[1] for b in bounds])
        teeth, gaps = params_from_smooth(v[:6], N_TEETH_2D)
        box_v = float(v[6])
        try:
            res = eval_2d_design(fdtd, teeth, gaps, box_um=box_v, theta_range=(20.0, 34.0))
        except Exception as exc:
            print("  [WARN] eval failed:", exc, flush=True)
            return 1.0
        eta = res["eta_2d"]
        score = eta - 0.15 * max(0.0, res["theta_opt_deg"] - 29.0) - 0.15 * max(0.0, 27.5 - res["theta_opt_deg"])
        history.append({
            "eval": len(history) + 1, "stage": "smooth", "eta_2d": eta, "score": score,
            "theta_deg": res["theta_opt_deg"], "x_f_um": res["x_f_um"],
            "box_um": box_v, "T_up": res["T_up"], "R_back": res["R_back"],
        })
        if score > best_state["score"]:
            best_state.update({
                "score": score, "eta": eta, "vec": v.copy(),
                "teeth": teeth.copy(), "gaps": gaps.copy(), "box_um": box_v, "res": res,
            })
            print("  [NEW BEST %d] eta=%.4f (score=%.4f) @ +%.2f deg, xf=%.2f, box=%.3f, T_up=%.4f, R=%.4f" % (
                len(history), eta, score, res["theta_opt_deg"], res["x_f_um"], box_v, res["T_up"], res["R_back"]), flush=True)
        return -score

    for s_init in seeds:
        minimize(obj_smooth, s_init, method="Nelder-Mead", options={"maxfev": 30, "xatol": 2e-3, "fatol": 1e-3})

    lu.save_csv(cfg.DATA_DIR / "2d_opt_history.csv", list(history[0].keys()), history)
    return {
        "teeth_um": best_state["teeth"].tolist(),
        "gaps_um": best_state["gaps"].tolist(),
        "box_um": float(best_state["box_um"]),
        "best_single_lambda": best_state["res"],
        "n_evals": len(history),
    }


def check_2_all_verifications(fdtd, opt_design: dict) -> dict:
    """Run broadband 2D FDTD, reciprocity, mesh/refinement convergence, Sellmeier dispersion, and tolerance checks."""
    teeth = np.asarray(opt_design["teeth_um"], dtype=float)
    gaps = np.asarray(opt_design["gaps_um"], dtype=float)
    box_um = float(cfg.BOX_THICKNESS_M * 1e6)
    th_check_range = (6.0, 34.0)

    # 1. Check 2E & 2B: Broadband 2D FDTD (51 points, 1013-1063 nm) with field_xy enabled
    print("\n--- Check 2E: Broadband 2D FDTD (51 pts, 1013-1063 nm) ---", flush=True)
    setup_2d_base(fdtd, n_freq=51, save_field_xy=True, dx_nm=20.0, mesh_refinement="precise volume average",
                  sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
    verts, gmetrics = lu.build_2d_grating_polygon(teeth, gaps, x0_um=0.0, x_begin_um=-8.0, x_end_um=27.0)
    fdtd.switchtolayout()
    fdtd.setnamed("grating_poly", "vertices", verts)

    verts_readback = np.asarray(fdtd.getnamed("grating_poly", "vertices"), dtype=float)
    cad_err = float(np.max(np.abs(verts_readback - verts)))
    assert cad_err < 1e-12, "CAD vertex readback mismatch: %.3e" % cad_err
    no_au_mirror = (int(fdtd.getnamednumber("Au_mirror")) == 0)

    fsp_2d_path = cfg.FSP_DIR / "gc2d_optimized_wg2fiber.fsp"
    lu.run_cpu_fdtd(fdtd, fsp_2d_path)
    fdtd.save(str(fsp_2d_path))

    status = int(np.asarray(fdtd.getresult("FDTD", "status")).flat[0])
    assert status == 2, "2D FDTD did not reach auto-shutoff: status=%d" % status

    t_up_ds = fdtd.getresult("grating_up", "T")
    lam_arr = np.asarray(t_up_ds["lambda"]).ravel()
    f_arr = lu.C0 / lam_arr
    src_p_arr = np.asarray([float(np.real(fdtd.sourcepower(float(f)))) for f in f_arr], dtype=float)
    t_up_arr = np.asarray(t_up_ds["T"]).ravel()
    r_back_arr = -np.asarray(fdtd.getresult("wg_refl", "T")["T"]).ravel()
    t_thru_arr = np.asarray(fdtd.getresult("wg_through", "T")["T"]).ravel()
    t_down_arr = -np.asarray(fdtd.getresult("down_loss", "T")["T"]).ravel()

    eh = fdtd.getresult("grating_up", "E")
    hh = fdtd.getresult("grating_up", "H")
    x_m = np.asarray(eh["x"]).ravel()
    E = np.asarray(eh["E"]).reshape(len(x_m), len(lam_arr), 3)
    H = np.asarray(hh["H"]).reshape(len(x_m), len(lam_arr), 3)

    idx_1038 = int(np.argmin(np.abs(lam_arr - cfg.LAMBDA_C_M)))
    center_res = lu.compute_2d_fiber_overlap(
        x_m, E[:, idx_1038, 2], H[:, idx_1038, 0], E[:, idx_1038, 0], H[:, idx_1038, 2],
        src_p_arr[idx_1038], lam_arr[idx_1038], cfg.FIBER_WAIST_W0_M,
        np.linspace(th_check_range[0], th_check_range[1], 49), np.linspace(0.0, 15.0e-6, 61)
    )
    theta_opt = float(center_res["theta_deg"])
    x_f_opt_m = float(center_res["x_f_um"]) * 1e-6

    p_rel_diff = abs(center_res["p_mon_over_src"] - float(t_up_arr[idx_1038]))
    energy_1038 = float(t_up_arr[idx_1038] + t_down_arr[idx_1038] + r_back_arr[idx_1038] + t_thru_arr[idx_1038])
    assert p_rel_diff < 0.015, "Monitor integral vs T mismatch: %.4f" % p_rel_diff
    assert 0.94 <= energy_1038 <= 1.04, "Energy sum out of bounds: %.4f" % energy_1038

    eta_spec = np.asarray([
        lu.compute_2d_overlap_at_target(
            x_m, E[:, fi, 2], H[:, fi, 0], E[:, fi, 0], H[:, fi, 2],
            src_p_arr[fi], lam_arr[fi], theta_opt, x_f_opt_m, cfg.FIBER_WAIST_W0_M
        ) for fi in range(len(lam_arr))
    ], dtype=float)
    peak_idx = int(np.argmax(eta_spec))
    peak_eta = float(eta_spec[peak_idx])
    peak_nm = float(lam_arr[peak_idx] * 1e9)

    def bw_db(db: float) -> float:
        thr = peak_eta * (10.0 ** (-db / 10.0))
        ab = lam_arr[eta_spec >= thr] * 1e9
        return float(ab[-1] - ab[0]) if len(ab) >= 2 else 0.0

    tol_dx = {
        "%+.1fum" % dx: lu.compute_2d_overlap_at_target(
            x_m, E[:, idx_1038, 2], H[:, idx_1038, 0], E[:, idx_1038, 0], H[:, idx_1038, 2],
            src_p_arr[idx_1038], lam_arr[idx_1038], theta_opt, x_f_opt_m + dx * 1e-6, cfg.FIBER_WAIST_W0_M
        ) for dx in (-1.0, -0.5, 0.0, 0.5, 1.0)
    }
    tol_dth = {
        "%+.1fdeg" % dth: lu.compute_2d_overlap_at_target(
            x_m, E[:, idx_1038, 2], H[:, idx_1038, 0], E[:, idx_1038, 0], H[:, idx_1038, 2],
            src_p_arr[idx_1038], lam_arr[idx_1038], theta_opt + dth, x_f_opt_m, cfg.FIBER_WAIST_W0_M
        ) for dth in (-1.0, -0.5, 0.0, 0.5, 1.0)
    }

    spec_rows = [
        {
            "wavelength_nm": float(lam_arr[i] * 1e9),
            "eta_2d_fiber": float(eta_spec[i]),
            "T_up": float(t_up_arr[i]),
            "T_down_Si": float(t_down_arr[i]),
            "R_back": float(r_back_arr[i]),
            "T_thru": float(t_thru_arr[i]),
        }
        for i in range(len(lam_arr))
    ]
    lu.save_csv(cfg.DATA_DIR / "2d_spectrum.csv", list(spec_rows[0].keys()), spec_rows)

    fxy = fdtd.getresult("field_xy", "E")
    fx_coords = np.asarray(fxy["x"]).ravel()
    fy_coords = np.asarray(fxy["y"]).ravel()
    fE2 = np.sum(np.abs(np.asarray(fxy["E"])) ** 2, axis=-1).reshape(len(fx_coords), len(fy_coords))

    # 2. Check 2A: 2D Reciprocity
    print("\n--- Check 2A: 2D Reciprocity (Fiber -> Waveguide) ---", flush=True)
    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=20.0, mesh_refinement="precise volume average",
                  sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
    fdtd.switchtolayout()
    fdtd.setnamed("grating_poly", "vertices", verts)
    fdtd.setnamed("source", "enabled", False)
    fdtd.addgaussian(name="fiber_src", injection_axis="y-axis", direction="Backward",
                     x=x_f_opt_m, x_span=14.0e-6, y=cfg.MONITOR_Y_M,
                     waist_radius_w0=cfg.FIBER_WAIST_W0_M, distance_from_waist=0.0,
                     angle_theta=-theta_opt, polarization_angle=90.0)
    fdtd.addpower(name="wg_out", monitor_type="Linear Y", x=-3.0e-6, y=0.2e-6, y_span=2.8e-6)
    fdtd.addmodeexpansion(name="wg_exp", monitor_type="2D X-normal", x=-3.0e-6, y=0.2e-6, y_span=2.8e-6,
                          mode_selection="fundamental TM mode")
    fdtd.setexpansion("wg_out_exp", "wg_out")
    fsp_rec = cfg.FSP_DIR / "gc2d_reciprocity_fiber2wg.fsp"
    lu.run_cpu_fdtd(fdtd, fsp_rec)

    exp_res = fdtd.getresult("wg_exp", "expansion for wg_out_exp")
    t_bwd = float(np.abs(np.asarray(exp_res["T_backward"]).flat[0]))
    t_fwd = float(np.abs(np.asarray(exp_res["T_forward"]).flat[0]))
    rec_angle_used = -theta_opt
    if t_bwd < 0.15 and abs(t_bwd - center_res["eta"]) > 0.15:
        print("  [Check 2A] -theta gave %.4f; testing +theta sign..." % t_bwd, flush=True)
        fdtd.switchtolayout()
        fdtd.setnamed("fiber_src", "angle theta", +theta_opt)
        lu.run_cpu_fdtd(fdtd, fsp_rec)
        exp_res2 = fdtd.getresult("wg_exp", "expansion for wg_out_exp")
        t_bwd2 = float(np.abs(np.asarray(exp_res2["T_backward"]).flat[0]))
        if t_bwd2 > t_bwd:
            t_bwd = t_bwd2
            t_fwd = float(np.abs(np.asarray(exp_res2["T_forward"]).flat[0]))
            rec_angle_used = +theta_opt
    fdtd.save(str(fsp_rec))
    eta_rec = t_bwd
    rec_diff = abs(eta_rec - center_res["eta"])
    print("  2D wg->fiber=%.4f, fiber->wg(angle=%.2f deg)=%.4f, diff=%.4f" % (
        center_res["eta"], rec_angle_used, eta_rec, rec_diff), flush=True)
    assert rec_diff < 0.025, "2D reciprocity discrepancy too large: %.4f" % rec_diff

    # 3. Check 2C: 2D Mesh & Discretization Convergence (20nm PVA vs 15nm PVA, 10nm staircase, 30/25 staircase, 30/25 conformal)
    print("\n--- Check 2C: 2D Mesh & Discretization Convergence ---", flush=True)
    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=15.0, mesh_refinement="precise volume average",
                  sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
    res_pva = eval_2d_design(fdtd, teeth, gaps, box_um=box_um, theta_range=th_check_range)

    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=10.0, mesh_refinement="staircase",
                  sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
    res_10nm = eval_2d_design(fdtd, teeth, gaps, box_um=box_um, theta_range=th_check_range)

    setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=30.0, dy_nm=25.0, mesh_refinement="staircase",
                  sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
    res_30_25_stair = eval_2d_design(fdtd, teeth, gaps, box_um=box_um, theta_range=th_check_range)

    conf_info = {"supported": False}
    try:
        setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=30.0, dy_nm=25.0, mesh_refinement="conformal variant 0",
                      sim_time_fs=2600.0, auto_shutoff=2e-6, box_um=box_um)
        res_30_25_conf = eval_2d_design(fdtd, teeth, gaps, box_um=box_um, theta_range=th_check_range)
        conf_info = {
            "supported": True,
            "status": int(res_30_25_conf["status"]),
            "eta": float(res_30_25_conf["eta_2d"]),
            "theta_deg": float(res_30_25_conf["theta_opt_deg"]),
            "delta_eta_vs_20nm_pva": float(res_30_25_conf["eta_2d"] - center_res["eta"]),
            "delta_theta_vs_20nm_pva": float(res_30_25_conf["theta_opt_deg"] - theta_opt),
        }
    except Exception as exc:
        conf_info = {"supported": False, "error": str(exc)}

    mesh_diff_10nm = abs(res_10nm["eta_2d"] - center_res["eta"])
    mesh_diff_pva = abs(res_pva["eta_2d"] - center_res["eta"])
    delta_theta_stair = float(res_30_25_stair["theta_opt_deg"] - theta_opt)
    print("  20nm-PVA=%.4f (%.2f deg), 15nm-PVA=%.4f (%.2f deg), 10nm-stair=%.4f (%.2f deg), 30/25-stair=%.4f (%.2f deg)" % (
        center_res["eta"], theta_opt, res_pva["eta_2d"], res_pva["theta_opt_deg"],
        res_10nm["eta_2d"], res_10nm["theta_opt_deg"], res_30_25_stair["eta_2d"], res_30_25_stair["theta_opt_deg"]), flush=True)
    if conf_info.get("supported"):
        print("  30/25-conformal0=%.4f (%.2f deg)" % (conf_info["eta"], conf_info["theta_deg"]), flush=True)

    # 4. Check 2F: Sellmeier Dispersion Sensitivity at 1013/1063 nm
    print("\n--- Check 2F: Sellmeier Dispersion Sensitivity at 1013/1063 nm ---", flush=True)
    disp_check = {}
    for edge_nm, spec_idx in ((1013.0, 0), (1063.0, -1)):
        setup_2d_base(fdtd, n_freq=5, save_field_xy=False, dx_nm=20.0, mesh_refinement="precise volume average",
                      sim_time_fs=2600.0, auto_shutoff=2e-6, lam_eval_m=edge_nm * 1e-9, box_um=box_um)
        verts_d, _ = lu.build_2d_grating_polygon(teeth, gaps, x0_um=0.0, x_begin_um=-8.0, x_end_um=27.0)
        fdtd.switchtolayout()
        fdtd.setnamed("grating_poly", "vertices", verts_d)
        lu.run_cpu_fdtd(fdtd, cfg.FSP_DIR / "_work_2d_disp.fsp")
        ds_d = fdtd.getresult("grating_up", "T")
        lam_d = np.asarray(ds_d["lambda"]).ravel()
        fi_d = int(np.argmin(np.abs(lam_d - edge_nm * 1e-9)))
        eh_d = fdtd.getresult("grating_up", "E")
        hh_d = fdtd.getresult("grating_up", "H")
        xm_d = np.asarray(eh_d["x"]).ravel()
        Ed = np.asarray(eh_d["E"]).reshape(len(xm_d), len(lam_d), 3)
        Hd = np.asarray(hh_d["H"]).reshape(len(xm_d), len(lam_d), 3)
        psrc_d = float(np.real(fdtd.sourcepower(float(lu.C0 / lam_d[fi_d]))))
        eta_edge_disp = lu.compute_2d_overlap_at_target(
            xm_d, Ed[:, fi_d, 2], Hd[:, fi_d, 0], Ed[:, fi_d, 0], Hd[:, fi_d, 2],
            psrc_d, lam_d[fi_d], theta_opt, x_f_opt_m, cfg.FIBER_WAIST_W0_M
        )
        eta_edge_1038 = float(eta_spec[spec_idx])
        disp_check["%.0fnm" % edge_nm] = {
            "eta_exact_sellmeier": float(eta_edge_disp),
            "eta_1038_ref": eta_edge_1038,
            "abs_diff": abs(float(eta_edge_disp) - eta_edge_1038),
        }
        print("  %.0f nm: exact Sellmeier=%.4f vs 1038nm-index=%.4f (diff=%.4f)" % (
            edge_nm, eta_edge_disp, eta_edge_1038, abs(float(eta_edge_disp) - eta_edge_1038)), flush=True)

    disp_check["passed"] = bool(max(disp_check["1013nm"]["abs_diff"], disp_check["1063nm"]["abs_diff"]) < 0.03)

    # 5. Plot 2D Summary Figures
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(lam_arr * 1e9, eta_spec * 100.0, "b-", lw=2, label="2D Fiber Overlap (w0=3.3um)")
    ax.plot(lam_arr * 1e9, t_up_arr * 100.0, "g--", lw=1.5, label="Total Upward T_up")
    ax.plot(lam_arr * 1e9, r_back_arr * 100.0, "r:", lw=1.5, label="Back Reflection R")
    ax.axvline(1038.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Efficiency / Power (%)")
    ax.set_title("2D Spectrum (1038 nm eta=%.2f%% @ %.2f deg)" % (center_res["eta"] * 100, theta_opt))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    im = ax.pcolormesh(fx_coords * 1e6, fy_coords * 1e6, fE2.T / np.max(fE2), shading="auto", cmap="inferno")
    v_um = verts * 1e6
    ax.plot(v_um[:, 0], v_um[:, 1], "c-", lw=0.8)
    ax.axhline(cfg.MONITOR_Y_M * 1e6, color="w", ls="--", lw=1)
    ax.axhline(-box_um, color="y", ls="-", lw=1)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title("2D Normalized |E|^2 at 1038 nm (Si Sub @ -%.2f um, No Au)" % box_um)
    fig.colorbar(im, ax=ax)

    ax = axes[1, 0]
    idx_t = np.arange(1, len(teeth) + 1)
    ax.plot(idx_t, teeth * 1e3, "bo-", label="Tooth top (nm)")
    ax.plot(idx_t[:-1] + 0.5, gaps * 1e3, "rs-", label="Trench top (nm)")
    ax.plot(idx_t[:-1] + 0.5, (gaps - 2.0 * cfg.DELTA_SIDEWALL_UM) * 1e3, "g^-", label="Trench floor (nm)")
    ax.axhline(180.0, color="b", ls=":", lw=1)
    ax.axhline(50.0, color="g", ls=":", lw=1)
    ax.set_xlabel("Tooth / Trench Index")
    ax.set_ylabel("Width (nm)")
    ax.set_title("%d-Tooth Grating Profile (min floor gap=%.1f nm)" % (len(teeth), gmetrics["min_gap_floor_nm"]))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    labels = ["2D wg->fiber\n(20nm-PVA)", "2D fiber->wg\n(Reciprocity)", "2D Fine\n(10nm stair)", "2D Fine PVA\n(15nm)", "2D 30/25nm\n(stair)"]
    vals = [center_res["eta"] * 100, eta_rec * 100, res_10nm["eta_2d"] * 100, res_pva["eta_2d"] * 100, res_30_25_stair["eta_2d"] * 100]
    bars = ax.bar(labels, vals, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, "%.2f%%" % v, ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(vals) + 12)
    ax.set_ylabel("Coupling Efficiency (%)")
    ax.set_title("2D Verification Checks")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "step2_2d_optimization_and_checks.png", dpi=180)
    plt.close(fig)

    checks = {
        "check_2a_reciprocity": {
            "eta_wg2fiber": float(center_res["eta"]),
            "eta_fiber2wg": eta_rec,
            "angle_theta_used_deg": rec_angle_used,
            "t_forward_spurious": t_fwd,
            "abs_diff": rec_diff,
            "passed": bool(rec_diff < 0.025),
        },
        "check_2b_energy_and_shutoff": {
            "status": status,
            "T_up": float(t_up_arr[idx_1038]),
            "T_down_Si": float(t_down_arr[idx_1038]),
            "R_back": float(r_back_arr[idx_1038]),
            "T_thru": float(t_thru_arr[idx_1038]),
            "energy_sum": energy_1038,
            "p_mon_integral_vs_T_diff": p_rel_diff,
            "passed": bool(status == 2 and 0.94 <= energy_1038 <= 1.04 and p_rel_diff < 0.015),
        },
        "check_2c_mesh_convergence": {
            "eta_20nm_pva": float(center_res["eta"]),
            "theta_20nm_pva_deg": theta_opt,
            "eta_15nm_pva": float(res_pva["eta_2d"]),
            "theta_15nm_pva_deg": float(res_pva["theta_opt_deg"]),
            "eta_10nm_stair": float(res_10nm["eta_2d"]),
            "theta_10nm_stair_deg": float(res_10nm["theta_opt_deg"]),
            "eta_30_25nm_stair": float(res_30_25_stair["eta_2d"]),
            "theta_30_25nm_stair_deg": float(res_30_25_stair["theta_opt_deg"]),
            "delta_theta_staircase_vs_pva_deg": delta_theta_stair,
            "conformal_30_25nm": conf_info,
            "delta_10nm": mesh_diff_10nm,
            "delta_15nm_pva": mesh_diff_pva,
            "passed": bool(mesh_diff_10nm < 0.03 and mesh_diff_pva < 0.03),
        },
        "check_2d_geometry_audit": {
            "cad_vertex_readback_err_m": cad_err,
            "box_um": box_um,
            "no_au_mirror": no_au_mirror,
            **gmetrics,
            "passed": bool(
                cad_err < 1e-12
                and no_au_mirror
                and abs(box_um - cfg.BOX_THICKNESS_M * 1e6) < 1e-6
                and gmetrics["n_teeth"] == cfg.N_TEETH
                and gmetrics["n_trenches"] == cfg.N_TRENCHES
                and gmetrics["min_tooth_top_nm"] >= cfg.MIN_TOOTH_TOP_UM * 1e3 - 1e-6
                and gmetrics["min_gap_floor_nm"] >= cfg.MIN_GAP_FLOOR_UM * 1e3 - 1e-6
            ),
        },
        "check_2e_broadband_and_tolerance": {
            "eta_1038nm": float(center_res["eta"]),
            "theta_opt_deg": theta_opt,
            "x_f_opt_um": float(center_res["x_f_um"]),
            "peak_eta": peak_eta,
            "peak_nm": peak_nm,
            "bw_1db_nm": bw_db(1.0),
            "bw_3db_nm": bw_db(3.0),
            "tolerance_x": tol_dx,
            "tolerance_theta": tol_dth,
            "passed": bool(center_res["eta"] >= cfg.TARGET_EFFICIENCY and cfg.MIN_FIBER_TILT_DEG <= theta_opt <= cfg.MAX_FIBER_TILT_DEG),
        },
        "check_2f_sellmeier_dispersion": disp_check,
    }
    return checks


def _load_existing_sweep():
    """Load Phase 2A sweep CSV and identify best Window 2 uniform candidate (26-30.5 deg)."""
    sweep_csv = cfg.DATA_DIR / "2d_uniform_sweep.csv"
    rows = []
    with sweep_csv.open("r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            row = {k: (v if k == "sweep" else float(v)) for k, v in r.items()}
            rows.append(row)
    fwd = [r for r in rows if r["sweep"] == "forward_10_31deg" and 26.0 <= r["theta_opt_deg"] <= 30.5]
    if not fwd:
        fwd = [r for r in rows if r["sweep"] == "forward_10_31deg"]
    best_row = max(
        fwd,
        key=lambda r: r["eta_2d"] - 0.15 * max(0.0, r["theta_opt_deg"] - 29.5) - 0.15 * max(0.0, 26.0 - r["theta_opt_deg"]),
    )
    return rows, best_row, float(best_row["box_um"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help="Skip sweep/seed optimization and run full Stage 2 checks on saved 2d_optimized_design.json")
    parser.add_argument("--skip-sweep", action="store_true",
                        help="Load existing data/2d_uniform_sweep.csv and run Phase 2B smooth seed optimization")
    args = parser.parse_args()

    t0 = time.time()
    print("=== Step 2: 18-Tooth 2D FDTD Sweep, Seed Optimization & Verification ===", flush=True)
    lumapi = lu.import_lumapi()
    with lumapi.FDTD(hide=True) as fdtd:
        if args.checks_only:
            design_json = cfg.DATA_DIR / "2d_optimized_design.json"
            opt_design = json.loads(design_json.read_text(encoding="utf-8"))
            checks = check_2_all_verifications(fdtd, opt_design)
            opt_design["final_1038nm"] = {
                "eta_2d": checks["check_2e_broadband_and_tolerance"]["eta_1038nm"],
                "theta_opt_deg": checks["check_2e_broadband_and_tolerance"]["theta_opt_deg"],
                "x_f_opt_um": checks["check_2e_broadband_and_tolerance"]["x_f_opt_um"],
            }
            lu.save_json(design_json, opt_design)
            lu.save_json(cfg.DATA_DIR / "step2_checks.json", checks)
            print("\n=== Step 2 Checks Complete in %.1f s ===" % (time.time() - t0), flush=True)
            print(json.dumps(checks, indent=2), flush=True)
        else:
            if args.skip_sweep and (cfg.DATA_DIR / "2d_uniform_sweep.csv").is_file():
                sweep_rows, best_uniform, best_box = _load_existing_sweep()
                print("--- Loaded existing 2d_uniform_sweep.csv (%d rows) ---" % len(sweep_rows), flush=True)
            else:
                sweep_rows, best_uniform, best_box = phase_2a_sweep(fdtd)
            opt_design = phase_2b_optimize(fdtd, sweep_rows, best_uniform, best_box)
            opt_design["best_uniform"] = best_uniform
            lu.save_json(cfg.DATA_DIR / "2d_optimized_design.json", opt_design)
            print("\n=== Step 2 Seed Optimization Complete in %.1f s (saved 2d_optimized_design.json) ===" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
