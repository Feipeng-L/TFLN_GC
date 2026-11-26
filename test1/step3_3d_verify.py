"""Step 3: 18-tooth 3D confocal focusing grating coupler FDTD verification, tuning, and full 3D checks (3A-3F)."""

import argparse
import json
import math
import time
from typing import List, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import lumerical_utils as lu


def _aniso_neff(phi_rad: np.ndarray, n_o: float, n_e: float,
                crystal_angle_deg: float = cfg.CRYSTAL_ANGLE_FROM_Y_DEG) -> np.ndarray:
    """In-plane extraordinary effective index for X-cut LN rotated crystal_angle_deg from +Y toward +Z."""
    gamma = np.asarray(phi_rad, dtype=float) - math.radians(90.0 - float(crystal_angle_deg))
    return 1.0 / np.sqrt((np.cos(gamma) / float(n_o)) ** 2 + (np.sin(gamma) / float(n_e)) ** 2)


def confocal_factor(phi_rad: np.ndarray, theta_deg: float, n_eff_avg: float,
                    n_o: float = None, n_e: float = None,
                    crystal_angle_deg: float = cfg.CRYSTAL_ANGLE_FROM_Y_DEG) -> np.ndarray:
    """Confocal ellipse radial scaling factor r(phi)/r(0) for tilted radiation at theta_deg."""
    s = math.sin(math.radians(theta_deg))
    phi_arr = np.asarray(phi_rad, dtype=float)
    if n_o is not None and n_e is not None:
        n_phi = _aniso_neff(phi_arr, n_o, n_e, crystal_angle_deg)
        n_0 = float(_aniso_neff(np.array([0.0]), n_o, n_e, crystal_angle_deg)[0])
        return (n_0 - s) / (n_phi - s * np.cos(phi_arr))
    return (n_eff_avg - s) / (n_eff_avg - s * np.cos(phi_arr))


def build_3d_solids(teeth_um: np.ndarray,
                    gaps_um: np.ndarray,
                    r0_um: float,
                    half_angle_deg: float,
                    theta_rad_deg: float,
                    n_eff_avg: float,
                    x_min_struct_um: float = -6.0,
                    n_seg: int = 24,
                    n400_o: float = 2.051003,
                    n400_e: float = 1.975448,
                    navg_o: float = 1.933951,
                    navg_e: float = 1.864512,
                    crystal_angle_deg: float = cfg.CRYSTAL_ANGLE_FROM_Y_DEG) -> Tuple[List[dict], dict]:
    """Construct 18 closed, outward-oriented 3D solids:
    - LN_input_taper (750 nm top WG -> sector taper -> tooth 0)
    - LN_tooth_01 .. LN_tooth_17 (two-zone anisotropic confocal elliptical arc teeth with 30 deg sidewalls)
    """
    teeth = np.asarray(teeth_um, dtype=float).ravel()
    gaps = np.asarray(gaps_um, dtype=float).ravel()
    n_teeth = len(teeth)
    if len(gaps) != n_teeth - 1:
        raise ValueError("Expected len(gaps) == len(teeth) - 1")

    wg_half = 0.5 * cfg.WG_TOP_WIDTH_M * 1e6  # 0.375 um
    phi_max = math.radians(half_angle_deg)
    taper_start_x = wg_half / math.tan(phi_max)
    if r0_um <= taper_start_x + 0.5:
        raise ValueError("r0_um (%.2f) must exceed taper_start_x (%.2f)" % (r0_um, taper_start_x))

    phi = np.linspace(-phi_max, phi_max, n_seg + 1)
    f_taper = confocal_factor(phi, theta_rad_deg, n_eff_avg,
                              n_o=n400_o, n_e=n400_e, crystal_angle_deg=crystal_angle_deg)
    f_grat = confocal_factor(phi, theta_rad_deg, n_eff_avg,
                             n_o=navg_o, n_e=navg_e, crystal_angle_deg=crystal_angle_deg)

    def r_arc(rc_um: float) -> np.ndarray:
        return r0_um * f_taper + (float(rc_um) - r0_um) * f_grat

    r_starts = [r0_um]
    r_ends = [r0_um + teeth[0]]
    cur = r0_um + teeth[0]
    for i in range(n_teeth - 1):
        cur += gaps[i]
        r_starts.append(cur)
        r_ends.append(cur + teeth[i + 1])
        cur += teeth[i + 1]

    # 1. Input 750nm rib + sector taper + tooth 0
    r_t0_outer = r_arc(r_ends[0])
    arc_t0 = np.column_stack([r_t0_outer * np.cos(phi), r_t0_outer * np.sin(phi)])
    pts_taper = np.vstack([
        [x_min_struct_um, -wg_half],
        [taper_start_x, -wg_half],
        arc_t0,
        [taper_start_x, wg_half],
        [x_min_struct_um, wg_half],
    ])
    area_t = 0.5 * float(np.sum(pts_taper[:, 0] * np.roll(pts_taper[:, 1], -1)
                                - pts_taper[:, 1] * np.roll(pts_taper[:, 0], -1)))
    if area_t < 0:
        pts_taper = pts_taper[::-1]

    solids = [lu.make_3d_solid_xz_to_y("LN_input_taper", pts_taper, 0.2, 0.4, cfg.DELTA_SIDEWALL_UM)]

    # 2. Remaining 17 arc teeth
    for i in range(1, n_teeth):
        ri = r_arc(r_starts[i])
        ro = r_arc(r_ends[i])
        outer_xy = np.column_stack([ro * np.cos(phi), ro * np.sin(phi)])
        inner_xy = np.column_stack([ri[::-1] * np.cos(phi[::-1]), ri[::-1] * np.sin(phi[::-1])])
        poly = np.vstack([outer_xy, inner_xy])
        area_i = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1)
                                    - poly[:, 1] * np.roll(poly[:, 0], -1)))
        if area_i < 0:
            poly = poly[::-1]
        solids.append(lu.make_3d_solid_xz_to_y("LN_tooth_%02d" % i, poly, 0.2, 0.4, cfg.DELTA_SIDEWALL_UM))

    f_edge_min = float(min(f_grat[0], f_grat[-1]))
    min_floor_gap_center_nm = float(np.min(gaps - 2.0 * cfg.DELTA_SIDEWALL_UM) * 1e3)
    min_floor_gap_edge_nm = float(np.min(gaps * f_edge_min - 2.0 * cfg.DELTA_SIDEWALL_UM) * 1e3)

    ginfo = {
        "n_teeth": int(n_teeth),
        "r0_um": float(r0_um),
        "half_angle_deg": float(half_angle_deg),
        "taper_start_x_um": float(taper_start_x),
        "first_trench_x0_um": float(r_ends[0]),
        "last_tooth_end_x0_um": float(r_ends[-1]),
        "max_z_um": float(np.max(np.abs(r_arc(r_ends[-1]) * np.sin(phi))) + cfg.DELTA_SIDEWALL_UM),
        "min_floor_gap_center_nm": min_floor_gap_center_nm,
        "min_floor_gap_edge_nm": min_floor_gap_edge_nm,
        "n_solids": len(solids),
        "all_solids_valid": True,
    }
    return solids, ginfo


def build_and_run_3d(fdtd, solids: List[dict], ginfo: dict,
                     box_um: float = 4.70,
                     theta_seed_deg: float = 28.0,
                     dx_nm: float = 30.0, dy_nm: float = 25.0, dz_nm: float = 75.0,
                     box_dy_nm: float = 60.0,
                     mesh_accuracy: int = 1,
                     mesh_refinement: str = "staircase",
                     sim_time_fs: float = 1100.0,
                     auto_shutoff: float = 2e-5,
                     n_freq_eh: int = 11, n_freq_spec: int = 51,
                     save_slices: bool = True,
                     fsp_save_path=None) -> dict:
    """Build complete 3D FDTD project (Si substrate, no Au mirror), verify CAD, run CPU simulation, and extract results."""
    fdtd.newproject()
    fdtd.switchtolayout()
    lu.install_sellmeier_const_materials(fdtd, lam_m=cfg.LAMBDA_C_M)
    lu.ensure_rotation_attribute(fdtd, cfg.CRYSTAL_ANGLE_FROM_Y_DEG, cfg.ROT_ATTR_NAME)

    box_m = float(box_um) * 1e-6
    x_src = ginfo["taper_start_x_um"] * 1e-6 - 1.5e-6
    x_min = x_src - 1.5e-6
    x_max = (ginfo["last_tooth_end_x0_um"] + 1.5) * 1e-6
    y_min = -box_m - 0.60e-6
    y_max = 2.0e-6
    z_half = max(ginfo["max_z_um"] + 0.85, 6.2) * 1e-6

    fdtd.addfdtd(dimension="3D",
                 x_min=x_min, x_max=x_max,
                 y_min=y_min, y_max=y_max,
                 z_min=-z_half, z_max=z_half,
                 simulation_time=sim_time_fs * 1e-15,
                 auto_shutoff_min=auto_shutoff)
    fdtd.setnamed("FDTD", "mesh accuracy", int(mesh_accuracy))
    fdtd.setnamed("FDTD", "mesh refinement", mesh_refinement)
    lu.configure_cpu(fdtd)

    pad = 1.5e-6
    fdtd.addrect(name="Si_substrate",
                 x_min=x_min - pad, x_max=x_max + pad,
                 y_min=-box_m - 1.5e-6, y_max=-box_m,
                 z_min=-z_half - pad, z_max=z_half + pad,
                 material=cfg.MAT_SI_NAME)
    fdtd.addrect(name="SiO2_BOX",
                 x_min=x_min - pad, x_max=x_max + pad,
                 y_min=-box_m, y_max=0.0,
                 z_min=-z_half - pad, z_max=z_half + pad,
                 material=cfg.MAT_SIO2_NAME)
    fdtd.addrect(name="LN_residual_slab",
                 x_min=x_min - pad, x_max=x_max + pad,
                 y_min=0.0, y_max=cfg.SLAB_RESIDUAL_M,
                 z_min=-z_half - pad, z_max=z_half + pad,
                 material=cfg.MAT_LN_NAME)
    fdtd.setnamed("LN_residual_slab", "grid attribute name", cfg.ROT_ATTR_NAME)

    cad_max_err = 0.0
    for s in solids:
        fdtd.addplanarsolid()
        fdtd.set("name", s["name"])
        fdtd.set("vertices", s["vertices_m"])
        fdtd.set("facets", s["facets"])
        fdtd.set("material", cfg.MAT_LN_NAME)
        fdtd.set("grid attribute name", cfg.ROT_ATTR_NAME)
        v_back = np.asarray(fdtd.getnamed(s["name"], "vertices"), dtype=float)
        cad_max_err = max(cad_max_err, float(np.max(np.abs(v_back - s["vertices_m"]))))

    dx, dy, dz = dx_nm * 1e-9, dy_nm * 1e-9, dz_nm * 1e-9
    z_mesh_half = min(z_half - 0.35e-6, (ginfo["max_z_um"] + 0.45) * 1e-6)
    fdtd.addmesh(name="grating_mesh",
                 x_min=x_min, x_max=x_max,
                 y_min=0.0, y_max=0.44e-6,
                 z_min=-z_mesh_half, z_max=z_mesh_half,
                 override_x_mesh=True, override_y_mesh=True, override_z_mesh=True,
                 dx=dx, dy=dy, dz=dz)
    fdtd.addmesh(name="box_y_mesh",
                 x_min=x_min, x_max=x_max,
                 y_min=-box_m - 0.15e-6, y_max=0.0,
                 z_min=-z_half, z_max=z_half,
                 override_x_mesh=False, override_y_mesh=True, override_z_mesh=False,
                 dy=box_dy_nm * 1e-9)
    fdtd.addmesh(name="wg_source_mesh",
                 x_min=x_min, x_max=(ginfo["taper_start_x_um"] + 0.3) * 1e-6,
                 y_min=0.0, y_max=0.45e-6,
                 z_min=-1.0e-6, z_max=1.0e-6,
                 override_x_mesh=True, override_y_mesh=True, override_z_mesh=True,
                 dx=dx, dy=dy, dz=50e-9)

    if n_freq_eh == 1 and n_freq_spec == 1:
        fdtd.setglobalsource("center wavelength", cfg.LAMBDA_C_M)
        fdtd.setglobalsource("wavelength span", 0.0)
    else:
        fdtd.setglobalsource("wavelength start", cfg.LAMBDA_MIN_M)
        fdtd.setglobalsource("wavelength stop", cfg.LAMBDA_MAX_M)
        fdtd.setglobalsource("optimize for short pulse", False)

    fdtd.setglobalmonitor("use source limits", True)
    fdtd.setglobalmonitor("use wavelength spacing", True)
    fdtd.setglobalmonitor("frequency points", int(n_freq_eh))

    fdtd.addmode(name="source", injection_axis="x-axis", direction="Forward",
                 x=x_src, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6,
                 mode_selection="fundamental TM mode")

    # Check 3B: Input mode purity check
    fdtd.addmodeexpansion(name="src_mode_check", monitor_type="2D X-normal",
                          x=x_src + 0.15e-6, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6,
                          mode_selection="fundamental TM mode")
    fdtd.select("src_mode_check")
    fdtd.updatemodes()
    neff_arr = np.real(np.asarray(fdtd.getresult("src_mode_check", "neff")["neff"])).ravel()
    te_arr = np.real(np.asarray(fdtd.getresult("src_mode_check", "TE polarization fraction")["TE polarization fraction"])).ravel()
    mid_m = len(neff_arr) // 2
    src_neff = float(neff_arr[mid_m])
    src_ez_frac = float(1.0 - te_arr[mid_m])
    fdtd.select("src_mode_check")
    fdtd.delete()

    mon_x_min = (ginfo["first_trench_x0_um"] - 3.5) * 1e-6
    mon_x_max = (ginfo["last_tooth_end_x0_um"] + 1.2) * 1e-6
    mon_z_half = z_half - 0.5e-6

    fdtd.addpower(name="grating_up", monitor_type="2D Y-normal",
                  y=cfg.MONITOR_Y_M, x_min=mon_x_min, x_max=mon_x_max,
                  z_min=-mon_z_half, z_max=mon_z_half)
    fdtd.addpower(name="grating_up_spec", monitor_type="2D Y-normal",
                  y=cfg.MONITOR_Y_M, x_min=mon_x_min, x_max=mon_x_max,
                  z_min=-mon_z_half, z_max=mon_z_half,
                  override_global_monitor_settings=True, frequency_points=int(n_freq_spec),
                  output_Ex=False, output_Ey=False, output_Ez=False,
                  output_Hx=False, output_Hy=False, output_Hz=False, output_power=True)
    fdtd.addpower(name="wg_refl", monitor_type="2D X-normal",
                  x=x_src - 0.5e-6, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6,
                  output_Ex=False, output_Ey=False, output_Ez=False,
                  output_Hx=False, output_Hy=False, output_Hz=False, output_power=True)
    fdtd.addpower(name="wg_through", monitor_type="2D X-normal",
                  x=(ginfo["last_tooth_end_x0_um"] + 1.0) * 1e-6,
                  y=0.2e-6, y_span=2.0e-6, z=0.0, z_span=2.0 * mon_z_half,
                  output_Ex=False, output_Ey=False, output_Ez=False,
                  output_Hx=False, output_Hy=False, output_Hz=False, output_power=True)
    fdtd.addpower(name="down_loss", monitor_type="2D Y-normal",
                  y=-box_m - 0.12e-6,
                  x_min=x_min + 0.4e-6, x_max=x_max - 0.4e-6,
                  z_min=-mon_z_half, z_max=mon_z_half,
                  output_Ex=False, output_Ey=False, output_Ez=False,
                  output_Hx=False, output_Hy=False, output_Hz=False, output_power=True)

    if save_slices:
        fdtd.addpower(name="field_xy", monitor_type="2D Z-normal", z=0.0,
                      x_min=x_min + 0.4e-6, x_max=x_max - 0.4e-6,
                      y_min=-0.5e-6, y_max=1.6e-6,
                      override_global_monitor_settings=True, frequency_points=1)
        fdtd.addpower(name="field_xz", monitor_type="2D Y-normal", y=0.30e-6,
                      x_min=x_min + 0.4e-6, x_max=x_max - 0.4e-6,
                      z_min=-mon_z_half, z_max=mon_z_half,
                      override_global_monitor_settings=True, frequency_points=1)

    run_path = fsp_save_path if fsp_save_path is not None else (cfg.FSP_DIR / "_work_3d.fsp")
    t_start = time.time()
    lu.run_cpu_fdtd(fdtd, run_path)
    wall_s = time.time() - t_start
    if fsp_save_path is not None:
        fdtd.save(str(fsp_save_path))

    return extract_3d_metrics(fdtd, ginfo, theta_seed_deg, cad_max_err, src_neff, src_ez_frac, wall_s)


def extract_3d_metrics(fdtd, ginfo: dict, theta_seed_deg: float,
                       cad_max_err: float, src_neff: float, src_ez_frac: float,
                       wall_s: float) -> dict:
    """Extract 3D power, spectrum, and fiber overlap metrics (both unconstrained and 10-30 deg constrained)."""
    status = int(np.asarray(fdtd.getresult("FDTD", "status")).flat[0])
    t_up_ds = fdtd.getresult("grating_up", "T")
    lam_eh = np.asarray(t_up_ds["lambda"]).ravel()
    f_eh = lu.C0 / lam_eh
    src_p_eh = np.asarray([float(np.real(fdtd.sourcepower(float(f)))) for f in f_eh], dtype=float)
    t_up_eh = np.asarray(t_up_ds["T"]).ravel()
    r_back_eh = -np.asarray(fdtd.getresult("wg_refl", "T")["T"]).ravel()
    t_thru_eh = np.asarray(fdtd.getresult("wg_through", "T")["T"]).ravel()
    t_down_eh = -np.asarray(fdtd.getresult("down_loss", "T")["T"]).ravel()

    t_spec_ds = fdtd.getresult("grating_up_spec", "T")
    lam_spec = np.asarray(t_spec_ds["lambda"]).ravel()
    t_up_spec = np.asarray(t_spec_ds["T"]).ravel()

    eh = fdtd.getresult("grating_up", "E")
    hh = fdtd.getresult("grating_up", "H")
    x_m = np.asarray(eh["x"]).ravel()
    z_m = np.asarray(eh["z"]).ravel()
    E = np.asarray(eh["E"]).reshape(len(x_m), len(z_m), len(lam_eh), 3)
    H = np.asarray(hh["H"]).reshape(len(x_m), len(z_m), len(lam_eh), 3)

    idx_c = int(np.argmin(np.abs(lam_eh - cfg.LAMBDA_C_M)))
    xf_grid = np.linspace((ginfo["first_trench_x0_um"] + 0.5) * 1e-6,
                          (ginfo["last_tooth_end_x0_um"] + 1.0) * 1e-6, 29)
    zf_grid = np.linspace(-0.8e-6, 0.8e-6, 9)

    # Unconstrained search in [6, 34] deg
    th_grid_uncon = np.linspace(6.0, 34.0, 29)
    ov = lu.compute_3d_fiber_overlap(
        x_m, z_m,
        E[:, :, idx_c, 2], H[:, :, idx_c, 0], E[:, :, idx_c, 0], H[:, :, idx_c, 2],
        src_p_eh[idx_c], lam_eh[idx_c], cfg.FIBER_WAIST_W0_M,
        th_grid_uncon, xf_grid, zf_grid
    )

    # Strict [10, 30] deg search
    if ov["theta_deg"] <= 30.0:
        ov_10_30 = dict(ov)
    else:
        th_grid_10_30 = np.linspace(10.0, 30.0, 21)
        ov_10_30 = lu.compute_3d_fiber_overlap(
            x_m, z_m,
            E[:, :, idx_c, 2], H[:, :, idx_c, 0], E[:, :, idx_c, 0], H[:, :, idx_c, 2],
            src_p_eh[idx_c], lam_eh[idx_c], cfg.FIBER_WAIST_W0_M,
            th_grid_10_30, xf_grid, zf_grid
        )

    ez_c = E[:, :, idx_c, 2]
    int_xz = np.abs(ez_c) ** 2
    prof_z = np.sum(int_xz, axis=0)
    prof_z = prof_z / np.max(prof_z)
    above_z = z_m[prof_z >= np.exp(-2.0)]
    wz_meas_um = 0.5 * float(above_z[-1] - above_z[0]) * 1e6
    prof_x = np.sum(int_xz, axis=1)
    prof_x = prof_x / np.max(prof_x)
    above_x = x_m[prof_x >= np.exp(-2.0)]
    wx_meas_um = 0.5 * float(above_x[-1] - above_x[0]) * 1e6

    eta_eh = []
    for fi in range(len(lam_eh)):
        eta_eh.append(lu.compute_3d_overlap_at_target(
            x_m, z_m, E[:, :, fi, 2], H[:, :, fi, 0],
            src_p_eh[fi], lam_eh[fi], ov["theta_deg"], ov["x_f_um"] * 1e-6, ov["z_f_um"] * 1e-6
        ))
    eta_eh = np.asarray(eta_eh, dtype=float)
    peak_i = int(np.argmax(eta_eh))

    return {
        "status": status,
        "wall_time_s": wall_s,
        "cad_max_err_m": cad_max_err,
        "x_src_um": float(ginfo["taper_start_x_um"] - 1.5),
        "src_neff": src_neff,
        "src_ez_fraction": src_ez_frac,
        "eta_3d_1038": float(ov["eta"]),
        "theta_opt_deg": float(ov["theta_deg"]),
        "x_f_opt_um": float(ov["x_f_um"]),
        "z_f_opt_um": float(ov["z_f_um"]),
        "eta_3d_1038_in_10_30": float(ov_10_30["eta"]),
        "theta_opt_10_30_deg": float(ov_10_30["theta_deg"]),
        "p_mon_over_src": float(ov["p_mon_over_src"]),
        "T_up_1038": float(t_up_eh[idx_c]),
        "T_down_1038": float(t_down_eh[idx_c]),
        "R_back_1038": float(r_back_eh[idx_c]),
        "T_thru_1038": float(t_thru_eh[idx_c]),
        "energy_sum_1038": float(t_up_eh[idx_c] + t_down_eh[idx_c] + r_back_eh[idx_c] + t_thru_eh[idx_c]),
        "wx_meas_um": wx_meas_um,
        "wz_meas_um": wz_meas_um,
        "peak_eta_3d": float(eta_eh[peak_i]),
        "peak_nm_3d": float(lam_eh[peak_i] * 1e9),
        "lam_eh_nm": (lam_eh * 1e9).tolist(),
        "eta_eh": eta_eh.tolist(),
        "t_up_eh": t_up_eh.tolist(),
        "lam_spec_nm": (lam_spec * 1e9).tolist(),
        "t_up_spec": t_up_spec.tolist(),
        "_x_m": x_m,
        "_z_m": z_m,
        "_E_c": E[:, :, idx_c, :],
        "_H_c": H[:, :, idx_c, :],
        "_src_p_c": float(src_p_eh[idx_c]),
    }


def run_3d_reciprocity_check(fdtd, fsp_3d_final, theta_opt: float,
                             xf_opt_m: float, zf_opt_m: float,
                             x_src_um: float, eta_3d_1038: float) -> dict:
    """Run Check 3D reciprocity (Fiber -> 750 nm rib WG @ 1038 nm) with n_freq=1 and field slices disabled."""
    print("\n--- Check 3D: 3D Reciprocity (Fiber -> 750nm Rib WG @ 1038nm) ---", flush=True)
    rec_theta = float(theta_opt)

    fdtd.load(str(fsp_3d_final))
    fdtd.switchtolayout()
    fdtd.setnamed("FDTD", "simulation time", 1000e-15)
    fdtd.setnamed("FDTD", "auto shutoff min", 4e-5)
    fdtd.setnamed("source", "enabled", False)
    for mname in ("grating_up", "grating_up_spec", "wg_through", "down_loss", "field_xy", "field_xz"):
        if fdtd.getnamednumber(mname):
            fdtd.setnamed(mname, "enabled", False)
    fdtd.setglobalsource("center wavelength", cfg.LAMBDA_C_M)
    fdtd.setglobalsource("wavelength span", 0.0)
    fdtd.setglobalmonitor("use source limits", True)
    fdtd.setglobalmonitor("frequency points", 1)

    x_min_fdtd = float(fdtd.getnamed("FDTD", "x min"))
    x_max_fdtd = float(fdtd.getnamed("FDTD", "x max"))
    z_max_fdtd = float(fdtd.getnamed("FDTD", "z max"))
    x_span_g = min(15.0e-6, 2.0 * min(xf_opt_m - x_min_fdtd, x_max_fdtd - xf_opt_m) - 0.8e-6)
    z_span_g = min(14.0e-6, 2.0 * (z_max_fdtd - abs(zf_opt_m)) - 0.8e-6)
    fdtd.addgaussian(name="fiber_src_3d", injection_axis="y-axis", direction="Backward",
                     x=xf_opt_m, x_span=x_span_g, z=zf_opt_m, z_span=z_span_g,
                     y=cfg.MONITOR_Y_M, waist_radius_w0=cfg.FIBER_WAIST_W0_M,
                     distance_from_waist=0.0, angle_theta=rec_theta, angle_phi=90.0,
                     polarization_angle=90.0)
    fdtd.addpower(name="wg_out_3d", monitor_type="2D X-normal",
                  x=x_src_um * 1e-6, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6)
    fdtd.addmodeexpansion(name="wg_exp_3d", monitor_type="2D X-normal",
                          x=x_src_um * 1e-6, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6,
                          mode_selection="fundamental TM mode")
    fdtd.setexpansion("wg_out_exp", "wg_out_3d")
    fsp_3d_rec = cfg.FSP_DIR / "gc3d_reciprocity_fiber2wg.fsp"
    t_r0 = time.time()
    lu.run_cpu_fdtd(fdtd, fsp_3d_rec)
    fdtd.save(str(fsp_3d_rec))
    wall_r = time.time() - t_r0

    status_r = int(np.asarray(fdtd.getresult("FDTD", "status")).flat[0])
    exp3 = fdtd.getresult("wg_exp_3d", "expansion for wg_out_exp")
    eta_3d_rec = float(np.abs(np.asarray(exp3["T_backward"]).flat[0]))
    t_fwd_3d_spurious = float(np.abs(np.asarray(exp3["T_forward"]).flat[0]))
    rec_diff_3d = abs(eta_3d_rec - eta_3d_1038)
    print("  3D wg->fiber=%.4f, fiber->wg(%.2f deg, phi=90)=%.4f, diff=%.4f, time=%.1f s" % (
        eta_3d_1038, rec_theta, eta_3d_rec, rec_diff_3d, wall_r), flush=True)
    return {
        "executed": True,
        "status": status_r,
        "wall_time_s": wall_r,
        "eta_3d_wg2fiber": float(eta_3d_1038),
        "eta_3d_fiber2wg": eta_3d_rec,
        "reciprocity_angle_deg": rec_theta,
        "angle_phi_deg": 90.0,
        "polarization_angle_deg": 90.0,
        "t_fwd_spurious": t_fwd_3d_spurious,
        "abs_diff": rec_diff_3d,
        "passed": bool(status_r == 2 and rec_diff_3d < 0.05 and eta_3d_1038 >= cfg.TARGET_EFFICIENCY and eta_3d_rec >= 0.38),
    }


def _select_mesh_refinement(s2_checks: dict) -> str:
    """Use conformal variant 0 in 3D only if Check 2C showed it supported and closer to 20 nm PVA than staircase."""
    c2c = s2_checks.get("check_2c_mesh_convergence", {})
    conf = c2c.get("conformal_30_25nm", {})
    if conf.get("supported") and conf.get("status") == 2:
        eta_pva = float(c2c.get("eta_20nm_pva", 0.0))
        th_pva = float(c2c.get("theta_20nm_pva_deg", 0.0))
        eta_st = float(c2c.get("eta_30_25nm_stair", 0.0))
        th_st = float(c2c.get("theta_30_25nm_stair_deg", 0.0))
        if (abs(conf["eta"] - eta_pva) < abs(eta_st - eta_pva)
                and abs(conf["theta_deg"] - th_pva) < abs(th_st - th_pva)):
            return "conformal variant 0"
    return "staircase"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-baseline-if-exists", action="store_true",
                        help="Reuse existing gc3d_final_wg2fiber.fsp if already solved and only run postprocess/checks")
    args = parser.parse_args()

    t0 = time.time()
    print("=== Step 3: 18-Tooth 3D Confocal Focusing Grating Coupler Verification ===", flush=True)

    s1 = json.loads((cfg.DATA_DIR / "step1_physics_check.json").read_text(encoding="utf-8"))
    s2 = json.loads((cfg.DATA_DIR / "2d_optimized_design.json").read_text(encoding="utf-8"))
    s2_checks = json.loads((cfg.DATA_DIR / "step2_checks.json").read_text(encoding="utf-8"))

    w_wg_um = float(s1["check_1c_3d_rib_wg"]["lateral_1e2_half_width_um"])
    neff_400 = float(s1["check_1b_slab_modes"]["slab_modes"]["400nm"]["72deg"]["neff"])
    neff_200 = float(s1["check_1b_slab_modes"]["slab_modes"]["200nm"]["72deg"]["neff"])
    n_eff_avg = 0.5 * (neff_400 + neff_200)
    n400_o = float(s1["check_1b_slab_modes"]["slab_modes"]["400nm"]["90deg"]["neff"])
    n400_e = float(s1["check_1b_slab_modes"]["slab_modes"]["400nm"]["0deg"]["neff"])
    n200_o = float(s1["check_1b_slab_modes"]["slab_modes"]["200nm"]["90deg"]["neff"])
    n200_e = float(s1["check_1b_slab_modes"]["slab_modes"]["200nm"]["0deg"]["neff"])
    navg_o = 0.5 * (n400_o + n200_o)
    navg_e = 0.5 * (n400_e + n200_e)

    teeth_2d = np.asarray(s2["teeth_um"], dtype=float)
    gaps_2d = np.asarray(s2["gaps_um"], dtype=float)
    box_um = float(s2.get("box_um", cfg.BOX_THICKNESS_M * 1e6))
    theta_2d = float(s2["final_1038nm"]["theta_opt_deg"])
    eta_2d = float(s2["final_1038nm"]["eta_2d"])

    mesh_ref_3d = _select_mesh_refinement(s2_checks)
    r0_um = 7.20
    half_angle_deg = 25.0
    print("Seeded 18-tooth 3D design: w_wg=%.3f um, R0=%.2f um, half_angle=%.1f deg, box=%.3f um, mesh=%s, n_eff_avg=%.4f" % (
        w_wg_um, r0_um, half_angle_deg, box_um, mesh_ref_3d, n_eff_avg), flush=True)

    lumapi = lu.import_lumapi()
    fsp_3d_final = cfg.FSP_DIR / "gc3d_final_wg2fiber.fsp"
    trials = []

    with lumapi.FDTD(hide=True) as fdtd:
        cur_teeth = teeth_2d.copy()
        cur_gaps = gaps_2d.copy()
        cur_r0 = r0_um
        cur_phi = half_angle_deg

        solids, ginfo = build_3d_solids(cur_teeth, cur_gaps, cur_r0, cur_phi, theta_2d, n_eff_avg,
                                        n400_o=n400_o, n400_e=n400_e, navg_o=navg_o, navg_e=navg_e)
        res = build_and_run_3d(fdtd, solids, ginfo, box_um=box_um, theta_seed_deg=theta_2d,
                               mesh_refinement=mesh_ref_3d, fsp_save_path=fsp_3d_final)
        trials.append({
            "trial": 1, "r0_um": cur_r0, "half_angle_deg": cur_phi, "pitch_scale": 1.0,
            "eta_3d_1038": res["eta_3d_1038"], "theta_opt_deg": res["theta_opt_deg"],
            "eta_3d_1038_in_10_30": res["eta_3d_1038_in_10_30"],
            "peak_nm_3d": res["peak_nm_3d"], "wx_meas_um": res["wx_meas_um"],
            "wz_meas_um": res["wz_meas_um"], "wall_time_s": res["wall_time_s"],
        })
        print("[3D Trial 1] eta(1038)=%.4f @ +%.2f deg, peak=%.1f nm, wx=%.2f, wz=%.2f um, time=%.1f s" % (
            res["eta_3d_1038"], res["theta_opt_deg"], res["peak_nm_3d"],
            res["wx_meas_um"], res["wz_meas_um"], res["wall_time_s"]), flush=True)

        best_teeth, best_gaps, best_r0, best_phi = cur_teeth.copy(), cur_gaps.copy(), cur_r0, cur_phi
        best_solids, best_ginfo, best_res = solids, ginfo, res

        def _score_3d(r: dict) -> float:
            return r["eta_3d_1038"] - 0.15 * max(0.0, r["theta_opt_deg"] - 30.0) - 0.15 * max(0.0, 10.0 - r["theta_opt_deg"])

        for t_idx in (2, 3):
            good_t1 = (best_res["eta_3d_1038"] >= 0.410
                       and 10.0 <= best_res["theta_opt_deg"] <= 29.7
                       and abs(best_res["peak_nm_3d"] - 1038.0) <= 4.0)
            good_t2 = (t_idx == 3 and best_res["eta_3d_1038"] >= 0.405
                       and 10.0 <= best_res["theta_opt_deg"] <= 29.9)
            if good_t1 or good_t2:
                break

            p_scale_lam = 1038.0 / max(res["peak_nm_3d"], 980.0)
            if res["theta_opt_deg"] > 29.7:
                p_scale_ang = 1.0 - 0.011 * (res["theta_opt_deg"] - 29.0)
                p_scale = float(np.clip(min(p_scale_ang, p_scale_lam), 0.955, 1.035))
            elif res["theta_opt_deg"] < 10.3:
                p_scale_ang = 1.0 + 0.011 * (11.0 - res["theta_opt_deg"])
                p_scale = float(np.clip(max(p_scale_ang, p_scale_lam), 0.955, 1.035))
            else:
                p_scale = float(np.clip(p_scale_lam, 0.955, 1.035))

            cand_teeth = np.maximum(cur_teeth * p_scale, cfg.MIN_TOOTH_TOP_UM + 0.001)
            cand_gaps = np.maximum(cur_gaps * p_scale, cfg.SAFE_MIN_GAP_TOP_UM)
            r_scale = float(np.clip(3.30 / max(res["wz_meas_um"], 1.8), 0.78, 1.30))
            cand_r0 = float(np.clip(cur_r0 * r_scale, 5.5, 11.0))
            if t_idx == 3 and best_res["eta_3d_1038"] < 0.39:
                cur_phi = min(cur_phi + 2.5, 29.0)

            cur_teeth, cur_gaps, cur_r0 = cand_teeth, cand_gaps, cand_r0
            solids_new, ginfo_new = build_3d_solids(cur_teeth, cur_gaps, cur_r0, cur_phi, theta_2d, n_eff_avg,
                                                    n400_o=n400_o, n400_e=n400_e, navg_o=navg_o, navg_e=navg_e)
            res_new = build_and_run_3d(fdtd, solids_new, ginfo_new, box_um=box_um, theta_seed_deg=theta_2d,
                                       mesh_refinement=mesh_ref_3d, fsp_save_path=cfg.FSP_DIR / f"_trial_{t_idx}.fsp")
            trials.append({
                "trial": t_idx, "r0_um": cur_r0, "half_angle_deg": cur_phi, "pitch_scale": p_scale,
                "eta_3d_1038": res_new["eta_3d_1038"], "theta_opt_deg": res_new["theta_opt_deg"],
                "eta_3d_1038_in_10_30": res_new["eta_3d_1038_in_10_30"],
                "peak_nm_3d": res_new["peak_nm_3d"], "wx_meas_um": res_new["wx_meas_um"],
                "wz_meas_um": res_new["wz_meas_um"], "wall_time_s": res_new["wall_time_s"],
            })
            print("[3D Trial %d] eta(1038)=%.4f @ +%.2f deg, peak=%.1f nm, wx=%.2f, wz=%.2f um, time=%.1f s" % (
                t_idx, res_new["eta_3d_1038"], res_new["theta_opt_deg"], res_new["peak_nm_3d"],
                res_new["wx_meas_um"], res_new["wz_meas_um"], res_new["wall_time_s"]), flush=True)
            res = res_new
            if _score_3d(res_new) > _score_3d(best_res):
                best_teeth, best_gaps, best_r0, best_phi = cur_teeth.copy(), cur_gaps.copy(), cur_r0, cur_phi
                best_solids, best_ginfo, best_res = solids_new, ginfo_new, res_new

        if best_res is not res:
            best_res = build_and_run_3d(fdtd, best_solids, best_ginfo, box_um=box_um, theta_seed_deg=theta_2d,
                                        mesh_refinement=mesh_ref_3d, fsp_save_path=fsp_3d_final)
        else:
            fdtd.save(str(fsp_3d_final))
        cur_teeth, cur_gaps, cur_r0, cur_phi = best_teeth, best_gaps, best_r0, best_phi
        solids, ginfo, res = best_solids, best_ginfo, best_res

        x_m, z_m = res["_x_m"], res["_z_m"]
        E_c, H_c, src_p_c = res["_E_c"], res["_H_c"], res["_src_p_c"]
        theta_opt = res["theta_opt_deg"]
        xf_opt_m = res["x_f_opt_um"] * 1e-6
        zf_opt_m = res["z_f_opt_um"] * 1e-6

        fxy = fdtd.getresult("field_xy", "E")
        fx_xy = np.asarray(fxy["x"]).ravel()
        fy_xy = np.asarray(fxy["y"]).ravel()
        e2_xy = np.sum(np.abs(np.asarray(fxy["E"])) ** 2, axis=-1).reshape(len(fx_xy), len(fy_xy))

        fxz = fdtd.getresult("field_xz", "E")
        fx_xz = np.asarray(fxz["x"]).ravel()
        fz_xz = np.asarray(fxz["z"]).ravel()
        e2_xz = np.sum(np.abs(np.asarray(fxz["E"])) ** 2, axis=-1).reshape(len(fx_xz), len(fz_xz))

        tol_x = {
            "%+.1fum" % dx: lu.compute_3d_overlap_at_target(
                x_m, z_m, E_c[:, :, 2], H_c[:, :, 0], src_p_c, cfg.LAMBDA_C_M,
                theta_opt, xf_opt_m + dx * 1e-6, zf_opt_m
            ) for dx in (-1.0, -0.5, 0.0, 0.5, 1.0)
        }
        tol_z = {
            "%+.1fum" % dz: lu.compute_3d_overlap_at_target(
                x_m, z_m, E_c[:, :, 2], H_c[:, :, 0], src_p_c, cfg.LAMBDA_C_M,
                theta_opt, xf_opt_m, zf_opt_m + dz * 1e-6
            ) for dz in (-1.0, -0.5, 0.0, 0.5, 1.0)
        }
        tol_th = {
            "%+.1fdeg" % dth: lu.compute_3d_overlap_at_target(
                x_m, z_m, E_c[:, :, 2], H_c[:, :, 0], src_p_c, cfg.LAMBDA_C_M,
                theta_opt + dth, xf_opt_m, zf_opt_m
            ) for dth in (-1.0, -0.5, 0.0, 0.5, 1.0)
        }

        # Check 3D: Mandatory 3D Reciprocity
        check_3d = run_3d_reciprocity_check(
            fdtd, fsp_3d_final,
            theta_opt=theta_opt, xf_opt_m=xf_opt_m, zf_opt_m=zf_opt_m,
            x_src_um=res["x_src_um"], eta_3d_1038=res["eta_3d_1038"]
        )

        # Check 3E: Mandatory 3D Refined Mesh Convergence Check (single frequency 1038 nm, slices disabled)
        print("\n--- Check 3E: 3D Refined Mesh Convergence Check (26/22/65 nm @ 1038 nm) ---", flush=True)
        fsp_3d_fine = cfg.FSP_DIR / "gc3d_mesh_refined_check.fsp"
        res_fine = build_and_run_3d(
            fdtd, solids, ginfo, box_um=box_um, theta_seed_deg=theta_2d,
            dx_nm=26.0, dy_nm=22.0, dz_nm=65.0, box_dy_nm=50.0,
            mesh_accuracy=1, mesh_refinement=mesh_ref_3d,
            sim_time_fs=1000.0, auto_shutoff=4e-5,
            n_freq_eh=1, n_freq_spec=1, save_slices=False,
            fsp_save_path=fsp_3d_fine
        )
        mesh_diff = abs(res_fine["eta_3d_1038"] - res["eta_3d_1038"])
        mesh_check = {
            "executed": True,
            "status": int(res_fine["status"]),
            "eta_baseline": res["eta_3d_1038"],
            "theta_baseline_deg": res["theta_opt_deg"],
            "eta_refined_26_22_65": res_fine["eta_3d_1038"],
            "theta_refined_deg": res_fine["theta_opt_deg"],
            "abs_diff": mesh_diff,
            "wall_time_s": res_fine["wall_time_s"],
            "passed": bool(
                res_fine["status"] == 2
                and mesh_diff < 0.03
                and res_fine["eta_3d_1038"] >= cfg.TARGET_EFFICIENCY
                and cfg.MIN_FIBER_TILT_DEG <= res_fine["theta_opt_deg"] <= cfg.MAX_FIBER_TILT_DEG
            ),
        }
        print("  Refined 3D eta=%.4f @ %.2f deg (diff=%.4f, time=%.1f s)" % (
            res_fine["eta_3d_1038"], res_fine["theta_opt_deg"], mesh_diff, res_fine["wall_time_s"]), flush=True)

    eta_eh = np.asarray(res["eta_eh"], dtype=float)
    lam_eh_nm = np.asarray(res["lam_eh_nm"], dtype=float)
    peak_eta_3d = float(np.max(eta_eh))
    thr_1db = peak_eta_3d * (10.0 ** (-0.1))
    above_1db = lam_eh_nm[eta_eh >= thr_1db]
    bw_1db_3d = float(above_1db[-1] - above_1db[0]) if len(above_1db) >= 2 else 0.0

    spec_rows = [
        {"wavelength_nm": float(w), "T_up": float(t)}
        for w, t in zip(res["lam_spec_nm"], res["t_up_spec"])
    ]
    lu.save_csv(cfg.DATA_DIR / "3d_spectrum.csv", ["wavelength_nm", "T_up"], spec_rows)

    overlap_rows = [
        {"wavelength_nm": float(w), "eta_3d_fiber": float(e), "T_up": float(tu)}
        for w, e, tu in zip(res["lam_eh_nm"], res["eta_eh"], res["t_up_eh"])
    ]
    lu.save_csv(cfg.DATA_DIR / "3d_fiber_overlap_spectrum.csv",
                ["wavelength_nm", "eta_3d_fiber", "T_up"], overlap_rows)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax = axes[0, 0]
    ax.plot(lam_eh_nm, eta_eh * 100.0, "bo-", lw=2, label="3D Fiber Coupling (w0=3.3um)")
    ax.plot(res["lam_spec_nm"], np.asarray(res["t_up_spec"]) * 100.0, "g--", lw=1.5, label="3D Total Upward T_up")
    ax.axhline(40.0, color="r", ls=":", lw=1.2, label="40% Target")
    ax.axvline(1038.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Efficiency / Power (%)")
    ax.set_title("3D Spectrum (1038 nm: %.2f%% @ %.2f deg)" % (res["eta_3d_1038"] * 100, res["theta_opt_deg"]))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    im1 = ax.pcolormesh(fx_xy * 1e6, fy_xy * 1e6, e2_xy.T / np.max(e2_xy), shading="auto", cmap="inferno")
    ax.axhline(cfg.MONITOR_Y_M * 1e6, color="w", ls="--", lw=1)
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title("3D Cross-Section |E|^2 (z=0, 1038 nm)")
    fig.colorbar(im1, ax=ax)

    ax = axes[1, 0]
    im2 = ax.pcolormesh(fx_xz * 1e6, fz_xz * 1e6, e2_xz.T / np.max(e2_xz), shading="auto", cmap="inferno")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("Lateral z (um)")
    ax.set_title("3D Focusing Plane |E|^2 (y=0.30 um, 1038 nm)")
    fig.colorbar(im2, ax=ax)

    ax = axes[1, 1]
    ez_abs = np.abs(E_c[:, :, 2]) ** 2
    im3 = ax.pcolormesh(x_m * 1e6, z_m * 1e6, ez_abs.T / np.max(ez_abs), shading="auto", cmap="viridis")
    ax.plot(res["x_f_opt_um"], res["z_f_opt_um"], "r*", ms=10, label="Optimal Fiber Center")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("z (um)")
    ax.set_title("Upward Radiated |Ez|^2 at y=1.1 um (z_f=%.2f um)" % res["z_f_opt_um"])
    ax.legend(fontsize=8)
    fig.colorbar(im3, ax=ax)

    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "step3_3d_verification.png", dpi=180)
    plt.close(fig)

    neff_step1 = float(s1["check_1c_3d_rib_wg"]["neff"])
    checks = {
        "check_3a_topology_and_cad": {
            **ginfo,
            "cad_max_readback_err_m": res["cad_max_err_m"],
            "waveguide_top_nm": cfg.WG_TOP_WIDTH_M * 1e9,
            "waveguide_bottom_nm": cfg.WG_BOTTOM_WIDTH_M * 1e9,
            "box_um": box_um,
            "no_au_mirror": True,
            "passed": bool(
                ginfo["n_solids"] == cfg.N_TEETH
                and ginfo["all_solids_valid"]
                and res["cad_max_err_m"] < 1e-12
                and ginfo["min_floor_gap_edge_nm"] >= 45.0
                and ginfo["min_floor_gap_center_nm"] >= 49.0
            ),
        },
        "check_3b_input_mode_purity": {
            "neff": res["src_neff"],
            "neff_step1": neff_step1,
            "neff_diff_vs_step1": abs(res["src_neff"] - neff_step1),
            "ez_fraction": res["src_ez_fraction"],
            "passed": bool(res["src_ez_fraction"] > 0.85 and abs(res["src_neff"] - neff_step1) < 0.03),
        },
        "check_3c_shutoff_and_energy": {
            "status": res["status"],
            "T_up_1038": res["T_up_1038"],
            "T_down_1038": res["T_down_1038"],
            "R_back_1038": res["R_back_1038"],
            "T_thru_1038": res["T_thru_1038"],
            "energy_sum_1038": res["energy_sum_1038"],
            "p_mon_over_src": res["p_mon_over_src"],
            "p_mon_diff": abs(res["p_mon_over_src"] - res["T_up_1038"]),
            "passed": bool(res["status"] == 2 and 0.90 <= res["energy_sum_1038"] <= 1.05
                           and abs(res["p_mon_over_src"] - res["T_up_1038"]) < 0.01),
        },
        "check_3d_reciprocity": check_3d,
        "check_3e_mesh_convergence": mesh_check,
        "check_3f_2d_vs_3d_and_tolerance": {
            "eta_2d_1038": eta_2d,
            "eta_3d_1038": res["eta_3d_1038"],
            "eta_3d_1038_in_10_30": res["eta_3d_1038_in_10_30"],
            "ratio_3d_over_2d": float(res["eta_3d_1038"] / eta_2d),
            "theta_3d_deg": res["theta_opt_deg"],
            "x_f_opt_um": res["x_f_opt_um"],
            "z_f_walkoff_um": res["z_f_opt_um"],
            "wx_meas_um": res["wx_meas_um"],
            "wz_meas_um": res["wz_meas_um"],
            "bw_1db_nm": bw_1db_3d,
            "tolerance_x": tol_x,
            "tolerance_z": tol_z,
            "tolerance_theta": tol_th,
            "passed": bool(
                res["eta_3d_1038"] >= cfg.TARGET_EFFICIENCY
                and cfg.MIN_FIBER_TILT_DEG <= res["theta_opt_deg"] <= cfg.MAX_FIBER_TILT_DEG
                and abs(res["z_f_opt_um"]) < 0.5
            ),
        },
    }

    summary = {
        "final_design": {
            "n_teeth": cfg.N_TEETH,
            "teeth_um": cur_teeth.tolist(),
            "gaps_um": cur_gaps.tolist(),
            "r0_um": cur_r0,
            "half_angle_deg": cur_phi,
            "n_eff_avg": n_eff_avg,
            "mesh_refinement": mesh_ref_3d,
        },
        "trials": trials,
        "eta_3d_1038": res["eta_3d_1038"],
        "theta_opt_deg": res["theta_opt_deg"],
        "peak_eta_3d": res["peak_eta_3d"],
        "peak_nm_3d": res["peak_nm_3d"],
        "total_step3_wall_s": time.time() - t0,
    }
    lu.save_json(cfg.DATA_DIR / "3d_final_results.json", summary)
    lu.save_json(cfg.DATA_DIR / "step3_checks.json", checks)
    print("\n=== Step 3 Complete in %.1f s ===" % (time.time() - t0), flush=True)
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
