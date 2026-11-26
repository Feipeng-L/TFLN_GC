"""Step 2 Adjoint: 2D Maxwell boundary-perturbation Hybrid (L-BFGS-B + Fine Adam) optimization of 18 teeth + 17 gaps."""

import argparse
import json
import math
import time
from typing import Tuple
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import lumerical_utils as lu
import step2_2d_optimize as s2

N_TEETH = cfg.N_TEETH          # 18
N_TRENCHES = cfg.N_TRENCHES    # 17
THETA_TARGET_DEG = 28.8        # Window 2 target (matches conformal0 3D peak <= 30.0 deg)
ANCHOR_TOOTH0_UM = 0.350


def widths_to_edges(teeth_um: np.ndarray, gaps_um: np.ndarray) -> np.ndarray:
    """Convert (18 teeth, 17 gaps) into 35 sorted top-corner edge positions b_0..b_34 in um."""
    widths = np.empty(2 * len(teeth_um) - 1, dtype=float)
    widths[0::2] = teeth_um
    widths[1::2] = gaps_um
    return np.cumsum(widths)


def setup_adjoint_2d(fdtd, theta_target_deg: float = THETA_TARGET_DEG,
                     x_f_um: float = 4.60, box_um: float = 4.70):
    """Build reusable 18-tooth 2D PVA project with waveguide source, adjoint fiber source, and fine sidewall monitor."""
    s2.setup_2d_base(fdtd, n_freq=1, save_field_xy=False, dx_nm=20.0,
                     mesh_refinement="precise volume average",
                     sim_time_fs=1800.0, auto_shutoff=1e-5,
                     lam_eval_m=cfg.LAMBDA_C_M, box_um=box_um)
    fdtd.switchtolayout()
    fdtd.setnamed("grating_up", "x min", -2.5e-6)
    fdtd.setnamed("grating_up", "x max", 21.0e-6)
    for mname in ("wg_refl", "wg_through", "down_loss", "field_xy"):
        fdtd.setnamed(mname, "enabled", False)

    fdtd.addgaussian(name="fiber_src", injection_axis="y-axis", direction="Backward",
                     x=float(x_f_um) * 1e-6, x_span=15.0e-6, y=cfg.MONITOR_Y_M,
                     waist_radius_w0=cfg.FIBER_WAIST_W0_M, distance_from_waist=0.0,
                     angle_theta=-float(theta_target_deg), polarization_angle=90.0)
    fdtd.setnamed("fiber_src", "enabled", False)

    fdtd.addpower(name="adj_field", monitor_type="2D Z-normal", z=0.0,
                  x_min=-0.2e-6, x_max=18.0e-6, y_min=0.18e-6, y_max=0.42e-6,
                  override_global_monitor_settings=True, frequency_points=1)


def _optimize_xf_1d(x_m: np.ndarray, ez: np.ndarray, hx: np.ndarray,
                    p_src: float, lam_c: float, theta_deg: float,
                    xf_center_um: float) -> Tuple[float, complex, float, float]:
    """Exact 1D analytical fiber position optimization on extracted upward radiation field."""
    wx = lu._trapz_weights(x_m)
    lo = max(2.0, float(xf_center_um) - 1.5)
    hi = min(10.5, float(xf_center_um) + 1.5)

    def _eval_xf(xf_um_val: float) -> Tuple[float, complex, float]:
        ez2, hx2 = lu.gaussian_beam_2d_te(x_m, xf_um_val * 1e-6, theta_deg, cfg.FIBER_WAIST_W0_M, lam_c)
        p2 = 0.5 * float(np.sum(wx * np.real(ez2 * np.conj(hx2))))
        o_fwd = complex(0.25 * np.sum(wx * (ez * np.conj(hx2) + np.conj(ez2) * hx)))
        eta = float((abs(o_fwd) ** 2) / (p_src * p2))
        return eta, o_fwd, p2

    best_eta = -1.0
    best_tuple = (0.0, 0.0j, 1.0, float(xf_center_um))
    for xf in np.linspace(lo, hi, 61):
        eta, o_fwd, p2 = _eval_xf(float(xf))
        if eta > best_eta:
            best_eta = eta
            best_tuple = (eta, o_fwd, p2, float(xf))

    xf_c = best_tuple[3]
    for xf in np.linspace(max(2.0, xf_c - 0.15), min(10.5, xf_c + 0.15), 41):
        eta, o_fwd, p2 = _eval_xf(float(xf))
        if eta > best_eta:
            best_eta = eta
            best_tuple = (eta, o_fwd, p2, float(xf))
    return best_tuple


def _compute_forward_overlap_and_dxf(x_m: np.ndarray, ez: np.ndarray, hx: np.ndarray,
                                     p_src: float, lam_c: float,
                                     theta_deg: float, x_f_um: float) -> Tuple[float, complex, float, float]:
    """Return (eta, O_fwd, p2, d_eta / d_xf_um) at fixed (theta_deg, x_f_um)."""
    wx = lu._trapz_weights(x_m)
    xf_m = float(x_f_um) * 1e-6
    ez2, hx2 = lu.gaussian_beam_2d_te(x_m, xf_m, theta_deg, cfg.FIBER_WAIST_W0_M, lam_c)
    p2 = 0.5 * float(np.sum(wx * np.real(ez2 * np.conj(hx2))))
    o_fwd = complex(0.25 * np.sum(wx * (ez * np.conj(hx2) + np.conj(ez2) * hx)))
    eta = float((abs(o_fwd) ** 2) / (p_src * p2))

    d_um = 0.001
    ez_p, hx_p = lu.gaussian_beam_2d_te(x_m, (x_f_um + d_um) * 1e-6, theta_deg, cfg.FIBER_WAIST_W0_M, lam_c)
    p2_p = 0.5 * float(np.sum(wx * np.real(ez_p * np.conj(hx_p))))
    o_p = complex(0.25 * np.sum(wx * (ez * np.conj(hx_p) + np.conj(ez_p) * hx)))
    eta_p = float((abs(o_p) ** 2) / (p_src * p2_p))

    ez_m, hx_m = lu.gaussian_beam_2d_te(x_m, (x_f_um - d_um) * 1e-6, theta_deg, cfg.FIBER_WAIST_W0_M, lam_c)
    p2_m = 0.5 * float(np.sum(wx * np.real(ez_m * np.conj(hx_m))))
    o_m = complex(0.25 * np.sum(wx * (ez * np.conj(hx_m) + np.conj(ez_m) * hx)))
    eta_m = float((abs(o_m) ** 2) / (p_src * p2_m))

    d_eta_dxf = (eta_p - eta_m) / (2.0 * d_um)
    return eta, o_fwd, p2, float(d_eta_dxf)


def run_forward_and_adjoint(fdtd, teeth_um: np.ndarray, gaps_um: np.ndarray,
                            x_f_um: float, box_um: float,
                            theta_deg: float = THETA_TARGET_DEG,
                            need_adjoint: bool = True,
                            auto_xf: bool = False) -> dict:
    """Run forward (and optionally adjoint) 2D PVA simulation and compute sidewall integrals I_m."""
    verts, _ = lu.build_2d_grating_polygon(teeth_um, gaps_um, x0_um=0.0, x_begin_um=-8.0, x_end_um=27.0)
    work_fwd = cfg.FSP_DIR / "_work_adj_fwd.fsp"
    work_adj = cfg.FSP_DIR / "_work_adj_adj.fsp"

    fdtd.switchtolayout()
    s2.update_box_height(fdtd, box_um)
    fdtd.setnamed("grating_poly", "vertices", verts)
    fdtd.setnamed("source", "enabled", True)
    fdtd.setnamed("fiber_src", "enabled", False)
    fdtd.setnamed("grating_up", "enabled", True)
    fdtd.setnamed("adj_field", "enabled", bool(need_adjoint))
    lu.run_cpu_fdtd(fdtd, work_fwd)

    t_ds = fdtd.getresult("grating_up", "T")
    lam_c = float(np.asarray(t_ds["lambda"]).ravel()[0])
    f_c = lu.C0 / lam_c
    p_src_fwd = float(np.real(fdtd.sourcepower(f_c)))
    eh = fdtd.getresult("grating_up", "E")
    hh = fdtd.getresult("grating_up", "H")
    x_m = np.asarray(eh["x"]).ravel()
    ez_up = np.asarray(eh["E"]).reshape(len(x_m), 3)[:, 2]
    hx_up = np.asarray(hh["H"]).reshape(len(x_m), 3)[:, 0]

    if auto_xf:
        eta, o_fwd, p2, xf_used = _optimize_xf_1d(x_m, ez_up, hx_up, p_src_fwd, lam_c, theta_deg, x_f_um)
        d_eta_dxf = 0.0
    else:
        eta, o_fwd, p2, d_eta_dxf = _compute_forward_overlap_and_dxf(
            x_m, ez_up, hx_up, p_src_fwd, lam_c, theta_deg, x_f_um
        )
        xf_used = float(x_f_um)
    t_up = float(np.asarray(t_ds["T"]).ravel()[0])

    if not need_adjoint:
        return {"eta": eta, "t_up": t_up, "x_f_um": xf_used, "d_eta_dxf": d_eta_dxf}

    af_f = fdtd.getresult("adj_field", "E")
    ax_um = np.asarray(af_f["x"]).ravel() * 1e6
    ay_um = np.asarray(af_f["y"]).ravel() * 1e6
    ez_fwd_grid = np.asarray(af_f["E"]).reshape(len(ax_um), len(ay_um), 3)[:, :, 2]

    fdtd.switchtolayout()
    fdtd.setnamed("source", "enabled", False)
    fdtd.setnamed("fiber_src", "enabled", True)
    fdtd.setnamed("fiber_src", "x", xf_used * 1e-6)
    fdtd.setnamed("fiber_src", "angle theta", -float(theta_deg))
    fdtd.setnamed("grating_up", "enabled", False)
    fdtd.setnamed("adj_field", "enabled", True)
    lu.run_cpu_fdtd(fdtd, work_adj)

    p_src_adj = float(np.real(fdtd.sourcepower(f_c)))
    af_a = fdtd.getresult("adj_field", "E")
    ez_adj_grid = np.asarray(af_a["E"]).reshape(len(ax_um), len(ay_um), 3)[:, :, 2]

    interp_fwd = RegularGridInterpolator((ax_um, ay_um), ez_fwd_grid, method="linear",
                                         bounds_error=False, fill_value=None)
    interp_adj = RegularGridInterpolator((ax_um, ay_um), ez_adj_grid, method="linear",
                                         bounds_error=False, fill_value=None)

    y_samp = np.linspace(0.20, 0.40, 21)
    edges_um = widths_to_edges(teeth_um, gaps_um)
    tan30 = math.tan(math.radians(cfg.SIDEWALL_ANGLE_DEG))
    norm_scale = 1.0 / math.sqrt(max(p_src_fwd * p_src_adj * p2, 1e-30))

    raw_integrals = np.empty(len(edges_um), dtype=complex)
    for m, b_m in enumerate(edges_um):
        s_m = 1.0 if (m % 2 == 0) else -1.0
        x_wall = b_m + s_m * (0.40 - y_samp) * tan30
        pts = np.column_stack([x_wall, y_samp])
        ef = interp_fwd(pts)
        ea = interp_adj(pts)
        raw_integrals[m] = complex(s_m * np.trapz(ef * ea, y_samp)) * norm_scale

    return {
        "eta": eta,
        "t_up": t_up,
        "x_f_um": xf_used,
        "o_fwd": o_fwd,
        "p2": p2,
        "p_src_fwd": p_src_fwd,
        "p_src_adj": p_src_adj,
        "d_eta_dxf": d_eta_dxf,
        "raw_integrals": raw_integrals,
        "edges_um": edges_um,
    }


def _edges_to_widths(edges_um: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Invert cumulative top-corner edges back to (teeth_um, gaps_um)."""
    widths = np.empty_like(edges_um)
    widths[0] = edges_um[0]
    widths[1:] = np.diff(edges_um)
    return widths[0::2], widths[1::2]


def check_2g_calibrate_and_verify(fdtd, teeth0: np.ndarray, gaps0: np.ndarray,
                                  xf0: float, box0: float,
                                  theta_target_deg: float) -> Tuple[complex, dict]:
    """Calibrate purely imaginary Maxwell scalar 1j*c on m in (1, 2) and cross-validate on (1, 2, 3, 6, 14)."""
    print("\n--- Check 2G: Finite-Difference Adjoint Gradient Verification ---", flush=True)
    base = run_forward_and_adjoint(fdtd, teeth0, gaps0, xf0, box0, theta_target_deg, need_adjoint=True, auto_xf=False)
    edges0 = base["edges_um"]
    o_fwd = base["o_fwd"]
    raw_i = base["raw_integrals"]
    eps_um = 0.008
    test_edges = (1, 2, 3, 6, 14)

    fd_slopes = {}
    for m in test_edges:
        vals = []
        for sgn in (1.0, -1.0):
            ep = edges0.copy()
            ep[m] += sgn * eps_um
            tp, gp = _edges_to_widths(ep)
            rp = run_forward_and_adjoint(fdtd, tp, gp, xf0, box0, theta_target_deg, need_adjoint=False, auto_xf=False)
            vals.append(rp["eta"])
        fd_slopes[m] = float((vals[0] - vals[1]) / (2.0 * eps_um))

    fit_edges = (1, 2)
    z_fit = np.array([np.conj(o_fwd) * raw_i[m] for m in fit_edges], dtype=complex)
    im_neg = -np.imag(z_fit)
    y_fd = np.array([fd_slopes[m] for m in fit_edges], dtype=float)
    c_val = float(np.sum(im_neg * y_fd) / max(np.sum(im_neg ** 2), 1e-30))
    alpha_cal = complex(0.0, c_val)

    adj_slopes = {m: float(np.real(alpha_cal * np.conj(o_fwd) * raw_i[m])) for m in test_edges}
    v_fd = np.array([fd_slopes[m] for m in test_edges])
    v_adj = np.array([adj_slopes[m] for m in test_edges])
    cos_sim = float(np.dot(v_fd, v_adj) / (np.linalg.norm(v_fd) * np.linalg.norm(v_adj) + 1e-30))
    sign_match = bool(all(np.sign(fd_slopes[m]) == np.sign(adj_slopes[m]) for m in test_edges if abs(fd_slopes[m]) > 1e-4))
    unseen_edges = (3, 6, 14)
    max_unseen_rel_err = max(abs(adj_slopes[m] - fd_slopes[m]) / max(abs(fd_slopes[m]), 1e-6) for m in unseen_edges)

    grad_check = {
        "n_teeth": N_TEETH,
        "box_um": box0,
        "theta_target_deg": theta_target_deg,
        "eps_um": eps_um,
        "alpha_cal_real": float(np.real(alpha_cal)),
        "alpha_cal_imag": float(np.imag(alpha_cal)),
        "edges_tested": {
            str(m): {"fd_d_eta_per_um": fd_slopes[m], "adj_d_eta_per_um": adj_slopes[m]}
            for m in test_edges
        },
        "cosine_similarity": cos_sim,
        "max_unseen_rel_err": float(max_unseen_rel_err),
        "all_signs_matched": sign_match,
        "passed": bool(cos_sim > 0.98 and sign_match),
    }
    lu.save_json(cfg.DATA_DIR / "2d_adjoint_grad_check.json", grad_check)
    print("  FD slopes %s:     " % (test_edges,), [round(fd_slopes[m], 4) for m in test_edges], flush=True)
    print("  Adjoint slopes %s:" % (test_edges,), [round(adj_slopes[m], 4) for m in test_edges], flush=True)
    print("  alpha_cal=%.4e j, cos_sim=%.5f, all_signs=%s, passed=%s" % (
        c_val, cos_sim, sign_match, grad_check["passed"]), flush=True)
    if not grad_check["passed"]:
        raise RuntimeError("Check 2G Adjoint gradient check failed: %s" % grad_check)
    return alpha_cal, grad_check


def run_lbfgsb_stage(fdtd, x_init: np.ndarray, bounds: list, box_um: float,
                     theta_target_deg: float, alpha_cal: complex, history: list, best_state: dict,
                     stage_name: str, maxiter: int = 22, maxfun: int = 26) -> None:
    """Stage 1: Scaled L-BFGS-B (20 nm units) across 35 active DOFs with consistent analytical d_eta/d_xf."""
    SCALE = 0.02
    cache = {}
    bounds_u = [(lo / SCALE, hi / SCALE) for lo, hi in bounds]

    def _unpack(vec):
        v = np.clip(np.asarray(vec, dtype=float), [b[0] for b in bounds], [b[1] for b in bounds])
        v[0] = ANCHOR_TOOTH0_UM
        return v[:N_TEETH], v[N_TEETH:2 * N_TEETH - 1], float(v[-1]), v

    def fun_and_grad(u_vec):
        t, g, xf, v = _unpack(np.asarray(u_vec, dtype=float) * SCALE)
        key = tuple(np.round(v, 7))
        if key in cache:
            return cache[key]
        res = run_forward_and_adjoint(fdtd, t, g, xf, box_um, theta_target_deg, need_adjoint=True, auto_xf=False)
        g_b = np.real(alpha_cal * np.conj(res["o_fwd"]) * res["raw_integrals"])
        grad_p = np.cumsum(g_b[::-1])[::-1]
        grad_vec = np.empty(2 * N_TEETH, dtype=float)
        grad_vec[:N_TEETH] = grad_p[0::2]
        grad_vec[N_TEETH:2 * N_TEETH - 1] = grad_p[1::2]
        grad_vec[0] = 0.0
        grad_vec[-1] = res["d_eta_dxf"]

        eta = float(res["eta"])
        history.append({
            "eval": len(history) + 1, "stage": stage_name, "eta_2d": eta,
            "t_up": float(res["t_up"]), "x_f_um": xf, "box_um": box_um,
            "grad_norm": float(np.linalg.norm(grad_vec)),
        })
        is_best = eta > best_state["eta"]
        if is_best:
            best_state.update({
                "eta": eta, "teeth": t.copy(), "gaps": g.copy(),
                "x_f_um": xf, "box_um": box_um, "t_up": float(res["t_up"]),
            })
            lu.save_json(cfg.DATA_DIR / "2d_adjoint_checkpoint.json", {
                "teeth_um": best_state["teeth"].tolist(),
                "gaps_um": best_state["gaps"].tolist(),
                "box_um": float(best_state["box_um"]),
                "x_f_um": float(best_state["x_f_um"]),
                "eta_2d_pva": float(best_state["eta"]),
                "t_up": float(best_state["t_up"]),
                "eval": len(history),
            })
        lu.save_csv(cfg.DATA_DIR / "2d_adjoint_history.csv", list(history[0].keys()), history)
        tag = "NEW BEST" if is_best else "step    "
        print("  [%s #%02d] %s eta=%.4f @ +%.1f deg, xf=%.3f, T_up=%.4f" % (
            stage_name, len(history), tag, eta, theta_target_deg, xf, res["t_up"]), flush=True)
        out = (-eta, -(grad_vec * SCALE))
        cache[key] = out
        return out

    minimize(fun_and_grad, np.asarray(x_init, dtype=float) / SCALE, method="L-BFGS-B", jac=True, bounds=bounds_u,
             options={"maxiter": int(maxiter), "maxfun": int(maxfun), "ftol": 1e-8, "gtol": 1e-5})


def run_adam_stage(fdtd, teeth_init: np.ndarray, gaps_init: np.ndarray, xf_init: float,
                   box_um: float, theta_target_deg: float, alpha_cal: complex,
                   history: list, best_state: dict, stage_name: str,
                   n_iters: int = 14, lr_start: float = 0.0022, lr_end: float = 0.0005) -> None:
    """Stage 2: Fine Adam polish with small 4 nm max step clamp and exact 1D x_f update."""
    n_t_act = N_TEETH - 1
    w = np.concatenate([teeth_init[1:], gaps_init]).astype(float)
    lo = np.concatenate([np.full(n_t_act, cfg.MIN_TOOTH_TOP_UM + 0.001), np.full(N_TRENCHES, cfg.SAFE_MIN_GAP_TOP_UM)])
    hi = np.concatenate([np.full(n_t_act, cfg.MAX_TOOTH_TOP_UM), np.full(N_TRENCHES, cfg.MAX_GAP_TOP_UM)])
    w = np.clip(w, lo, hi)
    xf_cur = float(xf_init)

    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1, beta2, eps = 0.85, 0.99, 1e-8

    for it in range(1, n_iters + 1):
        t_cur = np.concatenate([[ANCHOR_TOOTH0_UM], w[:n_t_act]])
        g_cur = w[n_t_act:]
        res = run_forward_and_adjoint(fdtd, t_cur, g_cur, xf_cur, box_um, theta_target_deg, need_adjoint=True, auto_xf=True)
        xf_cur = float(res["x_f_um"])

        g_b = np.real(alpha_cal * np.conj(res["o_fwd"]) * res["raw_integrals"])
        grad_p = np.cumsum(g_b[::-1])[::-1]
        grad_w = np.concatenate([grad_p[0::2][1:], grad_p[1::2]])

        eta = float(res["eta"])
        history.append({
            "eval": len(history) + 1, "stage": stage_name, "eta_2d": eta,
            "t_up": float(res["t_up"]), "x_f_um": xf_cur, "box_um": box_um,
            "grad_norm": float(np.linalg.norm(grad_w)),
        })
        is_best = eta > best_state["eta"]
        if is_best:
            best_state.update({
                "eta": eta, "teeth": t_cur.copy(), "gaps": g_cur.copy(),
                "x_f_um": xf_cur, "box_um": box_um, "t_up": float(res["t_up"]),
            })
            lu.save_json(cfg.DATA_DIR / "2d_adjoint_checkpoint.json", {
                "teeth_um": best_state["teeth"].tolist(),
                "gaps_um": best_state["gaps"].tolist(),
                "box_um": float(best_state["box_um"]),
                "x_f_um": float(best_state["x_f_um"]),
                "eta_2d_pva": float(best_state["eta"]),
                "t_up": float(best_state["t_up"]),
                "eval": len(history),
            })
        lu.save_csv(cfg.DATA_DIR / "2d_adjoint_history.csv", list(history[0].keys()), history)
        tag = "NEW BEST" if is_best else "step    "
        print("  [%s #%02d] %s eta=%.4f @ +%.1f deg, xf=%.3f, T_up=%.4f" % (
            stage_name, len(history), tag, eta, theta_target_deg, xf_cur, res["t_up"]), flush=True)

        if it == n_iters:
            break

        m = beta1 * m + (1.0 - beta1) * grad_w
        v = beta2 * v + (1.0 - beta2) * (grad_w ** 2)
        m_hat = m / (1.0 - beta1 ** it)
        v_hat = v / (1.0 - beta2 ** it)
        lr_t = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * (it - 1) / max(n_iters - 1, 1)))
        step_w = np.clip(lr_t * m_hat / (np.sqrt(v_hat) + eps), -0.004, 0.004)
        w = np.clip(w + step_w, lo, hi)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recheck-grad", action="store_true",
                        help="Re-run Check 2G FD calibration even if valid 2d_adjoint_grad_check.json exists")
    parser.add_argument("--theta-target", type=float, default=THETA_TARGET_DEG,
                        help="Target 2D PVA coupling angle (deg)")
    args = parser.parse_args()
    theta_target_deg = float(args.theta_target)

    t0 = time.time()
    print("=== Step 2 Adjoint (Hybrid L-BFGS-B + Fine Adam): 18-Tooth 2D Optimization (+%.1f deg PVA) ===" % theta_target_deg, flush=True)
    seed_data = json.loads((cfg.DATA_DIR / "2d_optimized_design.json").read_text(encoding="utf-8"))
    teeth0 = np.clip(np.asarray(seed_data["teeth_um"], dtype=float), cfg.MIN_TOOTH_TOP_UM + 0.001, cfg.MAX_TOOTH_TOP_UM)
    teeth0[0] = ANCHOR_TOOTH0_UM
    gaps0 = np.clip(np.asarray(seed_data["gaps_um"], dtype=float), cfg.SAFE_MIN_GAP_TOP_UM, cfg.MAX_GAP_TOP_UM)
    box0 = float(cfg.BOX_THICKNESS_M * 1e6)
    xf0 = float(seed_data.get("adjoint_best", seed_data.get("best_single_lambda", {})).get("x_f_um", 4.60))
    xf0 = float(np.clip(xf0, 2.5, 10.0))

    bounds = (
        [(ANCHOR_TOOTH0_UM, ANCHOR_TOOTH0_UM)]
        + [(cfg.MIN_TOOTH_TOP_UM + 0.001, cfg.MAX_TOOTH_TOP_UM)] * (N_TEETH - 1)
        + [(cfg.SAFE_MIN_GAP_TOP_UM, cfg.MAX_GAP_TOP_UM)] * N_TRENCHES
        + [(2.5, 10.0)]
    )

    lumapi = lu.import_lumapi()
    history = []
    best_state = {"eta": -1.0, "teeth": teeth0.copy(), "gaps": gaps0.copy(), "x_f_um": xf0, "box_um": box0, "t_up": 0.0}

    gc_path = cfg.DATA_DIR / "2d_adjoint_grad_check.json"
    alpha_cal = None
    if (not args.recheck_grad) and gc_path.is_file():
        gc = json.loads(gc_path.read_text(encoding="utf-8"))
        if (gc.get("passed", False)
                and int(gc.get("n_teeth", 0)) == N_TEETH
                and abs(float(gc.get("box_um", 0.0)) - box0) < 1e-4
                and abs(float(gc.get("theta_target_deg", 0.0)) - theta_target_deg) < 0.05):
            alpha_cal = complex(float(gc["alpha_cal_real"]), float(gc["alpha_cal_imag"]))
            print("--- Loaded verified Check 2G alpha_cal (cos_sim=%.5f) ---" % float(gc["cosine_similarity"]), flush=True)

    if alpha_cal is None:
        with lumapi.FDTD(hide=True) as fdtd:
            setup_adjoint_2d(fdtd, theta_target_deg, xf0, box0)
            alpha_cal, _ = check_2g_calibrate_and_verify(fdtd, teeth0, gaps0, xf0, box0, theta_target_deg)

    time.sleep(2.0)
    print("\n--- Stage 2A-Adj-1: Scaled L-BFGS-B (maxiter=22, maxfun=26) ---", flush=True)
    x0 = np.concatenate([teeth0, gaps0, [xf0]])
    with lumapi.FDTD(hide=True) as fdtd:
        setup_adjoint_2d(fdtd, theta_target_deg, xf0, box0)
        run_lbfgsb_stage(fdtd, x0, bounds, box0, theta_target_deg, alpha_cal,
                         history, best_state, "lbfgsb_stage1", maxiter=22, maxfun=26)

    time.sleep(2.0)
    print("\n--- Stage 2A-Adj-2: Fine Adam Polish from Best (14 iters, lr=0.0022->0.0005 um) ---", flush=True)
    with lumapi.FDTD(hide=True) as fdtd:
        setup_adjoint_2d(fdtd, theta_target_deg, best_state["x_f_um"], box0)
        run_adam_stage(fdtd, best_state["teeth"], best_state["gaps"], best_state["x_f_um"],
                       box0, theta_target_deg, alpha_cal,
                       history, best_state, "adam_polish", n_iters=14, lr_start=0.0022, lr_end=0.0005)

    lu.save_csv(cfg.DATA_DIR / "2d_adjoint_history.csv", list(history[0].keys()), history)

    ev_i = [r["eval"] for r in history]
    etas_pct = [r["eta_2d"] * 100.0 for r in history]
    seed_eta = float(history[0]["eta_2d"]) * 100.0
    fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=160)
    ax.plot(ev_i, etas_pct, "bo-", lw=1.6, ms=4)
    ax.axhline(seed_eta, color="gray", ls="--", lw=1.2, label="Initial Point (%.2f%%)" % seed_eta)
    ax.set_xlabel("Adjoint Evaluation")
    ax.set_ylabel("2D Coupling Efficiency at +%.1f° PVA (%%)" % theta_target_deg)
    ax.set_title("18-Tooth 2D Hybrid Adjoint Convergence (Peak %.2f%%, Total %.1f s)" % (best_state["eta"] * 100.0, time.time() - t0))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "step2_adjoint_convergence.png", dpi=160)
    plt.close(fig)

    out_design = {
        "n_teeth": N_TEETH,
        "teeth_um": best_state["teeth"].tolist(),
        "gaps_um": best_state["gaps"].tolist(),
        "box_um": float(best_state["box_um"]),
        "method": "adjoint_hybrid_lbfgsb_adam_pva",
        "theta_target_deg": theta_target_deg,
        "adjoint_best": {
            "eta_2d_pva": float(best_state["eta"]),
            "theta_deg": theta_target_deg,
            "x_f_um": float(best_state["x_f_um"]),
            "t_up": float(best_state["t_up"]),
        },
        "n_evals": len(history),
        "wall_time_s": time.time() - t0,
    }
    lu.save_json(cfg.DATA_DIR / "2d_optimized_design.json", out_design)
    print("\n=== Step 2 Adjoint Complete in %.1f s | Best PVA eta=%.4f @ +%.1f deg, xf=%.3f, box=%.3f ===" % (
        time.time() - t0, best_state["eta"], theta_target_deg, best_state["x_f_um"], best_state["box_um"]), flush=True)


if __name__ == "__main__":
    main()
