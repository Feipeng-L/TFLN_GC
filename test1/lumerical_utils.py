"""Lumerical utilities, dispersive Sellmeier materials, crystal rotation, geometry, and overlap calculations."""

import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

import config as cfg

C0 = 299792458.0
ETA0 = 376.730313668


def import_lumapi():
    """Add Lumerical Python API path and return lumapi module."""
    if cfg.LUMERICAL_API_PATH not in sys.path:
        sys.path.insert(0, cfg.LUMERICAL_API_PATH)
    import lumapi
    return lumapi


def configure_cpu(fdtd, threads: int = cfg.CPU_THREADS) -> None:
    """Activate CPU resource row, deactivate GPU row, and configure multi-threading."""
    try:
        n_res = int(fdtd.getresource("FDTD"))
        for r in range(1, n_res + 1):
            dev_t = str(fdtd.getresource("FDTD", r, "device type")).strip().upper()
            if dev_t.startswith("CPU"):
                fdtd.setresource("FDTD", r, "active", 1)
                fdtd.setresource("FDTD", r, "processes", 1)
                fdtd.setresource("FDTD", r, "threads", int(threads))
            elif dev_t.startswith("GPU"):
                fdtd.setresource("FDTD", r, "active", 0)
    except Exception:
        pass
    fdtd.setdevice("CPU")


def run_cpu_fdtd(fdtd, fsp_path: Path) -> None:
    """Save FSP project and run explicitly on active Local Host CPU resource."""
    fsp_path = Path(fsp_path)
    fsp_path.parent.mkdir(parents=True, exist_ok=True)
    fdtd.save(str(fsp_path))
    configure_cpu(fdtd)
    fdtd.run("FDTD", "CPU", "Local Host")


def install_sellmeier_const_materials(fdtd, lam_m: float = cfg.LAMBDA_C_M) -> Dict[str, float]:
    """Install time-domain-stable Sellmeier materials evaluated at lam_m using (n,k) Material."""
    no_v = float(cfg.ln_no(lam_m))
    ne_v = float(cfg.ln_ne(lam_m))
    ox_v = float(cfg.sio2_n(lam_m))
    si_v = 3.558

    if fdtd.materialexists(cfg.MAT_LN_NAME):
        fdtd.deletematerial(cfg.MAT_LN_NAME)
    m_ln = fdtd.addmaterial("(n,k) Material")
    fdtd.setmaterial(m_ln, "name", cfg.MAT_LN_NAME)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "Anisotropy", 1)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "Refractive Index", np.array([no_v, no_v, ne_v], dtype=float).reshape(3, 1))
    fdtd.setmaterial(cfg.MAT_LN_NAME, "Imaginary Refractive Index", np.zeros((3, 1), dtype=float))
    rb = np.asarray(fdtd.getmaterial(cfg.MAT_LN_NAME, "Refractive Index"), dtype=float).ravel()
    if rb.size != 3 or not np.allclose(rb, [no_v, no_v, ne_v], atol=1e-6):
        raise RuntimeError("LN (n,k) Sellmeier readback mismatch: %s" % rb)

    if fdtd.materialexists(cfg.MAT_SIO2_NAME):
        fdtd.deletematerial(cfg.MAT_SIO2_NAME)
    m_ox = fdtd.addmaterial("(n,k) Material")
    fdtd.setmaterial(m_ox, "name", cfg.MAT_SIO2_NAME)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "Anisotropy", 0)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "Refractive Index", ox_v)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "Imaginary Refractive Index", 0.0)

    if fdtd.materialexists(cfg.MAT_SI_CONST_NAME):
        fdtd.deletematerial(cfg.MAT_SI_CONST_NAME)
    m_si = fdtd.addmaterial("(n,k) Material")
    fdtd.setmaterial(m_si, "name", cfg.MAT_SI_CONST_NAME)
    fdtd.setmaterial(cfg.MAT_SI_CONST_NAME, "Anisotropy", 0)
    fdtd.setmaterial(cfg.MAT_SI_CONST_NAME, "Refractive Index", si_v)
    fdtd.setmaterial(cfg.MAT_SI_CONST_NAME, "Imaginary Refractive Index", 0.0)

    return {"lam_nm": float(lam_m * 1e9), "no": no_v, "ne": ne_v, "sio2": ox_v, "si": si_v}


def install_sellmeier_materials(fdtd,
                                lam_min_sample: float = 0.95e-6,
                                lam_max_sample: float = 1.15e-6,
                                n_sample: int = 41) -> Dict[str, float]:
    """Install dispersive LN (anisotropic Sellmeier) and SiO2 (isotropic Sellmeier) materials,
    and verify via getfdtdindex readback across 1013-1063 nm.
    """
    lam = np.linspace(lam_min_sample, lam_max_sample, n_sample)
    freq = C0 / lam
    idx = np.argsort(freq)
    f_s = freq[idx]
    lam_s = lam[idx]

    no_s = cfg.ln_no(lam_s)
    ne_s = cfg.ln_ne(lam_s)
    sio2_s = cfg.sio2_n(lam_s)

    # 1. LiNbO3 anisotropic Sampled 3D data: diagonal [no^2, no^2, ne^2]
    ln_data = np.column_stack([f_s, no_s ** 2, no_s ** 2, ne_s ** 2]).astype(np.complex128)
    if fdtd.materialexists(cfg.MAT_LN_NAME):
        fdtd.deletematerial(cfg.MAT_LN_NAME)
    m_ln = fdtd.addmaterial("Sampled 3D data")
    fdtd.setmaterial(m_ln, "name", cfg.MAT_LN_NAME)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "Anisotropy", 1)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "sampled data", ln_data)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "specify fit range", 1)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "wavelength min", 0.98e-6)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "wavelength max", 1.10e-6)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "tolerance", 1e-6)
    fdtd.setmaterial(cfg.MAT_LN_NAME, "max coefficients", 6)

    # 2. SiO2 isotropic Sampled 3D data
    sio2_data = np.column_stack([f_s, sio2_s ** 2]).astype(np.complex128)
    if fdtd.materialexists(cfg.MAT_SIO2_NAME):
        fdtd.deletematerial(cfg.MAT_SIO2_NAME)
    m_sio2 = fdtd.addmaterial("Sampled 3D data")
    fdtd.setmaterial(m_sio2, "name", cfg.MAT_SIO2_NAME)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "Anisotropy", 0)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "sampled data", sio2_data)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "specify fit range", 1)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "wavelength min", 0.98e-6)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "wavelength max", 1.10e-6)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "tolerance", 1e-6)
    fdtd.setmaterial(cfg.MAT_SIO2_NAME, "max coefficients", 6)

    # 3. Verify MCM fit across 1013-1063 nm
    fmin = C0 / cfg.LAMBDA_MAX_M
    fmax = C0 / cfg.LAMBDA_MIN_M
    check_lams = [cfg.LAMBDA_MIN_M, cfg.LAMBDA_C_M, cfg.LAMBDA_MAX_M]
    ln_fit_err = 0.0
    sio2_fit_err = 0.0
    for lc in check_lams:
        fc = C0 / lc
        nx = float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_LN_NAME, fc, fmin, fmax, 1)).flat[0]))
        ny = float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_LN_NAME, fc, fmin, fmax, 2)).flat[0]))
        nz = float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_LN_NAME, fc, fmin, fmax, 3)).flat[0]))
        ns = float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_SIO2_NAME, fc, fmin, fmax, 1)).flat[0]))
        ln_fit_err = max(ln_fit_err, abs(nx - cfg.ln_no(lc)), abs(ny - cfg.ln_no(lc)), abs(nz - cfg.ln_ne(lc)))
        sio2_fit_err = max(sio2_fit_err, abs(ns - cfg.sio2_n(lc)))

    if ln_fit_err > 5e-4 or sio2_fit_err > 5e-4:
        raise RuntimeError(
            "Sellmeier MCM fit error too large: LN=%.6g, SiO2=%.6g" % (ln_fit_err, sio2_fit_err)
        )

    return {
        "ln_max_fit_error": float(ln_fit_err),
        "sio2_max_fit_error": float(sio2_fit_err),
        "ln_1038_no": float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_LN_NAME, C0 / cfg.LAMBDA_C_M, fmin, fmax, 1)).flat[0])),
        "ln_1038_ne": float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_LN_NAME, C0 / cfg.LAMBDA_C_M, fmin, fmax, 3)).flat[0])),
        "sio2_1038_n": float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_SIO2_NAME, C0 / cfg.LAMBDA_C_M, fmin, fmax, 1)).flat[0])),
        "si_1038_n": float(np.real(np.asarray(fdtd.getfdtdindex(cfg.MAT_SI_NAME, C0 / cfg.LAMBDA_C_M, fmin, fmax, 1)).flat[0])),
    }


def ensure_rotation_attribute(fdtd, angle_deg: float = cfg.CRYSTAL_ANGLE_FROM_Y_DEG,
                              name: str = cfg.ROT_ATTR_NAME) -> None:
    """Create or update permittivity rotation grid attribute for crystal propagation angle."""
    if not fdtd.getnamednumber(name):
        fdtd.addgridattribute("permittivity rotation")
        fdtd.set("name", name)
    fdtd.setnamed(name, "phi", 0.0)
    fdtd.setnamed(name, "theta", float(np.deg2rad(angle_deg)))
    fdtd.setnamed(name, "psi", 0.0)


def build_2d_grating_polygon(teeth_um: np.ndarray,
                             gaps_um: np.ndarray,
                             x0_um: float = 0.0,
                             x_begin_um: float = -8.0,
                             x_end_um: float = 27.0,
                             validate: bool = True) -> Tuple[np.ndarray, dict]:
    """Generate a closed CCW 2D polygon for 400 nm LN with 200 nm etch and 30 deg sidewalls.

    teeth_um: length N (default 18)
    gaps_um: length N-1 (default 17)
    First tooth connects to input waveguide at y = 400 nm; after last tooth drops to 200 nm residual slab.
    """
    teeth = np.asarray(teeth_um, dtype=float).ravel()
    gaps = np.asarray(gaps_um, dtype=float).ravel()
    n = len(teeth)
    if len(gaps) != n - 1:
        raise ValueError("Expected len(gaps) == len(teeth) - 1")

    delta = cfg.DELTA_SIDEWALL_UM
    floor_gaps = gaps - 2.0 * delta
    floor_teeth = teeth + 2.0 * delta

    if validate:
        if np.any(teeth < cfg.MIN_TOOTH_TOP_UM - 1e-9):
            raise ValueError("Tooth top width below %.3f um: min=%.4f" % (cfg.MIN_TOOTH_TOP_UM, np.min(teeth)))
        if np.any(floor_gaps < cfg.MIN_GAP_FLOOR_UM - 1e-9):
            raise ValueError("Floor gap below %.3f um: min=%.4f" % (cfg.MIN_GAP_FLOOR_UM, np.min(floor_gaps)))

    y0 = 0.0
    top = cfg.FILM_HEIGHT_M * 1e6
    floor = cfg.SLAB_RESIDUAL_M * 1e6

    verts = [[x_begin_um, y0], [x_begin_um, top]]
    cursor = float(x0_um)
    if cursor <= x_begin_um + 0.2:
        raise ValueError("x0_um too close to x_begin_um")

    for i in range(n):
        left = cursor
        right = cursor + float(teeth[i])
        if i > 0:
            verts.append([left - delta, floor])
            verts.append([left, top])
        verts.append([right, top])
        verts.append([right + delta, floor])
        if i < n - 1:
            cursor = right + float(gaps[i])

    last_foot_um = float(verts[-1][0])
    if last_foot_um >= x_end_um - 0.2:
        raise ValueError("Last foot %.3f um exceeds x_end_um %.3f um" % (last_foot_um, x_end_um))

    verts.append([x_end_um, floor])
    verts.append([x_end_um, y0])

    # Reverse to CCW and convert to meters
    v_um = np.asarray(verts[::-1], dtype=float)
    area = 0.5 * float(np.sum(v_um[:, 0] * np.roll(v_um[:, 1], -1) - v_um[:, 1] * np.roll(v_um[:, 0], -1)))
    if area <= 0:
        raise ValueError("Polygon winding is not CCW (area=%.4f)" % area)

    metrics = {
        "n_teeth": int(n),
        "n_trenches": int(n - 1),
        "min_tooth_top_nm": float(np.min(teeth) * 1e3),
        "max_tooth_top_nm": float(np.max(teeth) * 1e3),
        "min_gap_top_nm": float(np.min(gaps) * 1e3),
        "min_gap_floor_nm": float(np.min(floor_gaps) * 1e3),
        "min_tooth_floor_nm": float(np.min(floor_teeth) * 1e3),
        "first_trench_start_um": float(x0_um + teeth[0]),
        "last_foot_um": last_foot_um,
        "polygon_area_um2": area,
    }
    return v_um * 1e-6, metrics


def _trapz_weights(coords: np.ndarray) -> np.ndarray:
    """1D trapezoidal integration weights for arbitrary sorted coordinate array."""
    c = np.asarray(coords, dtype=float).ravel()
    w = np.zeros_like(c)
    if len(c) == 1:
        w[0] = 1.0
        return w
    w[0] = 0.5 * (c[1] - c[0])
    w[-1] = 0.5 * (c[-1] - c[-2])
    if len(c) > 2:
        w[1:-1] = 0.5 * (c[2:] - c[:-2])
    return w


def gaussian_beam_2d_te(x_m: np.ndarray,
                        x_f_m: float,
                        theta_deg: float,
                        w0_m: float,
                        lam_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Tilted 2D TE (Ez) Gaussian beam evaluated along y = y_mon, propagating toward (sin theta, cos theta).

    Lumerical exp(-i*omega*t) convention:
    Phase advances as exp(+i*k0*v), beam diverges as v increases with q(v) = v - i*zR.
    Returns (Ez, Hx).
    """
    th = math.radians(theta_deg)
    dx = np.asarray(x_m, dtype=float) - float(x_f_m)
    u = dx * math.cos(th)
    v = dx * math.sin(th)
    k0 = 2.0 * math.pi / float(lam_m)
    z_r = math.pi * (float(w0_m) ** 2) / float(lam_m)
    q = v - 1j * z_r
    amp = np.sqrt((-1j * z_r) / q)
    ez = amp * np.exp(1j * k0 * (u ** 2) / (2.0 * q) + 1j * k0 * v)
    hx = (math.cos(th) / ETA0) * ez
    return ez, hx


def compute_2d_fiber_overlap(x_m: np.ndarray,
                             ez: np.ndarray,
                             hx: np.ndarray,
                             ex: np.ndarray,
                             hz: np.ndarray,
                             source_power: float,
                             lam_m: float,
                             w0_m: float = cfg.FIBER_WAIST_W0_M,
                             theta_grid_deg: Optional[np.ndarray] = None,
                             xf_grid_m: Optional[np.ndarray] = None) -> dict:
    """Compute 2D Poynting overlap efficiency eta(theta, x_f) for TE (Ez) radiation."""
    x = np.asarray(x_m, dtype=float).ravel()
    wx = _trapz_weights(x)
    ez = np.asarray(ez, dtype=complex).ravel()
    hx = np.asarray(hx, dtype=complex).ravel()
    ex = np.asarray(ex, dtype=complex).ravel()
    hz = np.asarray(hz, dtype=complex).ravel()

    # In Lumerical 2D xy simulation on Y-normal monitor:
    # S_y = 0.5 * Re(Ez * conj(Hx) - Ex * conj(Hz))
    p_mon_int = 0.5 * float(np.sum(wx * np.real(ez * np.conj(hx) - ex * np.conj(hz))))

    if theta_grid_deg is None:
        theta_grid_deg = np.linspace(10.0, 30.0, 81)
    if xf_grid_m is None:
        xf_grid_m = np.linspace(float(x[0]) + 1.0e-6, float(x[-1]) - 1.0e-6, 81)

    best = {"eta": -1.0, "theta_deg": 0.0, "x_f_um": 0.0}
    for th in theta_grid_deg:
        for xf in xf_grid_m:
            ez2, hx2 = gaussian_beam_2d_te(x, xf, th, w0_m, lam_m)
            p2 = 0.5 * float(np.sum(wx * np.real(ez2 * np.conj(hx2))))
            cross = 0.25 * np.sum(wx * (ez * np.conj(hx2) + np.conj(ez2) * hx))
            eta = float((np.abs(cross) ** 2) / (source_power * p2))
            if eta > best["eta"]:
                best = {"eta": eta, "theta_deg": float(th), "x_f_um": float(xf * 1e6)}

    th_lo = max(best["theta_deg"] - 1.0, float(np.min(theta_grid_deg)))
    th_hi = min(best["theta_deg"] + 1.0, float(np.max(theta_grid_deg)))
    th_fine = np.linspace(th_lo, th_hi, 41)
    xf_lo = max((best["x_f_um"] - 0.5) * 1e-6, float(np.min(xf_grid_m)))
    xf_hi = min((best["x_f_um"] + 0.5) * 1e-6, float(np.max(xf_grid_m)))
    xf_fine = np.linspace(xf_lo, xf_hi, 41)
    for th in th_fine:
        for xf in xf_fine:
            ez2, hx2 = gaussian_beam_2d_te(x, xf, th, w0_m, lam_m)
            p2 = 0.5 * float(np.sum(wx * np.real(ez2 * np.conj(hx2))))
            cross = 0.25 * np.sum(wx * (ez * np.conj(hx2) + np.conj(ez2) * hx))
            eta = float((np.abs(cross) ** 2) / (source_power * p2))
            if eta > best["eta"]:
                best = {"eta": eta, "theta_deg": float(th), "x_f_um": float(xf * 1e6)}

    best["p_mon_over_src"] = p_mon_int / float(source_power)
    return best


def compute_2d_overlap_at_target(x_m: np.ndarray,
                                 ez: np.ndarray,
                                 hx: np.ndarray,
                                 ex: np.ndarray,
                                 hz: np.ndarray,
                                 source_power: float,
                                 lam_m: float,
                                 theta_deg: float,
                                 x_f_m: float,
                                 w0_m: float = cfg.FIBER_WAIST_W0_M) -> float:
    """Evaluate 2D Poynting overlap at a fixed (theta_deg, x_f_m)."""
    x = np.asarray(x_m, dtype=float).ravel()
    wx = _trapz_weights(x)
    ez = np.asarray(ez, dtype=complex).ravel()
    hx = np.asarray(hx, dtype=complex).ravel()
    ez2, hx2 = gaussian_beam_2d_te(x, x_f_m, theta_deg, w0_m, lam_m)
    p2 = 0.5 * float(np.sum(wx * np.real(ez2 * np.conj(hx2))))
    cross = 0.25 * np.sum(wx * (ez * np.conj(hx2) + np.conj(ez2) * hx))
    return float((np.abs(cross) ** 2) / (source_power * p2))


def gaussian_beam_3d_te(X: np.ndarray,
                        Z: np.ndarray,
                        x_f_m: float,
                        z_f_m: float,
                        theta_deg: float,
                        w0_m: float,
                        lam_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Tilted 3D TE (Ez) Gaussian beam on Y-normal plane (X, Z), propagating toward (sin theta, cos theta, 0)."""
    th = math.radians(theta_deg)
    dx = X - float(x_f_m)
    dz = Z - float(z_f_m)
    u = dx * math.cos(th)
    v = dx * math.sin(th)
    w = dz
    k0 = 2.0 * math.pi / float(lam_m)
    z_r = math.pi * (float(w0_m) ** 2) / float(lam_m)
    q = v - 1j * z_r
    amp = (-1j * z_r) / q
    ez = amp * np.exp(1j * k0 * (u ** 2 + w ** 2) / (2.0 * q) + 1j * k0 * v)
    hx = (math.cos(th) / ETA0) * ez
    return ez, hx


def compute_3d_fiber_overlap(x_m: np.ndarray,
                             z_m: np.ndarray,
                             ez: np.ndarray,
                             hx: np.ndarray,
                             ex: np.ndarray,
                             hz: np.ndarray,
                             source_power: float,
                             lam_m: float,
                             w0_m: float = cfg.FIBER_WAIST_W0_M,
                             theta_grid_deg: Optional[np.ndarray] = None,
                             xf_grid_m: Optional[np.ndarray] = None,
                             zf_grid_m: Optional[np.ndarray] = None) -> dict:
    """Compute 3D Poynting overlap efficiency eta(theta, x_f, z_f) for TE (Ez) radiation on 2D Y-normal plane."""
    x = np.asarray(x_m, dtype=float).ravel()
    z = np.asarray(z_m, dtype=float).ravel()
    wx = _trapz_weights(x)
    wz = _trapz_weights(z)
    W = np.outer(wx, wz)
    X, Z = np.meshgrid(x, z, indexing="ij")

    ez = np.asarray(ez, dtype=complex).reshape(len(x), len(z))
    hx = np.asarray(hx, dtype=complex).reshape(len(x), len(z))
    ex = np.asarray(ex, dtype=complex).reshape(len(x), len(z))
    hz = np.asarray(hz, dtype=complex).reshape(len(x), len(z))

    p_mon_int = 0.5 * float(np.sum(W * np.real(ez * np.conj(hx) - ex * np.conj(hz))))

    if theta_grid_deg is None:
        theta_grid_deg = np.linspace(10.0, 34.0, 25)
    if xf_grid_m is None:
        xf_grid_m = np.linspace(float(x[0]) + 2.0e-6, float(x[-1]) - 2.0e-6, 29)
    if zf_grid_m is None:
        zf_grid_m = np.linspace(-1.0e-6, 1.0e-6, 11)

    th_min, th_max = float(np.min(theta_grid_deg)), float(np.max(theta_grid_deg))
    xf_min, xf_max = float(np.min(xf_grid_m)), float(np.max(xf_grid_m))
    zf_min, zf_max = float(np.min(zf_grid_m)), float(np.max(zf_grid_m))

    sx = max(1, len(x) // 120)
    sz = max(1, len(z) // 90)
    xs, zs = x[::sx], z[::sz]
    Ws = np.outer(_trapz_weights(xs), _trapz_weights(zs))
    Xs, Zs = np.meshgrid(xs, zs, indexing="ij")
    ez_s = ez[::sx, ::sz]
    hx_s = hx[::sx, ::sz]

    th_coarse = theta_grid_deg if len(theta_grid_deg) <= 17 else np.linspace(th_min, th_max, 17)
    xf_coarse = xf_grid_m if len(xf_grid_m) <= 17 else np.linspace(xf_min, xf_max, 17)
    zf_coarse = zf_grid_m if len(zf_grid_m) <= 5 else np.linspace(zf_min, zf_max, 5)

    best_vec = [0.5 * (th_min + th_max), 0.5 * (xf_min + xf_max), 0.5 * (zf_min + zf_max)]
    best_coarse_eta = -1.0
    for th in th_coarse:
        for zf in zf_coarse:
            for xf in xf_coarse:
                ez2, hx2 = gaussian_beam_3d_te(Xs, Zs, xf, zf, th, w0_m, lam_m)
                p2 = 0.5 * float(np.sum(Ws * np.real(ez2 * np.conj(hx2))))
                cross = 0.25 * np.sum(Ws * (ez_s * np.conj(hx2) + np.conj(ez2) * hx_s))
                eta = float((np.abs(cross) ** 2) / (source_power * p2))
                if eta > best_coarse_eta:
                    best_coarse_eta = eta
                    best_vec = [float(th), float(xf * 1e6), float(zf * 1e6)]

    def _eval_full(th_deg: float, xf_m: float, zf_m: float) -> float:
        ez2, hx2 = gaussian_beam_3d_te(X, Z, xf_m, zf_m, th_deg, w0_m, lam_m)
        p2 = 0.5 * float(np.sum(W * np.real(ez2 * np.conj(hx2))))
        cross = 0.25 * np.sum(W * (ez * np.conj(hx2) + np.conj(ez2) * hx))
        return float((np.abs(cross) ** 2) / (source_power * p2))

    def _obj(v: np.ndarray) -> float:
        th_c = float(np.clip(v[0], th_min, th_max))
        xf_c = float(np.clip(v[1], xf_min * 1e6, xf_max * 1e6)) * 1e-6
        zf_c = float(np.clip(v[2], zf_min * 1e6, zf_max * 1e6)) * 1e-6
        return -_eval_full(th_c, xf_c, zf_c)

    x0 = np.array([
        np.clip(best_vec[0], th_min, th_max),
        np.clip(best_vec[1], xf_min * 1e6, xf_max * 1e6),
        np.clip(best_vec[2], zf_min * 1e6, zf_max * 1e6),
    ], dtype=float)
    opt = minimize(_obj, x0, method="Nelder-Mead",
                   options={"xatol": 1e-3, "fatol": 1e-5, "maxiter": 120})
    th_opt = float(np.clip(opt.x[0], th_min, th_max))
    xf_opt_um = float(np.clip(opt.x[1], xf_min * 1e6, xf_max * 1e6))
    zf_opt_um = float(np.clip(opt.x[2], zf_min * 1e6, zf_max * 1e6))
    eta_opt = _eval_full(th_opt, xf_opt_um * 1e-6, zf_opt_um * 1e-6)

    return {
        "eta": float(eta_opt),
        "theta_deg": th_opt,
        "x_f_um": xf_opt_um,
        "z_f_um": zf_opt_um,
        "p_mon_over_src": p_mon_int / float(source_power),
    }


def compute_3d_overlap_at_target(x_m: np.ndarray,
                                 z_m: np.ndarray,
                                 ez: np.ndarray,
                                 hx: np.ndarray,
                                 source_power: float,
                                 lam_m: float,
                                 theta_deg: float,
                                 x_f_m: float,
                                 z_f_m: float,
                                 w0_m: float = cfg.FIBER_WAIST_W0_M) -> float:
    """Evaluate 3D Poynting overlap at a fixed (theta_deg, x_f_m, z_f_m)."""
    x = np.asarray(x_m, dtype=float).ravel()
    z = np.asarray(z_m, dtype=float).ravel()
    W = np.outer(_trapz_weights(x), _trapz_weights(z))
    X, Z = np.meshgrid(x, z, indexing="ij")
    ez = np.asarray(ez, dtype=complex).reshape(len(x), len(z))
    hx = np.asarray(hx, dtype=complex).reshape(len(x), len(z))
    ez2, hx2 = gaussian_beam_3d_te(X, Z, x_f_m, z_f_m, theta_deg, w0_m, lam_m)
    p2 = 0.5 * float(np.sum(W * np.real(ez2 * np.conj(hx2))))
    cross = 0.25 * np.sum(W * (ez * np.conj(hx2) + np.conj(ez2) * hx))
    return float((np.abs(cross) ** 2) / (source_power * p2))


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def offset_polygon_xz(poly_xz_um: np.ndarray, distance_um: float) -> np.ndarray:
    """Outward miter offset of a simple CCW polygon in the (x, z) plane."""
    p = np.asarray(poly_xz_um, dtype=float)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)))
    if area <= 0:
        raise ValueError("Top polygon in (x, z) must be CCW (area=%.6g)" % area)
    e = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(e, axis=1)
    if np.any(lengths < 1e-12):
        raise ValueError("Degenerate edge in polygon")
    u = e / lengths[:, None]
    n_out = np.column_stack([u[:, 1], -u[:, 0]])
    q = p + float(distance_um) * n_out
    out = np.empty_like(p)
    for i in range(len(p)):
        denom = _cross2(u[i - 1], u[i])
        if abs(denom) < 1e-12:
            out[i] = q[i]
        else:
            t = _cross2(q[i] - q[i - 1], u[i]) / denom
            out[i] = q[i - 1] + t * u[i - 1]
    return out


def triangulate_ccw_xz(poly_xz: np.ndarray) -> List[List[int]]:
    """Ear-clipping triangulation for simple CCW polygons (convex or concave)."""
    poly = np.asarray(poly_xz, dtype=float)
    ids = list(range(len(poly)))
    tris = []
    while len(ids) > 3:
        found = False
        for k, b in enumerate(ids):
            a = ids[k - 1]
            c = ids[(k + 1) % len(ids)]
            if _cross2(poly[b] - poly[a], poly[c] - poly[b]) <= 1e-12:
                continue
            inside = False
            for j in ids:
                if j in (a, b, c):
                    continue
                c1 = _cross2(poly[b] - poly[a], poly[j] - poly[a])
                c2 = _cross2(poly[c] - poly[b], poly[j] - poly[b])
                c3 = _cross2(poly[a] - poly[c], poly[j] - poly[c])
                if min(c1, c2, c3) >= -1e-12:
                    inside = True
                    break
            if inside:
                continue
            tris.append([a, b, c])
            ids.pop(k)
            found = True
            break
        if not found:
            raise ValueError("Ear clipping triangulation failed")
    tris.append(ids)
    return tris


def make_3d_solid_xz_to_y(name: str,
                          top_xz_um: np.ndarray,
                          y_floor_um: float = 0.2,
                          y_top_um: float = 0.4,
                          offset_um: float = cfg.DELTA_SIDEWALL_UM) -> dict:
    """Build closed, outward-oriented faceted solid in Lumerical (x, y, z) coordinates
    where y is vertical film thickness and (x, z) is the chip plane.
    """
    top = np.asarray(top_xz_um, dtype=float)
    floor = offset_polygon_xz(top, offset_um)
    n = len(top)
    v_um = np.vstack([
        np.column_stack([floor[:, 0], np.full(n, y_floor_um), floor[:, 1]]),
        np.column_stack([top[:, 0], np.full(n, y_top_um), top[:, 1]]),
    ])

    tris = triangulate_ccw_xz(floor)
    tris += [[a + n, c + n, b + n] for a, b, c in triangulate_ccw_xz(top)]
    for i in range(n):
        j = (i + 1) % n
        tris += [[i, i + n, j + n], [i, j + n, j]]

    vol_um3 = sum(float(np.dot(v_um[a], np.cross(v_um[b], v_um[c]))) for a, b, c in tris) / 6.0
    if vol_um3 <= 0:
        raise ValueError("3D solid '%s' has non-positive volume %.6g" % (name, vol_um3))
    edges = {}
    for a, b, c in tris:
        for pair in ((a, b), (b, c), (c, a)):
            edges[pair] = edges.get(pair, 0) + 1
    if not all(cnt == 1 and edges.get((b, a)) == 1 for (a, b), cnt in edges.items()):
        raise ValueError("3D solid '%s' is not a closed oriented manifold" % name)

    e = np.roll(top, -1, axis=0) - top
    u = e / np.linalg.norm(e, axis=1)[:, None]
    n_out = np.column_stack([u[:, 1], -u[:, 0]])
    proj = np.sum((floor - top) * n_out, axis=1)
    if not np.allclose(proj, offset_um, atol=1e-9, rtol=0):
        raise ValueError("3D solid '%s' sidewall offset verification failed" % name)

    facets = np.asarray(tris, dtype=float).T[:, None, :] + 1.0  # 1-based for Lumerical
    return {
        "name": name,
        "vertices_m": v_um * 1e-6,
        "facets": facets,
        "volume_um3": float(vol_um3),
        "n_triangles": len(tris),
    }


def save_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def self_test_overlap() -> dict:
    """Analytical self-test of 2D and 3D overlap integrals against self-overlap = 1.0."""
    x = np.linspace(-15e-6, 15e-6, 601)
    z = np.linspace(-15e-6, 15e-6, 151)
    lam = cfg.LAMBDA_C_M
    w0 = cfg.FIBER_WAIST_W0_M
    theta = 13.0
    xf = 2.0e-6
    zf = 0.0

    ez, hx = gaussian_beam_2d_te(x, xf, theta, w0, lam)
    wx = _trapz_weights(x)
    p1 = 0.5 * float(np.sum(wx * np.real(ez * np.conj(hx))))
    eta_2d = compute_2d_overlap_at_target(x, ez, hx, np.zeros_like(ez), np.zeros_like(ez), p1, lam, theta, xf, w0)

    X, Z = np.meshgrid(x[::2], z, indexing="ij")
    ez3, hx3 = gaussian_beam_3d_te(X, Z, xf, zf, theta, w0, lam)
    W3 = np.outer(_trapz_weights(x[::2]), _trapz_weights(z))
    p3 = 0.5 * float(np.sum(W3 * np.real(ez3 * np.conj(hx3))))
    eta_3d = compute_3d_overlap_at_target(x[::2], z, ez3, hx3, p3, lam, theta, xf, zf, w0)

    if abs(eta_2d - 1.0) > 1e-6 or abs(eta_3d - 1.0) > 1e-6:
        raise AssertionError("Self-overlap failed: 2D=%.8f, 3D=%.8f" % (eta_2d, eta_3d))
    return {"self_overlap_2d": eta_2d, "self_overlap_3d": eta_3d, "passed": True}


def self_test_geometry() -> dict:
    """Self-test 18-tooth 2D polygon and 3D slanted-sidewall manifold solid builders."""
    teeth = np.full(cfg.N_TEETH, 0.300)
    gaps = np.full(cfg.N_TRENCHES, 0.420)
    verts, gmetrics = build_2d_grating_polygon(teeth, gaps, x0_um=0.0, x_begin_um=-8.0, x_end_um=27.0)
    if gmetrics["n_teeth"] != cfg.N_TEETH or gmetrics["n_trenches"] != cfg.N_TRENCHES:
        raise AssertionError("18-tooth polygon count mismatch: %s" % gmetrics)

    # Test 3D solid with 30-deg sidewall offset and 750 nm top width
    rib_top = np.array([[-2.0, -0.375], [2.0, -0.375], [2.0, 0.375], [-2.0, 0.375]], dtype=float)
    solid = make_3d_solid_xz_to_y("test_rib", rib_top, 0.2, 0.4, cfg.DELTA_SIDEWALL_UM)
    # Analytical frustum volume: length 4.0 * height 0.2 * avg_width (0.750 + delta) + end bevel
    if solid["volume_um3"] <= 0 or solid["n_triangles"] != 12:
        raise AssertionError("3D solid test failed: %s" % solid)

    return {
        "n_teeth_2d": gmetrics["n_teeth"],
        "n_trenches_2d": gmetrics["n_trenches"],
        "min_gap_floor_nm": gmetrics["min_gap_floor_nm"],
        "polygon_area_um2": gmetrics["polygon_area_um2"],
        "test_solid_volume_um3": solid["volume_um3"],
        "test_solid_triangles": solid["n_triangles"],
        "passed": True,
    }
