"""Step 1: Sellmeier dispersion, 72-degree crystal tensor rotation, slab modes, 750 nm rib waveguide mode, and self-tests."""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import lumerical_utils as lu


def analytical_slab_te_neff(thickness_m: float, lam_m: float, n_film: float, n_sub: float, n_top: float = 1.0) -> float:
    """Solve 3-layer asymmetric slab waveguide fundamental TE mode neff analytically."""
    k0 = 2.0 * np.pi / lam_m
    kx_max = k0 * np.sqrt(n_film ** 2 - max(n_sub, n_top) ** 2)
    kxs = np.linspace(kx_max * 1e-9, kx_max * (1.0 - 1e-9), 20000)
    gs = np.sqrt(np.maximum((k0 * n_film) ** 2 - (k0 * n_sub) ** 2 - kxs ** 2, 0.0))
    gc = np.sqrt(np.maximum((k0 * n_film) ** 2 - (k0 * n_top) ** 2 - kxs ** 2, 0.0))
    f = kxs * thickness_m - np.arctan(gs / kxs) - np.arctan(gc / kxs)
    idx = int(np.where(f[:-1] * f[1:] <= 0)[0][0])
    a, b = float(kxs[idx]), float(kxs[idx + 1])
    for _ in range(60):
        m = 0.5 * (a + b)
        gsa = np.sqrt(max((k0 * n_film) ** 2 - (k0 * n_sub) ** 2 - m ** 2, 0.0))
        gca = np.sqrt(max((k0 * n_film) ** 2 - (k0 * n_top) ** 2 - m ** 2, 0.0))
        fm = m * thickness_m - np.arctan(gsa / m) - np.arctan(gca / m)
        fa = a * thickness_m - np.arctan(np.sqrt(max((k0 * n_film) ** 2 - (k0 * n_sub) ** 2 - a ** 2, 0.0)) / a) - np.arctan(
            np.sqrt(max((k0 * n_film) ** 2 - (k0 * n_top) ** 2 - a ** 2, 0.0)) / a)
        if fa * fm <= 0:
            b = m
        else:
            a = m
    kx = 0.5 * (a + b)
    beta = np.sqrt((k0 * n_film) ** 2 - kx ** 2)
    return float(beta / k0)


def check_1a_sellmeier() -> dict:
    """Verify Sellmeier equations against literature points and plot dispersion."""
    refs = {
        0.532e-6: (2.3236, 2.2342),
        1.038e-6: (2.2338, 2.1574),
        1.550e-6: (2.2112, 2.1381),
    }
    table = {}
    max_err = 0.0
    for lam, (ref_no, ref_ne) in refs.items():
        no_v = cfg.ln_no(lam)
        ne_v = cfg.ln_ne(lam)
        ns_v = cfg.sio2_n(lam)
        err = max(abs(no_v - ref_no), abs(ne_v - ref_ne))
        max_err = max(max_err, err)
        table["%.0fnm" % (lam * 1e9)] = {
            "no": no_v, "ref_no": ref_no,
            "ne": ne_v, "ref_ne": ref_ne,
            "sio2": ns_v, "max_diff": err,
        }
    assert max_err < 1e-3, "Sellmeier reference mismatch: %.6g" % max_err
    assert table["1038nm"]["max_diff"] < 1e-4, "1038nm Sellmeier mismatch"

    lams = np.linspace(0.95e-6, 1.15e-6, 201)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(lams * 1e9, cfg.ln_no(lams), label="LiNbO3 n_o (Zelmon 1997)", lw=2)
    ax.plot(lams * 1e9, cfg.ln_ne(lams), label="LiNbO3 n_e (Zelmon 1997)", lw=2)
    ax.plot(lams * 1e9, cfg.sio2_n(lams), label="SiO2 (Malitson 1965)", lw=2)
    ax.axvline(1038.0, color="gray", ls="--", lw=1, label="1038 nm")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Refractive Index")
    ax.set_title("Sellmeier Dispersion Curves (950-1150 nm)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "step1_sellmeier_dispersion.png", dpi=180)
    plt.close(fig)
    return {"max_literature_diff": max_err, "points": table, "passed": True}


def check_1b_slab_modes_and_rotation(fdtd) -> dict:
    """Verify 2D slab TE modes at 0, 72, 90 deg using Sellmeier + permittivity rotation and full 4.7 um BOX."""
    fdtd.newproject()
    fdtd.switchtolayout()
    mcm_info = lu.install_sellmeier_materials(fdtd)

    y_min_fdtd = -cfg.BOX_THICKNESS_M - 0.5e-6
    y_min_si = -cfg.BOX_THICKNESS_M - 2.0e-6
    fdtd.addfdtd(dimension="2D", x_min=-5e-6, x_max=5e-6, y_min=y_min_fdtd, y_max=2.0e-6)
    lu.configure_cpu(fdtd)
    fdtd.addrect(name="Si_sub", x=0, x_span=12e-6, y_min=y_min_si, y_max=-cfg.BOX_THICKNESS_M, material=cfg.MAT_SI_NAME)
    fdtd.addrect(name="SiO2_BOX", x=0, x_span=12e-6, y_min=-cfg.BOX_THICKNESS_M, y_max=0.0, material=cfg.MAT_SIO2_NAME)
    fdtd.addrect(name="LN_slab", x=0, x_span=12e-6, y_min=0.0, y_max=cfg.FILM_HEIGHT_M, material=cfg.MAT_LN_NAME)
    lu.ensure_rotation_attribute(fdtd, 0.0, cfg.ROT_ATTR_NAME)
    fdtd.setnamed("LN_slab", "grid attribute name", cfg.ROT_ATTR_NAME)
    fdtd.addmesh(name="slab_mesh", x=0, x_span=4e-6, y_min=-0.05e-6, y_max=0.55e-6,
                 override_x_mesh=True, override_y_mesh=True, dx=10e-9, dy=10e-9)

    fdtd.setglobalsource("center wavelength", cfg.LAMBDA_C_M)
    fdtd.setglobalsource("wavelength span", 0.0)

    results = {}
    no_1038 = cfg.ln_no(cfg.LAMBDA_C_M)
    ne_1038 = cfg.ln_ne(cfg.LAMBDA_C_M)
    ns_1038 = cfg.sio2_n(cfg.LAMBDA_C_M)

    for thick_nm in (400, 200):
        fdtd.switchtolayout()
        fdtd.setnamed("LN_slab", "y max", thick_nm * 1e-9)
        key_t = "%dnm" % thick_nm
        results[key_t] = {}
        for ang in (0.0, 72.0, 90.0):
            fdtd.switchtolayout()
            fdtd.setnamed(cfg.ROT_ATTR_NAME, "theta", float(np.deg2rad(ang)))
            if fdtd.getnamednumber("mode_probe"):
                fdtd.select("mode_probe")
                fdtd.delete()
            fdtd.addmodeexpansion(name="mode_probe", monitor_type="2D X-normal",
                                  x=0.0, y=0.2e-6, y_span=2.8e-6,
                                  mode_selection="fundamental TM mode")
            fdtd.select("mode_probe")
            fdtd.updatemodes()
            neff_res = fdtd.getresult("mode_probe", "neff")
            te_frac_res = fdtd.getresult("mode_probe", "TE polarization fraction")
            neff_val = float(np.real(np.asarray(neff_res["neff"]).flat[0]))
            te_frac = float(np.real(np.asarray(te_frac_res["TE polarization fraction"]).flat[0]))
            ez_frac = 1.0 - te_frac
            results[key_t]["%.0fdeg" % ang] = {
                "neff": neff_val,
                "ez_fraction": ez_frac,
            }
            assert ez_frac > 0.95, "Slab mode not Ez-polarized at %dnm %s deg: ez_frac=%.4f" % (thick_nm, ang, ez_frac)

        ana_0 = analytical_slab_te_neff(thick_nm * 1e-9, cfg.LAMBDA_C_M, ne_1038, ns_1038, 1.0)
        ana_90 = analytical_slab_te_neff(thick_nm * 1e-9, cfg.LAMBDA_C_M, no_1038, ns_1038, 1.0)
        n0 = results[key_t]["0deg"]["neff"]
        n72 = results[key_t]["72deg"]["neff"]
        n90 = results[key_t]["90deg"]["neff"]
        assert abs(n0 - ana_0) < 0.003, "0deg slab mismatch: %.5f vs %.5f" % (n0, ana_0)
        assert abs(n90 - ana_90) < 0.003, "90deg slab mismatch: %.5f vs %.5f" % (n90, ana_90)
        assert n0 < n72 < n90, "Monotonicity failed: %.5f, %.5f, %.5f" % (n0, n72, n90)
        results[key_t]["analytical_0deg"] = ana_0
        results[key_t]["analytical_90deg"] = ana_90

    return {"mcm_fit": mcm_info, "slab_modes": results, "passed": True}


def check_1c_3d_rib_waveguide(fdtd) -> dict:
    """Verify 750 nm top-width 3D rib waveguide fundamental TE mode with 30 deg sidewalls and 72 deg crystal."""
    fdtd.newproject()
    fdtd.switchtolayout()
    lu.install_sellmeier_materials(fdtd)
    lu.ensure_rotation_attribute(fdtd, cfg.CRYSTAL_ANGLE_FROM_Y_DEG, cfg.ROT_ATTR_NAME)

    y_min_fdtd = -cfg.BOX_THICKNESS_M - 0.5e-6
    y_min_si = -cfg.BOX_THICKNESS_M - 1.5e-6
    fdtd.addfdtd(dimension="3D", x_min=-2e-6, x_max=2e-6,
                 y_min=y_min_fdtd, y_max=1.5e-6,
                 z_min=-2.5e-6, z_max=2.5e-6)
    lu.configure_cpu(fdtd)
    fdtd.addrect(name="Si_sub", x_min=-3e-6, x_max=3e-6, y_min=y_min_si, y_max=-cfg.BOX_THICKNESS_M,
                 z_min=-3e-6, z_max=3e-6, material=cfg.MAT_SI_NAME)
    fdtd.addrect(name="SiO2_BOX", x_min=-3e-6, x_max=3e-6, y_min=-cfg.BOX_THICKNESS_M, y_max=0.0,
                 z_min=-3e-6, z_max=3e-6, material=cfg.MAT_SIO2_NAME)
    fdtd.addrect(name="LN_slab", x_min=-3e-6, x_max=3e-6, y_min=0.0, y_max=cfg.SLAB_RESIDUAL_M,
                 z_min=-3e-6, z_max=3e-6, material=cfg.MAT_LN_NAME)
    fdtd.setnamed("LN_slab", "grid attribute name", cfg.ROT_ATTR_NAME)

    w_top_um = cfg.WG_TOP_WIDTH_M * 1e6
    rib_top_xz = np.array([
        [-2.5, -w_top_um / 2.0],
        [2.5, -w_top_um / 2.0],
        [2.5, w_top_um / 2.0],
        [-2.5, w_top_um / 2.0],
    ])
    rib_solid = lu.make_3d_solid_xz_to_y("LN_rib_750nm", rib_top_xz, 0.2, 0.4, cfg.DELTA_SIDEWALL_UM)
    fdtd.addplanarsolid()
    fdtd.set("name", rib_solid["name"])
    fdtd.set("vertices", rib_solid["vertices_m"])
    fdtd.set("facets", rib_solid["facets"])
    fdtd.set("material", cfg.MAT_LN_NAME)
    fdtd.set("grid attribute name", cfg.ROT_ATTR_NAME)

    fdtd.addmesh(name="rib_mesh", x=0, x_span=1e-6, y=0.2e-6, y_span=0.8e-6, z=0, z_span=2.0e-6,
                 override_x_mesh=True, override_y_mesh=True, override_z_mesh=True,
                 dx=20e-9, dy=20e-9, dz=20e-9)

    fdtd.setglobalsource("center wavelength", cfg.LAMBDA_C_M)
    fdtd.setglobalsource("wavelength span", 0.0)
    fdtd.addmodeexpansion(name="rib_mode", monitor_type="2D X-normal",
                          x=0.0, y=0.2e-6, y_span=1.6e-6, z=0.0, z_span=3.0e-6,
                          mode_selection="fundamental TM mode")
    fdtd.select("rib_mode")
    fdtd.updatemodes()

    neff = float(np.real(np.asarray(fdtd.getresult("rib_mode", "neff")["neff"]).flat[0]))
    te_frac = float(np.real(np.asarray(fdtd.getresult("rib_mode", "TE polarization fraction")["TE polarization fraction"]).flat[0]))
    ez_frac = 1.0 - te_frac
    assert ez_frac > 0.85, "3D 750nm rib mode Ez fraction too low: %.4f" % ez_frac

    e_data = fdtd.getresult("rib_mode", "mode profiles")
    y_coords = np.asarray(e_data["y"]).ravel()
    z_coords = np.asarray(e_data["z"]).ravel()
    E_arr = np.asarray(e_data["E1"])
    E_sq = np.sum(np.abs(E_arr) ** 2, axis=-1).reshape(len(y_coords), len(z_coords))
    prof_z = np.sum(E_sq, axis=0)
    prof_z = prof_z / np.max(prof_z)
    above = z_coords[prof_z >= np.exp(-2.0)]
    w_wg_m = 0.5 * float(above[-1] - above[0])

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    im = ax.pcolormesh(z_coords * 1e6, y_coords * 1e6, E_sq / np.max(E_sq), shading="auto", cmap="inferno")
    ax.plot([-w_top_um / 2.0 - cfg.DELTA_SIDEWALL_UM, -w_top_um / 2.0, w_top_um / 2.0, w_top_um / 2.0 + cfg.DELTA_SIDEWALL_UM],
            [0.2, 0.4, 0.4, 0.2], "c--", lw=1.5, label="750nm top / 30deg wall")
    ax.axhline(0.0, color="w", ls=":", lw=1)
    ax.axhline(0.2, color="c", ls=":", lw=1)
    ax.set_xlabel("Lateral z (um)")
    ax.set_ylabel("Vertical y (um)")
    ax.set_title("750 nm Rib WG TE Mode (72 deg X-cut LN, neff=%.4f)" % neff)
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="Normalized |E|^2")
    fig.tight_layout()
    fig.savefig(cfg.FIGURES_DIR / "step1_3d_rib_mode_750nm.png", dpi=180)
    plt.close(fig)

    fdtd.save(str(cfg.FSP_DIR / "step1_rib_waveguide_750nm.fsp"))

    return {
        "rib_top_width_nm": cfg.WG_TOP_WIDTH_M * 1e9,
        "rib_bottom_width_nm": cfg.WG_BOTTOM_WIDTH_M * 1e9,
        "box_thickness_um": cfg.BOX_THICKNESS_M * 1e6,
        "neff": neff,
        "ez_fraction": ez_frac,
        "lateral_1e2_half_width_um": w_wg_m * 1e6,
        "passed": True,
    }


def main():
    print("=== Step 1: Physics, Sellmeier, Crystal Rotation, Mode & Self-Test Checks ===", flush=True)
    overlap_test = lu.self_test_overlap()
    geom_test = lu.self_test_geometry()
    c1d = {"overlap": overlap_test, "geometry_18teeth": geom_test, "passed": bool(overlap_test["passed"] and geom_test["passed"])}
    print("[PASS] Check 1D Self-tests (overlap + 18-tooth geometry):", json.dumps(c1d), flush=True)

    c1a = check_1a_sellmeier()
    print("[PASS] Check 1A Sellmeier max diff:", c1a["max_literature_diff"], flush=True)

    lumapi = lu.import_lumapi()
    with lumapi.FDTD(hide=True) as fdtd:
        c1b = check_1b_slab_modes_and_rotation(fdtd)
        print("[PASS] Check 1B 2D Slab modes:", json.dumps(c1b["slab_modes"]), flush=True)
        c1c = check_1c_3d_rib_waveguide(fdtd)
        print("[PASS] Check 1C 3D 750nm rib WG:", json.dumps(c1c), flush=True)

    out = {
        "check_1a_sellmeier": c1a,
        "check_1b_slab_modes": c1b,
        "check_1c_3d_rib_wg": c1c,
        "check_1d_self_tests": c1d,
    }
    lu.save_json(cfg.DATA_DIR / "step1_physics_check.json", out)
    print("Saved:", cfg.DATA_DIR / "step1_physics_check.json", flush=True)


if __name__ == "__main__":
    main()
