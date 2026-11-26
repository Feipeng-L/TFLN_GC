"""
薄膜铌酸锂 (LiNbO3) 平板波导有效折射率 —— 纯 Python 解析工具
================================================================================
作用
--------------------------------------------------------------------------------
1. 用 Sellmeier 色散公式给出 LiNbO3 在任意波长下的 n_o / n_e（含色散）。
2. 用三层非对称平板波导的严格色散方程求 TE / TM 模式的有效折射率。
3. 为 Test12_LN 提供"JSON 缺失或过期时"的兜底 neff，并交叉核对 MODE 的 FDE 结果。
4. 直接给出"剩余平板厚度是否还能导模"的判断 —— 这是本项目最关键的设计约束。

只依赖 numpy，不需要 Lumerical 许可证，可直接运行：
    python ln_slab_neff.py
"""

import numpy as np

# ----------------------------------------------------------------------------
# 目标器件常量
# ----------------------------------------------------------------------------
LAMBDA_C = 1038e-9
HEIGHT = 400e-9        # 薄膜厚度
ETCH_DEPTH = 200e-9    # 刻蚀深度（槽底剩余 200 nm 平板）
BOX_SIO2 = 3e-6

# Sellmeier 系数（congruent LiNbO3，可见-近红外）
#   形式： n^2 = A1 + A2/(lam^2 - A3) - A4*lam^2
#   文献：D. E. Zelmon, D. L. Small, R. Jundt, "Infrared corrected Sellmeier
#         coefficients for congruently grown lithium niobate...", JOSA B 14,
#         3319 (1997)。表格列出 n_o^2 / n_e^2 的系数。
SELLMEIER_NO = (4.9048, 0.11768, 0.04750, 0.027169)
SELLMEIER_NE = (4.5820, 0.099169, 0.044432, 0.021950)

# 参考文献点（LiNbO3 折射率，波长 µm -> (n_o, n_e)）
REFERENCE_POINTS = {
    0.532: (2.3236, 2.2342),   # 倍频常用波长
    1.038: (2.2338, 2.1574),   # 本项目工作波长（由下方 Sellmeier 自洽计算）
    1.550: (2.2112, 2.1381),   # 通信波段
}


def ln_index_o(lam):
    """LiNbO3 寻常光折射率 n_o（lam 单位 m）。"""
    lam_um = np.asarray(lam, dtype=float) * 1e6
    a1, a2, a3, a4 = SELLMEIER_NO
    return np.sqrt(a1 + a2 / (lam_um ** 2 - a3) - a4 * lam_um ** 2)


def ln_index_e(lam):
    """LiNbO3 非常光折射率 n_e（lam 单位 m）。"""
    lam_um = np.asarray(lam, dtype=float) * 1e6
    a1, a2, a3, a4 = SELLMEIER_NE
    return np.sqrt(a1 + a2 / (lam_um ** 2 - a3) - a4 * lam_um ** 2)


def ln_indices(lam):
    """返回 (n_o, n_e) 标量。"""
    return float(ln_index_o(lam)), float(ln_index_e(lam))


def ln_index(lam, polarization='TE'):
    """按偏振返回用于仿真的主折射率。

    约定：x-cut 薄膜铌酸锂，x-cut 的光轴平行芯片法线（y）：
        TE（E 平行光轴 / 竖直）-> n_e
        TM（E 面内、垂直光轴）-> n_o
    """
    n_o, n_e = ln_indices(lam)
    return n_e if str(polarization).upper() == 'TE' else n_o


def sio2_index(lam):
    """SiO2 在近红外的折射率（Sellmeier，1.55 µm 约 1.444）。"""
    lam_um = float(lam) * 1e6
    return float(np.sqrt(1.0 + 0.6961663 * lam_um ** 2 / (lam_um ** 2 - 0.0684043 ** 2)
                         + 0.4079426 * lam_um ** 2 / (lam_um ** 2 - 0.1162414 ** 2)
                         + 0.8974794 * lam_um ** 2 / (lam_um ** 2 - 9.896161 ** 2)))


# ----------------------------------------------------------------------------
# 求根（纯 numpy 实现的 brentq，避免依赖 scipy）
# ----------------------------------------------------------------------------
def _brentq(f, xa, xb, xtol=1e-14, rtol=8.9e-16, maxiter=200):
    a, b = float(xa), float(xb)
    fa, fb = f(a), f(b)
    if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb > 0:
        return None
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    c, fc = a, fa
    d = e = b - a
    for _ in range(maxiter):
        if fb * fc > 0:
            c, fc = a, fa
            d = e = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol = 2.0 * rtol * abs(b) + 0.5 * xtol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol or fb == 0.0:
            return b
        if abs(e) >= tol and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p, q = 2.0 * xm * s, 1.0 - s
            else:
                q, r = fa / fc, fb / fc
                p = s * (2.0 * xm * q * (q - r) - (b - a) * (r - 1.0))
                q = (q - 1.0) * (r - 1.0) * (s - 1.0)
            if p > 0:
                q = -q
            p = abs(p)
            if 2.0 * p < min(3.0 * xm * q - abs(tol * q), abs(e * q)):
                e, d = d, p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        b = b + (d if abs(d) > tol else (tol if xm > 0 else -tol))
        fb = f(b)
    return b


# ----------------------------------------------------------------------------
# 三层平板波导模式求解
# ----------------------------------------------------------------------------
def slab_modes(thickness, lam, n_film, n_sub=1.451, n_top=1.0,
               polarization='TE', max_modes=4):
    """返回该平板支持的全部模式 neff（从高到低）。

    以芯层横向波数 kx 为自变量（比用 beta 作自变量数值上稳定得多）：
        beta = sqrt((k0*n_f)^2 - kx^2)
        gamma_i = sqrt((k0*n_f)^2 - (k0*n_i)^2 - kx^2)      i = s, c
        TE:  kx*t = m*pi + atan(gamma_s/kx) + atan(gamma_c/kx)
        TM:  kx*t = m*pi + atan((n_f/n_s)^2*gamma_s/kx) + atan((n_f/n_c)^2*gamma_c/kx)
    扫描 kx ∈ (0, k0*sqrt(n_f^2 - n_max_clad^2))，逐个求根；第 i 个根即第 i 阶模式
    （kx 越大 -> beta 越小 -> 阶数越高）。
    找不到模式时返回空列表 —— 对浅刻蚀光栅来说这本身就是重要结论。
    """
    t = float(thickness)
    k0 = 2.0 * np.pi / float(lam)
    n_f, n_s, n_c = float(n_film), float(n_sub), float(n_top)
    n_max_clad = max(n_s, n_c)
    if n_f <= n_max_clad or t <= 0:
        return []

    kx_max = k0 * np.sqrt(max(n_f ** 2 - n_max_clad ** 2, 0.0))
    if kx_max <= 0:
        return []
    is_te = str(polarization).upper() == 'TE'

    def f(kx):
        if kx <= 0:
            return np.nan
        arg_s = (k0 * n_f) ** 2 - (k0 * n_s) ** 2 - kx ** 2
        arg_c = (k0 * n_f) ** 2 - (k0 * n_c) ** 2 - kx ** 2
        g_s = np.sqrt(arg_s) if arg_s > 0 else 0.0
        g_c = np.sqrt(arg_c) if arg_c > 0 else 0.0
        if is_te:
            phi_s = np.arctan(g_s / kx)
            phi_c = np.arctan(g_c / kx)
        else:
            phi_s = np.arctan((n_f / n_s) ** 2 * g_s / kx)
            phi_c = np.arctan((n_f / n_c) ** 2 * g_c / kx)
        return kx * t - (phi_s + phi_c)

    n_scan = 20000
    kxs = np.linspace(kx_max * 1e-12, kx_max * (1.0 - 1e-12), n_scan)
    vals = np.array([f(x) for x in kxs], dtype=float)

    roots = []
    for i in range(kxs.size - 1):
        if vals[i] == 0.0:
            roots.append(float(kxs[i]))
        elif vals[i] * vals[i + 1] < 0:
            r = _brentq(f, kxs[i], kxs[i + 1])
            if r is not None and np.isfinite(r):
                roots.append(float(r))

    neffs = []
    for kx in roots:
        beta = np.sqrt(max((k0 * n_f) ** 2 - kx ** 2, 0.0))
        neff = beta / k0
        if n_max_clad < neff < n_f and (not neffs or abs(neff - neffs[-1]) > 1e-9):
            neffs.append(neff)
    return neffs[:max_modes]      # kx 递增 -> neff 递减，天然从高到低


def neff_slab(thickness, lam, n_film, n_sub=1.451, n_top=1.0,
              polarization='TE', mode=0):
    """第 mode 阶模式（0 = 基模）的有效折射率；无该阶模式返回 None。"""
    ms = slab_modes(thickness, lam, n_film, n_sub, n_top, polarization,
                    max_modes=mode + 1)
    if len(ms) <= mode:
        return None
    return ms[mode]


def cutoff_thickness(lam, n_film, n_sub=1.451, n_top=1.0, polarization='TE'):
    """基模存在的临界厚度（m）：在此厚度以下平板不再导模。"""
    lo, hi = 1e-9, 2e-6
    if neff_slab(hi, lam, n_film, n_sub, n_top, polarization, 0) is None:
        return None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if neff_slab(mid, lam, n_film, n_sub, n_top, polarization, 0) is None:
            lo = mid
        else:
            hi = mid
    return hi


# ----------------------------------------------------------------------------
def _self_test():
    lam = LAMBDA_C
    n_o, n_e = ln_indices(lam)
    n_box = sio2_index(lam)

    print("=" * 78)
    print("LiNbO3 Sellmeier 核对")
    print("=" * 78)
    print("{0:>9} {1:>9} {2:>9} {3:>9} {4:>9} {5:>8}".format(
        "lam(um)", "n_o", "n_e", "ref n_o", "ref n_e", "status"))
    ok = True
    for lam_um, (r_o, r_e) in sorted(REFERENCE_POINTS.items()):
        c_o = float(ln_index_o(lam_um * 1e-6))
        c_e = float(ln_index_e(lam_um * 1e-6))
        good = abs(c_o - r_o) < 0.004 and abs(c_e - r_e) < 0.004
        ok = ok and good
        print("{0:>9.3f} {1:>9.4f} {2:>9.4f} {3:>9.4f} {4:>9.4f} {5:>8}".format(
            lam_um, c_o, c_e, r_o, r_e, "OK" if good else "偏差大"))
    print("自检:", "通过" if ok else "未通过")

    print()
    print("=" * 78)
    print("1038 nm 平板波导 neff（x-cut/TE 取 n_e = {0:.4f}，SiO2 = {1:.4f}）".format(n_e, n_box))
    print("=" * 78)
    print("{0:>10} {1:>11} {2:>11} {3:>11} {4:>11} {5:>8}".format(
        "t(nm)", "TE0(n_e)", "TE1", "TM0(n_o)", "SiC310@914", "说明"))
    for t_nm, note in ((200, "本设计槽底(400-200)"),
                       (250, "参考"),
                       (300, "参考"),
                       (400, "本设计齿顶/波导")):
        t = t_nm * 1e-9
        te = slab_modes(t, lam, n_e, n_box, 1.0, 'TE', 2)
        tm = slab_modes(t, lam, n_o, n_box, 1.0, 'TM', 1)
        sic = slab_modes(310e-9, 914e-9, 2.593, sio2_index(914e-9), 1.0, 'TE', 1)
        fmt = lambda v, i: "{0:.4f}".format(v[i]) if len(v) > i else "无模式"
        print("{0:>10.0f} {1:>11} {2:>11} {3:>11} {4:>11} {5:>8}".format(
            t_nm, fmt(te, 0), fmt(te, 1), fmt(tm, 0), fmt(sic, 0), note))

    tc = cutoff_thickness(lam, n_e, n_box, 1.0, 'TE')
    print()
    print("TE 基模截止厚度（空气上包层 / SiO2 衬底）: {0:.1f} nm".format(tc * 1e9))
    print("=> 剩余平板 {0:.0f} nm {1}".format(
        ETCH_DEPTH * 1e9,
        "高于截止，槽底仍导模" if ETCH_DEPTH > tc else "低于截止，槽底不导模（弱/泄漏）"))

    print()
    print("=" * 78)
    print("刻蚀深度 -> 槽底剩余厚度 / 是否导模 / 有效折射率调制 / 预计光栅周期")
    print("=" * 78)
    n_bg, theta = 1.0, np.deg2rad(10.0)
    w_over_lambda = 0.4
    print("{0:>8} {1:>10} {2:>9} {3:>9} {4:>10} {5:>12}".format(
        "etch(nm)", "remain(nm)", "neff_thin", "dneff", "Lambda(nm)", "状态"))
    for etch_nm in (70, 100, 150, 200, 250, 300):
        remain = HEIGHT - etch_nm * 1e-9
        n_thin = neff_slab(remain, lam, n_e, n_box, 1.0, 'TE', 0)
        n_thick = neff_slab(HEIGHT, lam, n_e, n_box, 1.0, 'TE', 0)
        if n_thin is None or n_thick is None:
            print("{0:>8.0f} {1:>10.0f} {2:>9} {3:>9} {4:>10} {5:>12}".format(
                etch_nm, remain * 1e9, "-", "-", "-", "不导模"))
            continue
        a = n_thin - n_bg * np.sin(theta)
        b = n_thick - n_thin
        period = lam / (a + w_over_lambda * b)
        print("{0:>8.0f} {1:>10.0f} {2:>9.4f} {3:>9.4f} {4:>10.1f} {5:>12}".format(
            etch_nm, remain * 1e9, n_thin, b, period * 1e9,
            "正常" if period > 400e-9 else "周期偏小"))

    print()
    print("参考：旧 n_effective_params.json 记录 neff_thin = 1.4469（310 nm SiC），")
    print("      低于 SiO2 折射率 1.451，物理上不成立，应视为过期/错误数据。")


if __name__ == '__main__':
    _self_test()
