"""薄膜铌酸锂二维光栅耦合器：侧壁角按相对垂直方向定义。

THETA_TILT = 30.0 等价于侧壁与膜面夹角 60°。
横向偏移 delta = etch_depth * tan(theta)：200 nm 刻蚀对应 115.47 nm。
齿上窄下宽：齿底宽 = 齿顶宽 + 2*delta；槽底宽 = 槽顶宽 - 2*delta。
倾斜边只位于被刻蚀的 200 nm 内，下面的 200 nm 残留薄膜连续。
参数顺序为 [x0, w0, g0, w1, g1, ..., w_last]；w/g 均指顶面宽度。
优化参数使用微米，grating_params_pos0 的 record 使用纳米。
初值、扫描、优化更新及结果导出共用同一个多边形函数。
"""

import os
import sys
import json
import shutil
import numpy as np
from typing import Optional, List, Tuple
from initial_params.initial_params import N_GRATES_DEFAULT

# ============================================================================
# Lumerical API 路径配置
#   本机实测：v251 不存在，实际安装为 v261（见 README 的核对结果）。
# ============================================================================
LUMERICAL_API_PATHS = [
    r"D:\Program Files\ANSYS Inc\v261\Lumerical\api\python",
    r"D:\Program Files\ANSYS Inc\v251\Lumerical\api\python",
]

_lumapi_loaded = False
for _p in LUMERICAL_API_PATHS:
    if os.path.exists(_p):
        if _p not in sys.path:
            sys.path.append(_p)
        try:
            import lumapi  # noqa: F401
            _lumapi_loaded = True
            print("Lumerical API 导入成功：" + _p)
            break
        except Exception as _e:  # pragma: no cover
            print("警告：在 {0} 中找到 API 但导入失败：{1}".format(_p, _e))
if not _lumapi_loaded:
    print("错误：找不到 Lumerical API 路径，请修改 LUMERICAL_API_PATHS。")

from lumjson import LumEncoder, LumDecoder  # noqa: E402
from lumopt.utilities.wavelengths import Wavelengths  # noqa: E402
from lumopt.geometries.parameterized_geometry import ParameterizedGeometry  # noqa: E402
from lumopt.figures_of_merit.modematch import ModeMatch  # noqa: E402
from lumopt.optimizers.generic_optimizers import ScipyOptimizers  # noqa: E402
from lumopt.optimization import Optimization  # noqa: E402


# ============================================================================
# 目标器件参数（唯一事实来源；.fsp / .lms 里请按 README 设成同样的值）
# ============================================================================
LAMBDA_C_DEFAULT = 1038e-9     # 高斯光束中心波长 1038 nm
HEIGHT_DEFAULT = 400e-9        # 薄膜铌酸锂厚度 400 nm
ETCH_DEPTH_DEFAULT = 200e-9    # 刻蚀深度 200 nm
THETA_TILT = 30.0             # 与垂直方向夹角，单位度；0° 为垂直侧壁
THETA_TILT_DEFAULT = THETA_TILT  # 兼容旧调用名
BOX_SIO2_DEFAULT = 3e-6        # SiO2 BOX 厚度 3 µm
TOP_CLAD_SIO2_DEFAULT = 3e-6   # 可选 SiO2 上包层厚度（默认不启用）

# x-cut LiNbO3 在 1038 nm 的主折射率
#   Sellmeier (congruent LiNbO3): n_o^2 = 4.9048 + 0.11768/(lam^2-0.04750) - 0.027169*lam^2
#                                 n_e^2 = 4.5820 + 0.099169/(lam^2-0.044432) - 0.021950*lam^2
#   见 initial_params/ln_slab_neff.py（已自检：0.532/1.55 µm 与文献值吻合）
N_LN_O_DEFAULT = 2.2338        # 寻常光 n_o
N_LN_E_DEFAULT = 2.1574        # 非常光 n_e（x-cut + TE：E 平行光轴，取此值）
N_SIO2_DEFAULT = 1.451
N_BG_AIR_DEFAULT = 1.0
N_BG_SIO2_DEFAULT = 1.444      # 若光栅埋入 SiO2（has_silica=True）时的背景折射率

# 用户确认的 MODE 映射：n_xx=n_yy=n_o，n_zz=n_e。
# 仿真 y 为晶体 X（膜厚法线），仿真 z 为晶体 Z（膜内光轴）。
# 入射平面为 xy，目标电场 Ez；Lumerical 二维命名为 TM，平板波导命名为 TE。
LN_ANISOTROPIC_PERMITTIVITY = True
FOM_MODE = 'fundamental TM mode'


# ============================================================================
# 全局配置（函数间共享）
# ============================================================================
_CONFIG = {
    # --- 几何 ---
    'y0': 0.0,                       # 芯层底面（= SiO2 BOX 顶面）
    'height': HEIGHT_DEFAULT,        # 芯层总厚度 400 nm
    'etch_depth': ETCH_DEPTH_DEFAULT,  # 刻蚀深度 200 nm
    'theta_tilt_deg': THETA_TILT_DEFAULT,  # 侧壁与垂直方向夹角
    'x_begin': -15.1e-6,             # 光栅起始的平板/输入侧边界
    'x_end': max(40, 2 * N_GRATES_DEFAULT + 10) * 1e-6,
    'n_grates': N_GRATES_DEFAULT,
    'min_feature_size': 0.20,        # 齿顶/槽顶最小宽度 (µm)
    'min_bottom_gap_um': 0.001,      # 槽底保持正开口的数值余量 (1 nm)，不是工艺精度声明

    # --- 材料 ---
    'n_ln_o': N_LN_O_DEFAULT,
    'n_ln_e': N_LN_E_DEFAULT,
    'ln_material_name': 'LN diagonal - 1038nm',
    'ln_eps_xx': N_LN_O_DEFAULT ** 2,
    'ln_eps_yy': N_LN_O_DEFAULT ** 2,
    'ln_eps_zz': N_LN_E_DEFAULT ** 2,
    'use_anisotropic_ln': LN_ANISOTROPIC_PERMITTIVITY,
    'n_sio2': N_SIO2_DEFAULT,

    # --- 波长 / 光源 ---
    'lambda_c': LAMBDA_C_DEFAULT,
    'theta_deg': 10.0,               # 高斯光束入射角（度）
    'polarization': 'Ez (slab TE / 2D FDTD TM)',

    # --- 可选上包层 ---
    'has_silica': False,
    'top_sio2_depth': TOP_CLAD_SIO2_DEFAULT,
}


# ============================================================================
# 状态变量（供 sweep_x 记录可行性告警，便于主流程汇总）
# ============================================================================
_LAST_GEOMETRY_REPORT = {}

# 最近一次建入 FDTD 的参数（供 _GeometryGuardedFOM 做几何惩罚判断）
_LAST_PARAMS = {'params': None}


# ============================================================================
# 几何 / 材料 基础工具
# ============================================================================
def tilt_run(config: Optional[dict] = None) -> float:
    """每单位竖直刻蚀深度的横向偏移；角度从垂直方向量起。"""
    c = _CONFIG if config is None else config
    theta = float(c['theta_tilt_deg'])
    if not np.isfinite(theta) or not 0.0 <= theta < 90.0:
        raise ValueError("theta_tilt_deg 必须满足 0 <= angle < 90（相对垂直方向）")
    return float(np.tan(np.deg2rad(theta)))


def etched_wall_run(config: Optional[dict] = None) -> float:
    """刻蚀区侧壁的横向偏移 delta = etch_depth * tan(theta_tilt)（单位 m）。

    【关键】浅刻蚀时侧壁只存在于被刻掉的 etch_depth 那一段：
    从齿顶 y = height 斜到槽底 y = height - etch_depth。
    槽底以下（height-etch_depth ~ 0）是**未被刻蚀的连续平板**，没有侧壁。
    因此约束里用的偏移量是 etch_depth*tan(theta)，而不是 height*tan(theta)。
    """
    c = _CONFIG if config is None else config
    return float(c['etch_depth']) * tilt_run(c)


def tilt_delta(config: Optional[dict] = None) -> float:
    """兼容旧名：等于 etched_wall_run()。"""
    return etched_wall_run(config)


def _ln_permittivity(config: Optional[dict] = None) -> Tuple[float, float, float]:
    """返回 x-cut LiNbO3 的相对介电常数对角分量 (eps_xx, eps_yy, eps_zz)。"""
    c = _CONFIG if config is None else config
    return (float(c['ln_eps_xx']), float(c['ln_eps_yy']), float(c['ln_eps_zz']))


def _index_vector(value):
    """Normalize API numeric arrays and object-defined index strings."""
    if isinstance(value, str):
        value = value.replace(';', ' ').replace(',', ' ').split()
    return np.asarray(value, dtype=float).flatten()


def _set_ln_material(fdtd, obj_name: str, update_only: bool = False) -> str:
    """Set and verify all three refractive indices; never silently use isotropic LN.

    The tensor axes come from _CONFIG. This function verifies API assignment,
    not the correspondence between crystal axes and simulation axes.
    """
    expected = np.sqrt(np.asarray(_ln_permittivity(), dtype=float))
    mat_name = _CONFIG.get('ln_material_name', 'LN_diagonal_1038nm')
    errors = []
    try:
        if not fdtd.materialexists(mat_name):
            material_id = fdtd.addmaterial('(n,k) Material')
            fdtd.setmaterial(material_id, 'name', mat_name)
        fdtd.setmaterial(mat_name, 'Anisotropy', 1)
        fdtd.setmaterial(mat_name, 'Refractive Index', expected.reshape(3, 1))
        fdtd.setmaterial(mat_name, 'Imaginary Refractive Index', np.zeros((3, 1)))
        actual = _index_vector(fdtd.getmaterial(mat_name, 'Refractive Index'))
        if actual.size != 3 or not np.allclose(actual, expected, rtol=0, atol=1e-6):
            raise ValueError('Index readback differs: {0} != {1}'.format(actual, expected))
        fdtd.setnamed(obj_name, 'material', mat_name)
        mode = 'material-db-anisotropic'
    except Exception as exc:
        errors.append('材料库: ' + str(exc))
        try:
            # Documented object-defined diagonal anisotropy uses the INDEX string.
            fdtd.setnamed(obj_name, 'material', '<Object defined dielectric>')
            fdtd.setnamed(obj_name, 'index', ';'.join('{:.10g}'.format(n) for n in expected))
            actual = _index_vector(fdtd.getnamed(obj_name, 'index'))
            if actual.size != 3 or not np.allclose(actual, expected, rtol=0, atol=1e-6):
                raise ValueError('Object index readback differs: {0} != {1}'.format(actual, expected))
            mode = 'object-anisotropic'
        except Exception as exc:
            errors.append('对象 index: ' + str(exc))
            raise RuntimeError('LiNbO3 各向异性设置失败，已停止计算，未回退各向同性。'
                               + ' | '.join(errors)) from exc
    if not update_only:
        print('  [材料] {0}: {1}, n(x,y,z)=({2:.4f}, {3:.4f}, {4:.4f})'.format(
            obj_name, mode, *actual))
    return mode


def material_check_report(fdtd) -> str:
    """Read the assigned material indices; do not infer polarization from TE labels."""
    lines = ['--- LiNbO3 实际材料回读 ---']
    expected = np.sqrt(np.asarray(_ln_permittivity(), dtype=float))
    for name in ('grating_poly', 'top_ln', 'top_sic'):
        if not fdtd.getnamednumber(name):
            continue
        mat = fdtd.getnamed(name, 'material')
        if mat == '<Object defined dielectric>':
            actual = _index_vector(fdtd.getnamed(name, 'index'))
        else:
            actual = _index_vector(fdtd.getmaterial(mat, 'Refractive Index'))
        if actual.size != 3 or not np.allclose(actual, expected, rtol=0, atol=1e-6):
            raise RuntimeError('{0} 材料回读不符合预期: {1}'.format(name, actual))
        lines.append('  {0}: n(x,y,z)=({1:.4f}, {2:.4f}, {3:.4f})'.format(name, *actual))
    lines.append('  以上确认赋值；晶轴与传播方向应与提供 neff 的 MODE 工程一致。')
    return '\n'.join(lines)


def prepare_2d_run(n_grates=N_GRATES_DEFAULT):
    """Create a tooth-count-specific workspace and a stable copy of the base FSP."""
    root = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(root, 'runs_2d_teeth{0}'.format(int(n_grates)))
    os.makedirs(run_dir, exist_ok=True)
    base_name = 'pid_grating_coupler_2D_TE_base.fsp'
    base = os.path.join(run_dir, base_name)
    backup = base + '.orig'
    if not os.path.isfile(backup):
        source = os.path.join(root, base_name)
        if not os.path.isfile(source):
            raise FileNotFoundError(source)
        shutil.copyfile(source, backup)
    if not os.path.isfile(base):
        shutil.copyfile(backup, base)
    return run_dir, base, backup


def simulation_x_limits():
    """Cover every allowed tooth/gap width, plus 2 um before the right boundary."""
    bounds = geometry_bounds(int(_CONFIG['n_grates']), _CONFIG['min_feature_size'])
    last_top_um = sum(upper for _, upper in bounds)
    right_um = max(30.0, float(np.ceil(last_top_um + etched_wall_run()*1e6 + 2.0)))
    return right_um * 1e-6, max(40.0, right_um + 5.0) * 1e-6


def configure_simulation_extent(fdtd):
    """Extend FDTD, lower layers and adjoint monitors for the selected tooth count."""
    right, structure_end = simulation_x_limits()
    _CONFIG['x_end'] = structure_end
    for name in ('FDTD', 'opt_fields', 'opt_fields_mesh'):
        full_name = '::model::' + name
        if fdtd.getnamednumber(full_name):
            fdtd.setnamed(full_name, 'x max', right)
    for name in ('SiO2 BOX', 'Si substrate'):
        full_name = '::model::' + name
        if fdtd.getnamednumber(full_name):
            old_end = float(fdtd.getnamed(full_name, 'x max'))
            fdtd.setnamed(full_name, 'x max', max(old_end, structure_end))
    print('  [范围] {0} 齿，FDTD x max={1:.1f} um，结构延伸到 {2:.1f} um'.format(
        _CONFIG['n_grates'], right*1e6, structure_end*1e6))


def make_base_script(script_path: str, base_sim_path: str):
    """Load the FSP by absolute path and identify a failing setup line precisely.

    The setup LSF contains one complete statement per non-comment line.
    Python supplies the path; the LSF does not depend on __DIR__ or the current
    optimizer directory. Lines are preserved so # comments remain comments.
    """
    script_path = os.path.abspath(script_path)
    base_sim_path = os.path.abspath(base_sim_path)
    if not os.path.isfile(base_sim_path):
        raise FileNotFoundError(base_sim_path)
    with open(script_path, 'r', encoding='utf-8-sig') as fh:
        lines = fh.readlines()

    def setup(fdtd):
        try:
            fdtd.load(base_sim_path)
            fdtd.switchtolayout()
        except Exception as exc:
            raise RuntimeError('加载基础工程失败: ' + base_sim_path) from exc
        for line_number, line in enumerate(lines, 1):
            statement = line.strip()
            if not statement or statement.startswith('#'):
                continue
            try:
                fdtd.eval(statement + '\n')
            except Exception as exc:
                raise RuntimeError('{0}:{1} 执行失败: {2}\nLumerical: {3}'.format(
                    script_path, line_number, statement, exc)) from exc
        configure_simulation_extent(fdtd)
        configure_source(fdtd, _CONFIG['theta_deg'])
        print('  [基础工程] LSF 设置完成: ' + os.path.basename(script_path))
    return setup


def configure_source(fdtd, theta_deg):
    """2D xy incidence plane: beam toward -y and S polarization (Ez)."""
    fdtd.setnamed('source', 'injection axis', 'y-axis')
    fdtd.setnamed('source', 'direction', 'Backward')
    fdtd.setnamed('source', 'angle theta', -float(theta_deg))
    fdtd.setnamed('source', 'polarization angle', 90)
    print('  [偏振] 入射轴 -y，倾角 {0:.1f}°，电场 Ez，目标 {1}'.format(theta_deg, FOM_MODE))


# ============================================================================
# 光栅几何生成
# ============================================================================
def grating_params_pos(params: np.ndarray,
                       output_waveguide_length: float = 0.5e-6,
                       from_nm: bool = False) -> np.ndarray:
    """生成无自交的逆时针多边形，顶点坐标单位 m。

    参数为 [x0, w0, g0, ..., w_last]，单位 µm（from_nm=True 时为 nm）。
    w/g 均为顶面宽度。内部齿的槽底左角 = 顶面左角 - delta，
    槽底右角 = 顶面右角 + delta。第一齿与左侧全高输入波导相连；
    最后一齿右侧降至残留平板。output_waveguide_length 保留作接口兼容。
    """
    p = np.asarray(params, dtype=float).flatten()
    if from_nm:
        p = p * 1e-3
    n = int(_CONFIG['n_grates'])
    if n < 1 or p.size != 2 * n or not np.all(np.isfinite(p)):
        raise ValueError("光栅参数必须包含有限数值，长度为 2*n_grates")
    h, etch = float(_CONFIG['height']), float(_CONFIG['etch_depth'])
    if not 0 < etch <= h:
        raise ValueError("必须满足 0 < etch_depth <= height")
    y0 = float(_CONFIG['y0'])
    top, floor = y0 + h, y0 + h - etch
    delta = etched_wall_run()
    widths, gaps = p[1::2] * 1e-6, p[2::2] * 1e-6
    if np.any(widths <= 0) or np.any(gaps - 2 * delta <= 0):
        raise ValueError("齿顶宽须为正，槽顶宽须大于 2*etch_depth*tan(theta_tilt_deg)")
    x_begin, x_end = float(_CONFIG['x_begin']), float(_CONFIG['x_end'])
    cursor = p[0] * 1e-6
    if cursor <= x_begin or cursor + np.sum(widths) + np.sum(gaps) + delta >= x_end:
        raise ValueError("光栅超出 x_begin/x_end；请扩大结构范围或缩小参数")

    # 沿上表面从输入端向输出端走一次，避免旧代码在起点平板上往返。
    verts = [[x_begin, y0], [x_begin, top]]
    for i, width in enumerate(widths):
        left, right = cursor, cursor + width
        if i > 0:
            verts.extend([[left - delta, floor], [left, top]])
        verts.extend([[right, top], [right + delta, floor]])
        if i < n - 1:
            cursor = right + gaps[i]
    verts.extend([[x_end, floor], [x_end, y0]])
    return np.asarray(verts[::-1], dtype=float)  # 逆时针，包含底部连续薄膜


def grating_geometry_metrics(params: np.ndarray, from_nm: bool = False) -> dict:
    """按顶面宽度计算槽底尺寸；内部完整齿下宽上窄。"""
    p = np.asarray(params, dtype=float).flatten()
    if from_nm:
        p = p * 1e-3
    n = int(_CONFIG['n_grates'])
    if n < 1 or p.size != 2 * n or not np.all(np.isfinite(p)):
        raise ValueError("参数数量或数值不正确")
    delta = etched_wall_run()
    teeth, gaps = p[1::2] * 1e-6, p[2::2] * 1e-6
    periods = teeth[:-1] + gaps
    floor_teeth, floor_gaps = teeth + 2 * delta, gaps - 2 * delta
    return {
        'delta': delta, 'eta': tilt_run(),
        'trench_floor_y': _CONFIG['y0'] + _CONFIG['height'] - _CONFIG['etch_depth'],
        'teeth_top': teeth, 'gaps_top': gaps, 'periods': periods,
        'teeth_floor': floor_teeth, 'gaps_floor': floor_gaps,
        'min_gap_base': float(np.min(floor_gaps)) if gaps.size else float('inf'),
        'min_tooth_top': float(np.min(teeth)),
        'min_tooth_floor': float(np.min(floor_teeth)),
        'min_period': float(np.min(periods)) if periods.size else float('nan'),
        'max_period': float(np.max(periods)) if periods.size else float('nan'),
        'first_period': float(periods[0]) if periods.size else float('nan'),
        'last_period': float(periods[-1]) if periods.size else float('nan'),
        'mean_period': float(np.mean(periods)) if periods.size else float('nan'),
        'tooth_self_intersect': bool(np.any(teeth <= 0)),
        'merged_at_slab': bool(np.any(floor_gaps <= 0)),
    }


def _merge_geometry_report(metrics: dict, angle_deg: float) -> None:
    """把本次几何指标并入全局报告（保留最差情况）。"""
    global _LAST_GEOMETRY_REPORT
    m = dict(metrics)
    m['source_theta_deg'] = float(angle_deg)
    try:
        prev = _LAST_GEOMETRY_REPORT.get('min_gap_base', None)
        if prev is None or m['min_gap_base'] < prev:
            _LAST_GEOMETRY_REPORT = m
    except Exception:
        _LAST_GEOMETRY_REPORT = m


def feasibility_report(params: np.ndarray, from_nm: bool = False) -> dict:
    """打印与实际多边形一致的斜壁几何指标。"""
    m = grating_geometry_metrics(params, from_nm=from_nm)
    print("\n--- 侧壁与垂直方向夹角 {0:.1f}°；刻蚀 {1:.0f} nm ---".format(
        _CONFIG['theta_tilt_deg'], _CONFIG['etch_depth'] * 1e9))
    print("  每侧偏移 {0:.2f} nm；槽底比槽顶窄 {1:.2f} nm".format(m['delta']*1e9, 2*m['delta']*1e9))
    print("  最小齿顶宽 {0:.2f} nm；最小槽底开口 {1:.2f} nm".format(
        m['min_tooth_top']*1e9, m['min_gap_base']*1e9))
    print("  首/末周期 {0:.2f}/{1:.2f} nm".format(m['first_period']*1e9, m['last_period']*1e9))
    if m['tooth_self_intersect'] or m['merged_at_slab']:
        print("  [警告] 存在非正齿宽或闭合槽底，不能建立该多边形。")
    else:
        print("  [OK] 齿顶宽及槽底开口均为正。")
    _merge_geometry_report(m, _CONFIG.get('theta_deg', float('nan')))
    return m


def geometry_bounds(n_grates: int, min_feature_size_um: float):
    """分别限制齿顶和槽顶宽度；槽底另留正开口余量。"""
    tooth_min = float(min_feature_size_um)
    margin = float(_CONFIG['min_bottom_gap_um'])
    if not np.isfinite(tooth_min) or tooth_min <= 0 or not np.isfinite(margin) or margin <= 0:
        raise ValueError("最小顶面特征和槽底余量必须为正")
    gap_min = max(tooth_min, 2 * etched_wall_run() * 1e6 + margin)
    if max(tooth_min, gap_min) >= 1.0:
        raise ValueError("当前侧壁角要求的最小宽度超过优化上限 1 µm")
    bounds = [(-3.0, 3.0)]
    for i in range(int(n_grates)):
        bounds.append((tooth_min, 1.0))
        if i < int(n_grates) - 1:
            bounds.append((gap_min, 1.0))
    return bounds


def etched_grating(params: np.ndarray, fdtd, update_only: bool = False):
    """lumopt 回调：在 FDTD 中创建/更新 LiNbO3 光栅多边形。"""
    verts = grating_params_pos(params)
    _LAST_PARAMS['params'] = np.array(params, dtype=float).flatten()
    if not update_only:
        fdtd.addpoly()
        fdtd.set("name", "grating_poly")
        fdtd.setnamed("grating_poly", "x", 0)
        fdtd.setnamed("grating_poly", "y", 0)
        fdtd.setnamed("grating_poly", "z", 0)
        _set_ln_material(fdtd, "grating_poly", update_only=update_only)
    fdtd.setnamed("grating_poly", "vertices", verts)
    return verts


def make_trench_penalty(min_gap_um: float = 0.0, n_grates: int = N_GRATES_DEFAULT):
    """构造 lumopt 优化器的 penalty_fun / penalty_jac。

    约束：每个齿间槽在槽底都必须保持张开。槽顶宽 g_i 在槽底变成 g_i - 2*delta，
    要求 g_i > 2*delta（即槽底净间距 > 0）。

        violation = (2*delta + min_gap_um) - g_i      （只取正的部分）
        penalty   = -PENALTY_WEIGHT * sum(violation)   （单位 µm）

    lumopt 将 penalty 加入待最大化的 FOM，因此惩罚取负，违反越多越不利。
    min_gap_um 为额外槽底开口余量；违反时对槽顶宽的导数为正。
    """
    weight = 0.1                     # 每 µm 违反量 -> FOM 惩罚 0.1，远小于典型 FOM
    n_gap = max(int(n_grates) - 1, 0)
    floor = 2.0 * etched_wall_run() * 1e6 + float(min_gap_um)   # 需要的槽顶宽 (µm)

    def penalty_fun(params):
        p = np.asarray(params, dtype=float).flatten()
        if n_gap == 0:
            return 0.0
        gaps = np.array([p[2 * i + 2] for i in range(n_gap)], dtype=float)
        viol = np.maximum(floor - gaps, 0.0)
        total = float(np.sum(viol))
        if total > 0.0 and not penalty_fun.warned:
            print("  [约束] 槽顶宽低于 {0:.3f} µm（槽底将粘连），"
                  "已施加惩罚 {1:.3f}".format(floor, weight * total))
            penalty_fun.warned = True
        return -weight * total

    def penalty_jac(params):
        p = np.asarray(params, dtype=float).flatten()
        jac = np.zeros_like(p)
        for i in range(n_gap):
            if p[2 * i + 2] < floor:
                jac[2 * i + 2] = weight
        return jac

    penalty_fun.warned = False
    return penalty_fun, penalty_jac


class _GeometryGuardedFOM(object):
    """把几何可行性检查包在 FOM 外面（备用方案，run_optimization 默认不用它）。

    run_optimization() 现在走 lumopt 自带的 penalty_fun / penalty_jac（见上），
    因为那是官方支持且经过验证的路径。本类保留作为"软约束"的替代实现，
    并在 tools/test_offline.py 中作为几何逻辑的测试载体：
    对违反约束的参数做乘性相对惩罚（FOM 量级差异大时比绝对惩罚更稳）。
    """

    def __init__(self, inner, min_gap, geometry_check):
        self.inner = inner
        self.min_gap = float(min_gap)
        self.geometry_check = geometry_check
        self._warned = 0

    def __getattr__(self, name):
        # 只在实际属性找不到时触发；inner 在 __init__ 里已赋值，不会递归
        return getattr(self.__dict__['inner'], name)

    def get_fom(self, sim):
        fom_raw, fom_wavelength = self.inner.get_fom(sim)
        try:
            params = _LAST_PARAMS['params']
            if params is None or self.min_gap <= 0:
                return fom_raw, fom_wavelength
            m = self.geometry_check(np.asarray(params, dtype=float))
            worst = float(np.min(m['gaps_floor']))       # 槽底相邻齿净间距（可为负）
            if worst < 0.0:
                viol = -worst / self.min_gap
                penalty = max(0.5, 1.0 - 0.5 * viol)
                if self._warned < 3:
                    print("  [几何惩罚] 最窄槽底 = {0:.1f} nm（已闭合），"
                          "FOM 乘以 {1:.3f}".format(worst * 1e9, penalty))
                    self._warned += 1
                return fom_raw * penalty, fom_wavelength
        except Exception:
            pass
        return fom_raw, fom_wavelength


# ============================================================================
# 初始参数（由 MODE 提取的 neff 生成，单位 nm）
# ============================================================================
def grating_params_pos0(initial_params: dict) -> Tuple[np.ndarray, np.ndarray]:
    """用已读取的 neff 生成相位匹配初值，并保证槽底保持张开。

    返回顶点(m)与参数 record(nm)。倾角来自 theta_tilt_deg，按垂直方向定义。
    占空比 F 是齿顶宽/周期；相位匹配公式只是供 FDTD 优化使用的初值近似。
    """
    for key in ('height', 'etch_depth', 'n_grates', 'lambda_c', 'theta_tilt_deg'):
        if key in initial_params:
            _CONFIG[key] = initial_params[key]
    n = int(_CONFIG['n_grates'])
    a, b = float(initial_params['a']), float(initial_params['b'])
    _, _CONFIG['x_end'] = simulation_x_limits()
    wavelength = float(_CONFIG['lambda_c'])
    if not (np.isfinite(a) and np.isfinite(b) and a > 0 and b >= 0 and wavelength > 0):
        raise ValueError("有效折射率生成的 a/b 或波长无效")
    bounds = geometry_bounds(n, _CONFIG['min_feature_size'])
    wmin = bounds[1][0] * 1e-6
    gmin = bounds[2][0] * 1e-6 if n > 1 else wmin
    # w = F*lambda/(a+bF); g = (1-F)*lambda/(a+bF).
    if wavelength <= wmin * b:
        raise ValueError("当前最小齿宽无法与相位匹配周期兼容")
    Flo = wmin * a / (wavelength - wmin * b)
    Fhi = (wavelength - gmin * a) / (wavelength + gmin * b)
    Flo, Fhi = max(Flo, 1e-6), min(Fhi, 1-1e-6)
    if Flo >= Fhi:
        raise ValueError("当前侧壁角、刻蚀深度和最小宽度无可行初值；请调整这些设置")
    x0 = float(initial_params['x0']) * 1e-6
    cursor = x0
    record = np.zeros(2*n)
    record[0] = x0 * 1e9
    for i in range(n):
        raw = float(initial_params['f0']) - float(initial_params['R']) * 1e6 * (cursor-x0)
        F = float(np.clip(raw, Flo, Fhi))
        period = wavelength / (a + F*b)
        record[2*i+1] = F * period * 1e9
        if i < n-1:
            record[2*i+2] = (1-F) * period * 1e9
        cursor += period
    return grating_params_pos(record, from_nm=True), record


def grating_params_from_class(gc, theta_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """便捷入口：由 gcConfig 对象 + 入射角生成 (verts, record)。"""
    initial_params = gc.to_dict(theta_deg)
    return grating_params_pos0(initial_params)


# ============================================================================
# 光源位置扫描（sweep source position）
# ============================================================================
def sweep_x(fdtd, theta_in_func, vtx_infunc, lamda_c1,
            has_silica: Optional[bool] = None,
            bandwidth: float = 0.0,
            save: bool = True) -> Tuple[float, float]:
    """在基础 .fsp 里加入 LiNbO3 结构，扫描入射光位置，返回 (Tmax, Tpos)。

    vtx_infunc 使用与参考脚本相同的相对坐标约定：y = 0 为薄膜底面。
    注意：基础 .fsp 的 setup script 已经用 thick_sio2 摆好了 SiO2 BOX / Si 衬底，
    因此本函数不再创建底部 SiO2，只在需要时创建 **上包层** SiO2（has_silica=True）。
    """
    if has_silica is None:
        has_silica = bool(_CONFIG.get('has_silica', False))

    height = float(_CONFIG['height'])
    etch_depth = float(_CONFIG['etch_depth'])
    delta = tilt_delta()
    tau = delta / height
    x_begin = float(_CONFIG['x_begin'])
    x_end = float(_CONFIG['x_end'])
    n_vtx = len(vtx_infunc)

    fdtd.switchtolayout()
    fdtd.groupscope('::model')
    configure_simulation_extent(fdtd)
    for stale in ('top_ln', 'top_sic', 'grating_poly'):
        if fdtd.getnamednumber(stale):
            fdtd.select(stale)
            fdtd.delete()

    # ---------------- 可选：SiO2 上包层（沿光栅形貌共形覆盖） ----------------
    if has_silica:
        top_clad = float(_CONFIG['top_sio2_depth'])
        y1 = height - etch_depth                       # = 200 nm，平板顶面
        # 只取"窗口上边界"顶点 (y >= y1)，向上平移 top_clad；平板内的角点会
        # 因为被抬到同一高度而自动退化掉，无需特殊处理。
        clad_pts = [[x_begin, y1]]                     # 左下角起点
        for k in range(1, n_vtx - 1):
            y_src = float(vtx_infunc[k][1])
            if y_src < y1 - 1e-12:
                continue
            clad_pts.append([float(vtx_infunc[k][0]), max(y_src, y1) + top_clad])
        clad_pts.append([x_begin, y1 + top_clad])      # 左上角，闭合
        clad_poly = np.array(clad_pts, dtype=float)

        fdtd.addpoly()
        fdtd.set("name", "top_sio2")
        fdtd.setnamed("top_sio2", "x", 0)
        fdtd.setnamed("top_sio2", "y", 0)
        fdtd.setnamed("top_sio2", "z", 0)
        fdtd.setnamed("top_sio2", "index", float(_CONFIG['n_sio2']))
        fdtd.setnamed("top_sio2", "vertices", clad_poly)

    # ---------------- LiNbO3 光栅本体 ----------------
    fdtd.addpoly()
    fdtd.set("name", "top_ln")
    fdtd.setnamed("top_ln", "x", 0)
    fdtd.setnamed("top_ln", "y", 0)
    fdtd.setnamed("top_ln", "z", 0)
    _set_ln_material(fdtd, "top_ln")
    fdtd.setnamed("top_ln", "vertices", vtx_infunc)

    # ---------------- 光源 / 波长 ----------------
    fdtd.setglobalsource("center wavelength", float(lamda_c1))
    fdtd.setglobalsource("wavelength span", float(bandwidth))
    configure_source(fdtd, theta_in_func)

    if abs(float(theta_in_func)) < 1e-9:
        print("  [提示] 入射角为 0°：此时 PhaseMatch / 光栅公式里的 "
              "n_bg*sin(theta) 项为 0，耦合是垂直入射的对称情形。")

    fdtd.runsweep("sweep source position")

    sweep_pos = np.atleast_1d(fdtd.getsweepdata("sweep source position", "x"))
    sweep_T = np.atleast_1d(fdtd.getsweepdata("sweep source position", "T"))
    i_max = int(np.argmax(sweep_T))
    Tmax = float(sweep_T[i_max])
    Tpos = float(np.atleast_1d(sweep_pos[i_max])[0])
    print("Max transmission: {0:.2f} %".format(Tmax * 100))
    print("Position: {0:.3f} um".format(Tpos * 1e6))

    # 顺手核对材料是否被正确赋值（各向异性最容易出错的地方）
    print(material_check_report(fdtd))

    fdtd.switchtolayout()
    fdtd.setnamed("source", "x", Tpos)
    fdtd.select("top_ln")
    fdtd.delete()
    if has_silica:
        fdtd.select("top_sio2")
        fdtd.delete()
    if save:
        fdtd.save()
    return Tmax, Tpos


def make_file_plotter():
    """Keep lumopt snapshots and history without creating a GUI figure window."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from lumopt.utilities.plotter import Plotter, SnapShots

    class FilePlotter(Plotter):
        def __init__(self):
            self.plot_history = False
            self.plot_fields = True
            self.movie = True
            # A standalone canvas has no GUI window or close-event lifecycle.
            self.fig = Figure(figsize=(12, 10))
            FigureCanvasAgg(self.fig)
            axes = self.fig.subplots(nrows=2, ncols=2, squeeze=False)
            self.ax = list(axes.T.flat)  # Match lumopt's FOM/eps/field/gradient order.
            self.writer = SnapShots(fps=2, metadata=dict(
                title='Optimization', artist='lumopt',
                comment='Continuous adjoint optimization'))

        def draw_and_save(self):
            # The stock implementation calls pyplot.tight_layout(), which can
            # recreate a GUI figure even when this figure has an Agg canvas.
            self.fig.tight_layout()
            self.fig.canvas.draw()
            if self.movie:
                self.writer.grab_frame()
                print('Saved frame (background; no plot window)', flush=True)

    return FilePlotter()


# ============================================================================
# 优化
# ============================================================================
def run_optimization(lambda_c_nm: float = LAMBDA_C_DEFAULT * 1e9,
                     bandwidth_nm: float = 50,
                     height_nm: float = HEIGHT_DEFAULT * 1e9,
                     etch_depth_nm: float = ETCH_DEPTH_DEFAULT * 1e9,
                     theta_tilt_deg: float = THETA_TILT_DEFAULT,
                     theta_deg: float = 10.0,
                     n_grates: int = N_GRATES_DEFAULT,
                     min_feature_size_um: float = 0.20,
                     n_ln_e: float = N_LN_E_DEFAULT,
                     n_ln_o: float = N_LN_O_DEFAULT,
                     n_sio2: float = N_SIO2_DEFAULT,
                     fom_case: int = 2,
                     norm_p: int = 2,
                     max_iter: int = 200,
                     lambda_pts: Optional[int] = None,
                     initial_params: Optional[np.ndarray] = None,
                     initial_params_file: Optional[str] = None,
                     initial_params_from_nm: bool = False,
                     base_script: str = 'pid_grating_coupler_2D_TE_base.lsf',
                     base_sim: str = "pid_grating_coupler_2D_TE_base.fsp",
                     working_dir: Optional[str] = None,
                     source_theta: Optional[float] = None,
                     save_results_flag: bool = True,
                     output_dir: Optional[str] = None) -> Tuple:
    """LiNbO3 光栅耦合器逆向设计主函数。

    光学/结构参数默认值即目标器件（1038 nm / 400 nm LN / 200 nm 刻蚀 /
    x-cut TE / 侧壁与垂直方向夹角 30°，等价于与膜面夹角 60°）。
    """
    _CONFIG['height'] = height_nm * 1e-9
    _CONFIG['etch_depth'] = etch_depth_nm * 1e-9
    _CONFIG['theta_tilt_deg'] = float(theta_tilt_deg)
    _CONFIG['n_grates'] = int(n_grates)
    _CONFIG['lambda_c'] = lambda_c_nm * 1e-9
    _CONFIG['min_feature_size'] = float(min_feature_size_um)
    _CONFIG['n_ln_e'] = float(n_ln_e)
    _CONFIG['n_ln_o'] = float(n_ln_o)
    _CONFIG['ln_eps_xx'] = float(n_ln_o) ** 2
    _CONFIG['ln_eps_yy'] = float(n_ln_o) ** 2
    _CONFIG['ln_eps_zz'] = float(n_ln_e) ** 2
    _CONFIG['n_sio2'] = float(n_sio2)
    _CONFIG['theta_deg'] = float(theta_deg if source_theta is None else source_theta)
    _, _CONFIG['x_end'] = simulation_x_limits()

    cur_path = os.path.dirname(os.path.realpath(__file__)) or os.getcwd()
    result_path = os.path.abspath(output_dir) if output_dir is not None else os.path.join(
        cur_path, 'runs_2d_teeth{0}'.format(n_grates))

    lambda_start = lambda_c_nm - bandwidth_nm / 2.0
    lambda_end = lambda_c_nm + bandwidth_nm / 2.0
    if lambda_pts is None:
        lambda_pts = 1 if bandwidth_nm == 0 else 101

    # ---------------- 初始参数 ----------------
    if initial_params_file is not None:
        file_path = initial_params_file
        if not os.path.isabs(file_path):
            file_path = os.path.join(cur_path, file_path)
        with open(file_path, 'r', encoding='utf-8') as fh:
            initial_params = np.array(json.load(fh), dtype=float)
        print("从文件加载初始参数: {0}（{1} 个）".format(initial_params_file, initial_params.size))

    if initial_params is None:
        initial_params = np.zeros(2 * n_grates)
        for i in range(n_grates):
            initial_params[i * 2] = 0.2
            initial_params[i * 2 + 1] = 0.4 * ((i + 1) / (n_grates + 1))
        initial_params[0] = 0
        print("使用自动生成的初始参数")
    elif initial_params_from_nm:
        initial_params = np.asarray(initial_params, dtype=float).flatten() * 1e-3
        print("初始参数已按 nm -> µm 换算")

    n_params = int(np.asarray(initial_params).size)
    if n_params != 2 * n_grates:
        raise ValueError("初始参数数量 {0} 与 2*n_grates={1} 不一致".format(n_params, 2 * n_grates))

    # 齿顶宽按工艺下限；槽顶宽另加双侧偏移后的开口约束。
    bounds = geometry_bounds(n_grates, min_feature_size_um)
    initial_params = np.clip(np.asarray(initial_params, dtype=float),
                             [b[0] for b in bounds], [b[1] for b in bounds])
    grating_params_pos(initial_params)  # 建立 CAD 前验证闭合槽和范围。
    feasibility_report(initial_params)

    # ---------------- 几何 / FOM / 优化器 ----------------
    geometry = ParameterizedGeometry(
        func=etched_grating,
        initial_params=initial_params,
        bounds=bounds,
        dx=1e-5,
    )

    if fom_case == 1:
        target_T_fwd = lambda wl: np.hamming(wl.size)  # noqa: E731
    elif fom_case == 2:
        target_T_fwd = lambda wl: np.ones(wl.size)     # noqa: E731
    elif fom_case == 3:
        target_T_fwd = lambda wl: 0.5 * np.ones(wl.size)  # noqa: E731
    else:
        raise ValueError("fom_case 必须是 1, 2 或 3")

    base_fom = ModeMatch(
        monitor_name='fom',
        mode_number=FOM_MODE,
        direction='Backward',
        target_T_fwd=target_T_fwd,
        norm_p=norm_p,
    )
    # lumopt 的 penalty_fun 加在最大化的 FOM 上，几何违反量对应负值，
    # 用它来约束"槽在槽底不得闭合"，比自行包装 FOM 更稳妥。
    penalty_fun, penalty_jac = make_trench_penalty(_CONFIG['min_bottom_gap_um'], n_grates)
    fom = base_fom

    optimizer = ScipyOptimizers(
        max_iter=max_iter,
        method='L-BFGS-B',
        scaling_factor=1,
        pgtol=1e-6,
        penalty_fun=penalty_fun,
        penalty_jac=penalty_jac,
    )

    script_path = base_script
    if not os.path.isabs(script_path):
        script_path = os.path.join(cur_path, script_path)
    sim_path = base_sim if os.path.isabs(base_sim) else os.path.join(cur_path, base_sim)
    base_script_loaded = make_base_script(script_path, sim_path)

    wavelengths = Wavelengths(
        start=lambda_start * 1e-9,
        stop=lambda_end * 1e-9,
        points=lambda_pts,
    )

    src_theta = _CONFIG['theta_deg']
    if working_dir is None:
        dir_name = ('source_theta={0}_tilt{1:.0f}deg_LN{2:.0f}nm_etch{3:.0f}nm_'
                    'FOM={4}_p={5}_lamb{6:.0f}_band{7}_min{8:.0f}').format(
                        src_theta, theta_tilt_deg, height_nm, etch_depth_nm,
                        fom_case, norm_p, lambda_c_nm, bandwidth_nm,
                        min_feature_size_um * 1e3)
        working_dir = os.path.join(result_path, dir_name)

    opt = Optimization(
        base_script=base_script_loaded,
        wavelengths=wavelengths,
        fom=fom,
        geometry=geometry,
        optimizer=optimizer,
        use_var_fdtd=False,
        hide_fdtd_cad=False,
        use_deps=True,
        plot_history=False,
        store_all_simulations=False,
        save_global_index=False,
        label=None,
    )
    # plot_history=False only hides parameter history; lumopt still creates a
    # live figure by default. Supply a file-only plotter before init_plotter().
    opt.plotter = make_file_plotter()

    print("\n" + "=" * 64)
    print("开始优化（LiNbO3 x-cut 光栅耦合器）")
    print("  中心波长 : {0:.1f} nm".format(lambda_c_nm))
    print("  带宽     : {0} nm  ({1:.1f} - {2:.1f} nm)".format(bandwidth_nm, lambda_start, lambda_end))
    print("  薄膜/刻蚀: {0:.0f} nm / {1:.0f} nm".format(height_nm, etch_depth_nm))
    print("  侧壁倾角 : {0:.1f}° (相对垂直方向, delta = {1:.1f} nm)".format(
        theta_tilt_deg, tilt_delta() * 1e9))
    print("  材料     : n(x,y,z)=({0:.4f},{0:.4f},{1:.4f})；目标 Ez".format(n_ln_o, n_ln_e))
    print("  光栅数量 : {0}".format(n_grates))
    print("  FOM      : case {0}, norm_p = {1}".format(fom_case, norm_p))
    print("  最大迭代 : {0}".format(max_iter))
    print("  工作目录 : {0}".format(working_dir))
    print("  迭代图   : 后台保存 optimization*.png，不弹出绘图窗口")
    print("=" * 64 + "\n")

    previous_directory = os.getcwd()
    try:
        result = opt.run(working_dir=working_dir)
    finally:
        # lumopt changes Python's process directory, including on initialization errors.
        os.chdir(previous_directory)
    opt_params = np.atleast_1d(result[1])

    print("\n" + "=" * 64)
    print("优化完成！最终 FOM: {0}".format(result[0]))
    print("=" * 64 + "\n")

    feasibility_report(opt_params)

    if save_results_flag:
        save_results(opt_params, result_path, bandwidth_nm, fom_case, norm_p,
                     sim_path, src_theta)

    return result


def save_results(opt_params: np.ndarray,
                 cur_path: str,
                 bandwidth_nm: float,
                 fom_case: int,
                 norm_p: int,
                 base_sim: str,
                 source_theta: float = 10.0) -> None:
    """保存优化结果：参数 txt/json、几何指标 csv，以及带几何的 .fsp。"""
    record_dir = os.path.join(cur_path, "record_data")
    os.makedirs(record_dir, exist_ok=True)

    lambda_c = _CONFIG.get('lambda_c', LAMBDA_C_DEFAULT)
    min_feature_size = _CONFIG.get('min_feature_size', 0.1)
    theta_tilt = _CONFIG['theta_tilt_deg']
    n_grates = int(_CONFIG['n_grates'])

    base_name = ('FOM={0}_p={1}_lamb{2:.0f}_band{3}_min{4:.1f}_'
                 'tilt{5:.0f}_source{6:.1f}deg').format(
                     fom_case, norm_p, lambda_c * 1e9, bandwidth_nm,
                     min_feature_size * 1e3, theta_tilt, source_theta)
    result_file = base_name + ".json"
    txt_file = base_name + ".txt"
    csv_file = base_name + "_geometry.csv"
    sim_file = base_name + ".fsp"

    # 参数 txt：[顶面齿宽, 齿左侧位置(相对第一个齿)]，单位 µm
    save = np.zeros((n_grates, 2))
    x_cursor = 0.0
    for i in range(n_grates):
        w = opt_params[2 * i + 1]
        save[i, 0] = w
        save[i, 1] = x_cursor
        if i < n_grates - 1:
            x_cursor += w + opt_params[2 * i + 2]
    np.savetxt(os.path.join(record_dir, txt_file), save,
               header='tooth_top_width_um  tooth_left_x_um(relative)', fmt='%.6f')

    with open(os.path.join(record_dir, result_file), "w", encoding='utf-8') as fh:
        json.dump({"initial_params_um": np.asarray(opt_params).tolist(),
                   "units": "um",
                   "n_grates": n_grates,
                   "param_order": "[x0, w0, g0, w1, g1, ...]",
                   "lambda_c_nm": lambda_c * 1e9,
                   "height_nm": _CONFIG['height'] * 1e9,
                   "etch_depth_nm": _CONFIG['etch_depth'] * 1e9,
                   "theta_tilt_deg": theta_tilt,
                   "theta_tilt_reference": "vertical",
                   "sidewall_offset_nm": etched_wall_run() * 1e9,
                   "n_ln_o": _CONFIG['n_ln_o'],
                   "n_ln_e": _CONFIG['n_ln_e'],
                   "n_xyz": np.sqrt(_ln_permittivity()).tolist(),
                   "fom_mode": FOM_MODE,
                   "polarization": _CONFIG.get('polarization', 'TE')},
                  fh, indent=4)

    metrics = grating_geometry_metrics(opt_params)
    with open(os.path.join(record_dir, csv_file), "w", encoding='utf-8') as fh:
        fh.write("index,tooth_top_nm,gap_top_nm,period_nm,"
                 "tooth_at_floor_nm,gap_at_floor_nm\n")
        n_pairs = metrics['periods'].size
        for i in range(n_grates):
            gap_nm = metrics['gaps_top'][i] * 1e9 if i < n_pairs else float('nan')
            per_nm = metrics['periods'][i] * 1e9 if i < n_pairs else float('nan')
            gapb_nm = metrics['gaps_floor'][i] * 1e9 if i < n_pairs else float('nan')
            fh.write("{0},{1:.3f},{2:.3f},{3:.3f},{4:.3f},{5:.3f}\n".format(
                i,
                metrics['teeth_top'][i] * 1e9, gap_nm, per_nm,
                metrics['teeth_floor'][i] * 1e9, gapb_nm))

    # 保存带几何的 .fsp
    fsp_in = os.path.join(cur_path, base_sim)
    if os.path.exists(fsp_in):
        with lumapi.FDTD(filename=fsp_in, hide=True) as fdtd:
            fdtd.switchtolayout()
            configure_simulation_extent(fdtd)
            verts = grating_params_pos(opt_params)
            fdtd.addpoly()
            fdtd.set("name", "grating_poly")
            fdtd.setnamed("grating_poly", "x", 0)
            fdtd.setnamed("grating_poly", "y", 0)
            fdtd.setnamed("grating_poly", "z", 0)
            _set_ln_material(fdtd, "grating_poly", update_only=True)
            fdtd.setnamed("grating_poly", "vertices", verts)
            fdtd.save(os.path.join(record_dir, sim_file))
    else:
        print("  [警告] 找不到基础 .fsp：{0}，跳过 .fsp 保存".format(fsp_in))

    print("\n结果已保存到: {0}".format(record_dir))
    print("- 参数文件: {0}".format(result_file))
    print("- 数据文件: {0}".format(txt_file))
    print("- 几何指标: {0}".format(csv_file))
    print("- 仿真文件: {0}".format(sim_file))


# ============================================================================
# 单次运行示例（参数即目标器件；直接 python opt.py 即可跑一轮）
# ============================================================================
if __name__ == "__main__":
    from initial_params.initial_params import gcConfig

    gc = gcConfig(theta_tilt_deg=THETA_TILT)
    theta_deg = 10.0

    initial_params = gc.to_dict(theta_deg)
    vtx, record = grating_params_pos0(initial_params)
    print("初始参数 record (nm):\n{0}".format(record))

    run_dir, fsp_path, fsp_backup = prepare_2d_run(gc.n_grates)
    shutil.copyfile(fsp_backup, fsp_path)
    already_run = False
    if not already_run and os.path.exists(fsp_path):
        with lumapi.FDTD(filename=fsp_path) as fdtd_sim:
            sweep_x(fdtd_sim, theta_deg, vtx, gc.lambda_c)

    result = run_optimization(
        lambda_c_nm=gc.lambda_c * 1e9,       # 1038 nm
        bandwidth_nm=50,
        height_nm=gc.height * 1e9,           # 400 nm
        etch_depth_nm=gc.etch_depth * 1e9,   # 200 nm
        theta_tilt_deg=THETA_TILT_DEFAULT,   # 与垂直方向夹角（默认 30°）
        n_grates=gc.n_grates,
        fom_case=2,
        max_iter=50,
        initial_params=record,
        initial_params_from_nm=True,         # record 是 nm
        source_theta=theta_deg,
        base_sim=fsp_path,
        output_dir=run_dir,
    )
    print("优化参数个数: {0}".format(len(result[1])))
    print("前 10 个参数: {0}".format(result[1][:10]))
