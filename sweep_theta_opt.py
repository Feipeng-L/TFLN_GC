"""
多入射角：先扫光源位置，再逐个角度做逆向设计（薄膜铌酸锂 x-cut 光栅耦合器）
================================================================================
由 Test12 的同名脚本改造。目标器件：

    400 nm x-cut LiNbO3（浅刻蚀 200 nm）/ 3 µm SiO2 BOX / 空气上包层
    中心波长 1038 nm，TE（n_e = 2.1574），侧壁倾角 30°（相对垂直方向）

运行：
    cd <本目录>
    python .\\sweep_theta_opt.py

本脚本会先调用 opt.sweep_x() 扫描光源位置，再调用 opt.run_optimization()。
上一次扫描会把光源位置写回基础 .fsp，因此再次运行前会基于备份自动复位，
保证每个角度的起点一致（不会累积偏移）。

输出：runs_2d_teeth20/ 下的 theta_vs_data*.csv/txt、record_data/ 和优化目录。
"""

import os
import csv
import shutil
import sys
import time
import traceback

import numpy as np
from opt import THETA_TILT, prepare_2d_run

# ---------------------------------------------------------------------------
# Lumerical API 路径
# ---------------------------------------------------------------------------
LUMERICAL_API_PATHS = [
    r"D:\Program Files\ANSYS Inc\v261\Lumerical\api\python",
    r"D:\Program Files\ANSYS Inc\v251\Lumerical\api\python",
]
_api_ok = False
for _p in LUMERICAL_API_PATHS:
    if os.path.exists(_p):
        if _p not in sys.path:
            sys.path.append(_p)
        try:
            import lumapi  # noqa: F401
            print("Lumerical API 导入成功：" + _p)
            _api_ok = True
            break
        except Exception as _e:
            print("警告：{0} 导入失败：{1}".format(_p, _e))
if not _api_ok:
    print("错误：找不到可用的 Lumerical API 路径，请修改 LUMERICAL_API_PATHS。")

from opt import run_optimization, sweep_x, grating_params_pos0, feasibility_report  # noqa: E402

# ---------------------------------------------------------------------------
# 目标器件参数
# ---------------------------------------------------------------------------
LAMBDA_C = 1038e-9
HEIGHT = 400e-9
ETCH_DEPTH = 200e-9
BOX_SIO2 = 3e-6
N_LN_O = 2.2338
N_LN_E = 2.1574         # x-cut + TE
POLARIZATION = 'TE'
HAS_SILICA = False      # 光栅上方为空气

BANDWIDTH_NM = 50
FOM_CASE = 1            # 1 = Hamming（旧脚本原设置）；2 = 平坦；3 = 0.5 平坦
NORM_P = 2
MAX_ITER = 40
MIN_FEATURE_UM = 0.20   # 齿顶/槽顶最小宽度；槽顶另受斜壁开口约束
THETA_ARRAY = np.array([2.0, 3.0, 4.0])  # 依次优化 2°、3°、4°，每个角度单独扫描光源位置


def _safe_name(name):
    """把工作目录名中的 Windows 非法字符替换掉（原脚本的 '=' 无碍，冒号会有问题）。"""
    for ch in '<>:"/\\|?*':
        name = name.replace(ch, '_')
    return name


def _save_sweep_tables(directory, completed, failed):
    """Keep each successful angle paired with its own source position and FOM."""
    os.makedirs(directory, exist_ok=True)
    rows = np.asarray(completed, dtype=float).reshape(-1, 4)
    np.savetxt(os.path.join(directory, 'theta_vs_data.txt'), rows[:, [0, 3]])
    np.savetxt(os.path.join(directory, 'theta_vs_data.csv'), rows[:, [0, 3]],
               delimiter=',', header='theta,fom', comments='')
    with open(os.path.join(directory, 'theta_vs_data_detail.csv'), 'w',
              encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['theta_deg', 'Tmax_initial', 'Tpos_um', 'FOM_optimized'])
        writer.writerows((theta, tmax, pos*1e6, score)
                         for theta, tmax, pos, score in completed)
    failed_file = os.path.join(directory, 'theta_vs_data_failed.csv')
    with open(failed_file, 'w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['theta_deg', 'error'])
        writer.writerows(failed)


def _log_failure(directory, theta, stage):
    path = os.path.join(directory, 'optimization_errors.log')
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write('\n[{0}] theta={1}, stage={2}\n'.format(
            time.strftime('%Y-%m-%d %H:%M:%S'), theta, stage))
        stream.write(traceback.format_exc())
    print('完整错误记录: ' + path)


def main():
    from initial_params.initial_params import gcConfig

    gc = gcConfig(polarization=POLARIZATION, lambda_c=LAMBDA_C, theta_tilt_deg=THETA_TILT)
    assert abs(gc.theta_tilt_deg - THETA_TILT) < 1e-9, (
        "gcConfig 的侧壁倾角 {0}° 与脚本的 THETA_TILT={1}° 不一致，"
        "请检查 opt.py 的 THETA_TILT 设置。".format(
            gc.theta_tilt_deg, THETA_TILT))
    print("neff 来源: {0}；neff_thin={1:.4f}, neff_thick={2:.4f}".format(
        gc.neff_source, gc.neff_thin, gc.neff_thick))

    current_dir, fsp_base, fsp_backup = prepare_2d_run(gc.n_grates)
    print("光栅数量: {0}；参数数量: {1}；输出目录: {2}".format(
        gc.n_grates, 2*gc.n_grates, current_dir))

    # 每个角度都从干净的 base 开始，避免 sweep_x 写入的光源位置在角度之间累积
    theta_array = THETA_ARRAY

    completed, failed = [], []
    _save_sweep_tables(current_dir, completed, failed)
    t_start = time.time()

    for theta in theta_array:
        print("\n" + "=" * 74)
        print("入射角 {0:.1f}°  (共 {1} 个角度, 已用时 {2:.0f} s)".format(
            theta, len(theta_array), time.time() - t_start))
        print("=" * 74)

        initial_params = gc.to_dict(theta)
        vtx, record = grating_params_pos0(initial_params)
        feasibility_report(record, from_nm=True)

        shutil.copyfile(fsp_backup, fsp_base)      # 复位基础工程
        try:
            with lumapi.FDTD(filename=fsp_base) as fdtd_sim:
                Tmax, Tpos = sweep_x(fdtd_sim, theta_in_func=theta,
                                     vtx_infunc=vtx, lamda_c1=gc.lambda_c,
                                     has_silica=HAS_SILICA)
        except Exception as exc:
            _log_failure(current_dir, theta, 'sweep_x')
            print("[跳过] 角度 {0:.1f}° 的光源位置扫描失败：{1}".format(theta, exc))
            failed.append((theta, 'sweep_x: {0}'.format(exc)))
            _save_sweep_tables(current_dir, completed, failed)
            continue

        work_dir = os.path.join(
            current_dir,
            _safe_name('source_theta={0}_tilt{1:.0f}deg_LN{2:.0f}nm_etch{3:.0f}nm_'
                       'FOM={4}_p={5}_lamb{6:.0f}_band{7}_min{8:.0f}'.format(
                           theta, THETA_TILT, HEIGHT * 1e9, ETCH_DEPTH * 1e9,
                           FOM_CASE, NORM_P, LAMBDA_C * 1e9, BANDWIDTH_NM,
                           MIN_FEATURE_UM * 1e3)))
        try:
            result = run_optimization(
                lambda_c_nm=LAMBDA_C * 1e9,
                bandwidth_nm=BANDWIDTH_NM,
                height_nm=HEIGHT * 1e9,
                etch_depth_nm=ETCH_DEPTH * 1e9,
                theta_tilt_deg=THETA_TILT,
                theta_deg=theta,
                n_grates=gc.n_grates,
                n_ln_e=N_LN_E,
                n_ln_o=N_LN_O,
                fom_case=FOM_CASE,
                norm_p=NORM_P,
                max_iter=MAX_ITER,
                min_feature_size_um=MIN_FEATURE_UM,
                initial_params=record,
                initial_params_from_nm=True,      # record 的单位是 nm
                working_dir=work_dir,
                source_theta=theta,
                base_sim=fsp_base,
                output_dir=current_dir,
            )
        except Exception as exc:
            _log_failure(current_dir, theta, 'run_optimization')
            print("[跳过] 角度 {0:.1f}° 的优化失败：{1}".format(theta, exc))
            failed.append((theta, 'run_optimization: {0}'.format(exc)))
            _save_sweep_tables(current_dir, completed, failed)
            continue

        completed.append((float(theta), Tmax, Tpos, float(result[0])))
        _save_sweep_tables(current_dir, completed, failed)
        print("角度 {0:.1f}° 完成，FOM = {1:.4f}".format(theta, result[0]))

    # ---------------- 汇总输出 ----------------
    print("\n" + "=" * 74)
    print("汇总：入射角 / 初始 Tmax / 光源位置 / 优化 FOM")
    print("=" * 74)
    for th, tmax, pos, score in completed:
        print("  {0:>5.1f}°  Tmax={1:.4f}  Tpos={2:>8.3f} um  FOM={3:.4f}".format(
            th, tmax, pos * 1e6, score))
    for th, message in failed:
        print("  {0:>5.1f}°  （未完成：{1}）".format(th, message))
    _save_sweep_tables(current_dir, completed, failed)
    print("结果已保存至: " + current_dir)

    print("\n总用时 {0:.1f} s".format(time.time() - t_start))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
