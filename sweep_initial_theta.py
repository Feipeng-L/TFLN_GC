"""
扫描入射角 -> 初始光栅的最大透过率（薄膜铌酸锂 x-cut 光栅耦合器）
================================================================================
由 Test12 的同名脚本改造。目标器件：

    400 nm x-cut LiNbO3（浅刻蚀 200 nm）/ 3 µm SiO2 BOX / 空气上包层
    中心波长 1038 nm，Ez / 平板 TE（二维 FDTD TM，n_e = 2.1574），侧壁倾角 30°（相对垂直方向）

运行：
    cd <本目录>
    python .\\sweep_initial_theta.py

输出：runs_2d_teeth20/ 内的 simulation_results.txt、transmission_plot.png

首次试跑可把 THETA_DEG_ARRAY 改成 np.array([4.0])，先确认流程能跑通。
"""

import os
import shutil
import sys
import numpy as np
from opt import THETA_TILT, prepare_2d_run

# ---------------------------------------------------------------------------
# Lumerical API 路径（本机为 v261；v251 不存在，已按实际安装路径更新）
# ---------------------------------------------------------------------------
LUMERICAL_API_PATHS = [
    r"D:\Program Files\ANSYS Inc\v261\Lumerical\api\python",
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

# ---------------------------------------------------------------------------
# 目标器件参数（与 opt.py / initial_params.py 保持一致）
# ---------------------------------------------------------------------------
LAMBDA_C = 1038e-9      # 中心波长 1038 nm
HEIGHT = 400e-9         # LiNbO3 薄膜厚度
ETCH_DEPTH = 200e-9     # 刻蚀深度
BOX_SIO2 = 3e-6         # SiO2 BOX 厚度
N_LN_O = 2.2338
N_LN_E = 2.1574         # x-cut + TE -> 用 n_e
POLARIZATION = 'TE'  # gcConfig 的平板模式标签；FDTD 使用 Ez
HAS_SILICA = False      # 光栅上方为空气；若要做 SiO2 上包层改成 True
THETA_DEG_ARRAY = np.linspace(0, 10, 11)  # 可改为 np.array([4.0]) 先试单角度

def main():
    from initial_params.initial_params import gcConfig
    from opt import sweep_x, grating_params_pos0, feasibility_report

    gc = gcConfig(polarization=POLARIZATION, lambda_c=LAMBDA_C, theta_tilt_deg=THETA_TILT)
    assert abs(gc.lambda_c - LAMBDA_C) < 1e-12, "gcConfig 波长与脚本目标不一致"
    initial_params = gc.to_dict(10.0)          # theta 只用于估初值，下面按角度重算
    assert abs(initial_params['theta_tilt_deg'] - THETA_TILT) < 1e-9, (
        "gcConfig 的侧壁倾角 {0}° 与脚本的 THETA_TILT={1}° 不一致，"
        "请检查 opt.py 的 THETA_TILT 设置。".format(
            initial_params['theta_tilt_deg'], THETA_TILT))
    print("neff 来源: {0}；neff_thin={1:.4f}, neff_thick={2:.4f}".format(
        gc.neff_source, gc.neff_thin, gc.neff_thick))

    theta_deg_array = THETA_DEG_ARRAY

    t_max_list = []
    theta_list = []
    run_dir, fsp_path, fsp_backup = prepare_2d_run(gc.n_grates)
    print("光栅数量: {0}；输出目录: {1}".format(gc.n_grates, run_dir))

    for theta_deg in theta_deg_array:
        initial_params = gc.to_dict(theta_deg)
        vtx, record = grating_params_pos0(initial_params)
        print("\n" + "#" * 70)
        print("# 入射角 {0:.2f}°".format(theta_deg))
        print("#" * 70)
        feasibility_report(record, from_nm=True)

        shutil.copyfile(fsp_backup, fsp_path)
        with lumapi.FDTD(filename=fsp_path) as fdtd_sim:
            Tmax, Tpos = sweep_x(fdtd_sim,
                                 theta_in_func=theta_deg,
                                 vtx_infunc=vtx,
                                 lamda_c1=gc.lambda_c,
                                 has_silica=HAS_SILICA)
        t_max_list.append(Tmax)
        theta_list.append(theta_deg)
        print("Theta: {0:.2f} deg, Tmax: {1:.4f}, Tpos: {2:.3f} um".format(
            theta_deg, Tmax, Tpos * 1e6))

    # --- 保存数据 ---
    data_to_save = np.column_stack((theta_list, t_max_list))
    result_file = os.path.join(run_dir, 'simulation_results.txt')
    np.savetxt(result_file, data_to_save,
               header='Theta_deg Tmax', fmt='%.6f')
    print("数据已保存至 " + result_file)

    # --- 绘图 ---
    from matplotlib import pyplot as plt
    plt.figure(figsize=(8, 5))
    plt.plot(theta_list, t_max_list, 'o-', label='Tmax vs Theta')
    plt.xlabel('Theta (deg)')
    plt.ylabel('Max Transmission (Tmax)')
    plt.title('LiNbO3 GC: {0} teeth, 1038 nm, {1:.0f} deg sidewall'.format(
        gc.n_grates, THETA_TILT))
    plt.grid(True)
    plt.legend()
    plot_file = os.path.join(run_dir, 'transmission_plot.png')
    plt.savefig(plot_file, dpi=150)
    print("图像已保存至 " + plot_file)
    if os.environ.get('DSH_HEADLESS') != '1':
        plt.show()


if __name__ == "__main__":
    main()
