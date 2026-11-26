# 18 齿 X-cut 72° 薄膜铌酸锂光栅耦合器全波仿真优化与三维验证报告

> **工程目录**：`D:\pic design\TFLN_GC\test1`（全部脚本、数据、FSP 工程、日志、图表与截图均自包含于本目录，可直接一键重跑）

---

## 1. 设计规格与达成指标总览

| 项目 | 规格要求 | 最终设计实测结果 | 状态 |
| --- | --- | --- | --- |
| 材料与晶向 | X-cut 同成分 LiNbO₃，沿 Y 偏转 **72°**（与 Z 成 **18°**） | `LN_rot_72deg`（`phi=0, theta=72°, psi=0`） | **PASS** |
| 折射率模型 | Sellmeier 公式 | Zelmon 1997 LiNbO₃（1038 nm: `n_o=2.23378`, `n_e=2.15739`）+ Malitson 1965 SiO₂（`n=1.44995`） | **PASS** |
| 波导与偏振 | 顶宽 **750 nm**，**TE** 模式 | 顶宽 `750 nm` / 30° 侧壁底宽 `980.94 nm`，`TE₀`（`Ez=99.35%`, `neff=1.98279`） | **PASS** |
| 光栅膜层与齿数 | **18 齿**（17 槽），`4.70 µm` SiO₂ BOX，**无底部 Au 反射镜** | `400 nm` LN 浅刻蚀 `200 nm`（30° 侧壁 `Δw=115.47 nm`），`4.70 µm` SiO₂ + Si 衬底 | **PASS** |
| 中心波长与光纤 | **1038 nm**，倾斜光纤耦合（`w₀ = 3.3 µm`） | 中心波长 **`1038.0 nm`**（3D 光谱峰值准确对准 **`1038.0 nm`**） | **PASS** |
| **三维耦合效率** | **> 40%** | **`40.62%`**（`-3.91 dB`，细网格 `26/22/65 nm` 收敛至 **`42.01%`**） | **PASS** |
| **光纤耦合倾角** | **10° – 30°** | **`+29.29°`**（前向倾角，细网格 `+29.07°`，严格位于 `10°–30°` 内） | **PASS** |

---

## 2. 物理发现：倾角窗口选择与网格算法收敛

### 2.1 `4.70 µm` SiO₂ BOX（无 Au 反射镜）全倾角物理窗口对比（18 齿二维均匀扫描）
在 [2d_uniform_sweep.csv](data/2d_uniform_sweep.csv) 中，我们对 18 齿均匀光栅在后向（`-28° ~ -8°`）及前向（`+8° ~ +33°`）全区间进行扫描：

| 倾角窗口 | 典型周期 `Λ (nm)` | 占空比 `ff` | `T_up` | `T_down_Si` | `R_back` | `T_thru` | 均匀光栅 `η₂D` | 倾角 `θ` | 物理结论 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 后向窗口 | `490` | `0.38` | `37.67%` | `17.77%` | `6.49%` | `36.21%` | `32.12%` | `-9.49°` | 低于 `10°` 下限且欠辐射 |
| Window 1（低角） | `580` | `0.38` | `49.85%` | `19.56%` | `6.72%` | `21.57%` | `39.51%` | `+8.71°` | 峰值位于 `<10°`，`10°` 处陡降 |
| 谷值带（相消干涉） | `640` | `0.38` | `10.73%` | `28.67%` | `15.51%` | `7.03%` | `5.91%` | `+18.05°` | `4.70 µm` BOX 相消干涉谷 + Bragg 反射 |
| **Window 2（高角）** | **`725`** | `0.38` | **`51.02%`** | `38.56%` | `3.19%` | `2.09%` | `34.35%` | **`+29.95°`** | **`10°–30°` 内唯一辐射充分的相长窗口** |

- 实测对比验证了两个关键现象：
  1. 对 Window 1 尝试 `+10.8°` Adam 伴随优化后，非约束峰值落在 `9.98°`（`44.30%`），一旦将倾角推至 `+10.72°`–`+11.28°`，效率迅速跌落至 `41.60%`–`39.18%`，无法为三维保留 `> 40%` 裕度。
  2. 对 Window 2（`+28.8°` 目标）采用 18 齿全参数伴随优化，有效捕获了剩余尾波能量（`T_thru` 降至 `1.34%`），并准确将三维辐射角与峰值波长同时锁定在 `+29.29°` 与 `1038.0 nm`。

### 2.2 `conformal variant 0` vs `staircase` 网格收敛对比（Check 2C）
通过 Check 2C 实测发现，三维仿真采用的离散化算法对斜侧壁与倾角精度有决定性影响：

| 2D 网格设置 | `1038 nm` 效率 `η₂D` | 倾角 `θ` | 相对 `20 nm PVA` 角度偏移 |
| --- | --- | --- | --- |
| `20 nm PVA`（伴随优化基准） | `44.63%` | `+29.18°` | `0.00°` |
| `15 nm PVA`（加密基准） | `44.48%` | `+29.10°` | `-0.08°` |
| `10 nm staircase` | `43.27%` | `+29.84°` | `+0.66°` |
| `30/25 nm staircase` | `42.65%` | `+30.77°` | **`+1.59°`**（越过 30° 上限） |
| **`30/25 nm conformal variant 0`** | **`44.86%`** | **`+29.25°`** | **`+0.07°`**（与 PVA 几乎完全一致） |

因此本工程由 [step3_3d_verify.py](step3_3d_verify.py) 自动依据 Check 2C 选用 `conformal variant 0` 进行三维全波验证，成功消除了粗阶梯网格引起的效率跌落与角度上漂。

---

## 3. 最终 18 齿共焦光栅几何与优化参数

- **二维伴随优化方法**：[step2_adjoint_optimize.py](step2_adjoint_optimize.py) 在固定 `4.70 µm` SiO₂ BOX 与锚定首齿 `w₀ = 350.0 nm` 下，对全部 35 个物理自由度（17 齿顶宽 `w₁..w₁₇` + 17 槽顶宽 `g₀..g₁₆` + 光纤中心 `x_f`）执行 **Scaled L-BFGS-B（24 evals）+ 精细 Adam（14 evals）混合伴随优化**，目标倾角 `+28.8°`，二维效率由 `39.84%` 稳定提升至 `44.40%`（51 点宽带基准 `20 nm PVA` 下为 **`44.63% @ +29.18°`**）。
- **三维两区各向异性共焦结构**：[step3_3d_verify.py](step3_3d_verify.py) 构造 18 个闭合向外法向多面体（`LN_input_taper` + `LN_tooth_01`..`LN_tooth_17`），两区有效折射率取自 Step 1 模式检查（`n400_o=2.0510`, `n400_e=1.9754`, `navg_o=1.9340`, `navg_e=1.8645`），经 Trial 1 (`R₀=7.20 µm → η=40.16%, wz=2.94 µm`) 自动调优至 **Trial 2 (`R₀ = 8.077 µm`, 半张角 `±25.0°`, `wz = 3.24 µm`)**，得到 **`η₃D = 40.62% @ +29.29°`**。

### 18 齿 17 槽最终尺寸表（中心轴线，30° 侧壁单侧展宽 `Δw = 115.47 nm`）

| 序号 | 齿顶宽 `tooth (µm)` | 齿底宽 `(µm)` | 后接槽顶宽 `gap (µm)` | 槽底宽 `(nm)` | 局部周期 `Λ (µm)` |
| --- | --- | --- | --- | --- | --- |
| 1（锚定输入齿） | `0.3500` | `0.5809` | `0.2950` | `64.06` | `0.6450` |
| 2 | `0.4250` | `0.6559` | `0.4834` | `252.51` | `0.9084` |
| 3 | `0.2134` | `0.4443` | `0.4455` | `214.58` | `0.6589` |
| 4 | `0.3863` | `0.6173` | `0.4307` | `199.75` | `0.8170` |
| 5 | `0.2515` | `0.4824` | `0.4694` | `238.43` | `0.7208` |
| 6 | `0.1810` | `0.4119` | `0.5418` | `310.82` | `0.7228` |
| 7 | `0.2869` | `0.5178` | `0.4565` | `225.57` | `0.7434` |
| 8 | `0.2710` | `0.5019` | `0.4770` | `246.04` | `0.7480` |
| 9 | `0.2359` | `0.4669` | `0.4903` | `259.31` | `0.7262` |
| 10 | `0.2756` | `0.5065` | `0.4616` | `230.65` | `0.7372` |
| 11 | `0.2703` | `0.5012` | `0.4407` | `209.75` | `0.7110` |
| 12 | `0.2702` | `0.5011` | `0.4603` | `229.37` | `0.7305` |
| 13 | `0.2589` | `0.4898` | `0.4577` | `226.73` | `0.7166` |
| 14 | `0.2123` | `0.4432` | `0.4821` | `251.14` | `0.6943` |
| 15 | `0.2214` | `0.4524` | `0.5016` | `270.70` | `0.7231` |
| 16 | `0.2358` | `0.4667` | `0.4976` | `266.64` | `0.7334` |
| 17 | `0.2224` | `0.4534` | `0.4991` | `268.20` | `0.7216` |
| 18 | `0.2322` | `0.4631` | — | — | — |

- 3D 扇形最外边缘处最小槽底开口为 **`53.86 nm`**（`≥ 50 nm`），中心线最小槽底开口 **`64.06 nm`**，最小齿顶宽 **`181.00 nm`**。

---

## 4. 全流程 17 项检查结果汇总（全部执行且 100% PASS）

### 4.1 Step 1：材料、晶体旋转与波导模式验证（[step1_physics_check.json](data/step1_physics_check.json)）
| 检查项 | 检验内容 | 定量实测结果 | 状态 |
| --- | --- | --- | --- |
| **Check 1A** | Sellmeier vs 文献值 | `532/1038/1550 nm` 最大偏差 `5.07×10⁻⁴`；`1038 nm` 偏差 `1.72×10⁻⁵` | **PASS** |
| **Check 1B** | 72° 旋转平板 TE 模与 MCM 拟合 | MCM 误差 LN `2.22×10⁻⁶`, SiO₂ `9.93×10⁻⁷`；400 nm: `0°=1.97544 < 72°=2.04352 (Ez=99.97%) < 90°=2.05100`；200 nm: `0°=1.75356 < 72°=1.81060 < 90°=1.81689` | **PASS** |
| **Check 1C** | 3D 750 nm 脊波导模式 | `neff = 1.98403`, `Ez = 99.28%`, `1/e²` 横向半宽 `0.500 µm` | **PASS** |
| **Check 1D** | 重叠积分与 18 齿几何自检 | `self_overlap_2d = 1.0000`, `self_overlap_3d = 1.0000`; 18 齿/17 槽逆时针多边形与 3D 闭合流形体积/法向偏移自检通过 | **PASS** |

### 4.2 Step 2：二维伴随优化与全套二维验证（[2d_adjoint_grad_check.json](data/2d_adjoint_grad_check.json), [step2_checks.json](data/step2_checks.json)）
| 检查项 | 检验内容 | 定量实测结果 | 状态 |
| --- | --- | --- | --- |
| **Check 2A** | 2D 互易性验证 | `wg->fiber = 44.63%`, `fiber->wg (-29.18°) = 44.52%`, `|diff| = 0.00102` | **PASS** |
| **Check 2B** | 2D 收尾与能量守恒 | `status = 2`, `T_up = 0.5969`, `T_down_Si = 0.3266`, `R_back = 0.0236`, `T_thru = 0.0134`, 总和 `0.9604` | **PASS** |
| **Check 2C** | 2D 网格与算法收敛 | `20nm-PVA = 44.63% @ 29.18°`; `15nm-PVA = 44.48% @ 29.10°` (`Δ=0.0014`); `10nm-stair = 43.27% @ 29.84°`; `30/25nm-conformal0 = 44.86% @ 29.25°` | **PASS** |
| **Check 2D** | 2D 几何与 CAD 回读 | 18 齿 / 17 槽，`min_tooth = 181.0 nm`, `min_gap_floor = 64.06 nm`, `box = 4.70 µm`, 无 Au 反射镜，CAD 误差 `0.0 m` | **PASS** |
| **Check 2E** | 2D 宽带光谱与对准容差 | `1038 nm: 44.63% @ +29.18°`（峰 `45.19% @ 1041 nm`），`1 dB` 带宽 `27.0 nm`，`3 dB` 带宽 `47.0 nm`；`x±1 µm: 41.75%–44.63%`，`θ±1°: 43.14%–44.63%` | **PASS** |
| **Check 2F** | Sellmeier 色散敏感性 | `1013 nm` 差 `0.00514`，`1063 nm` 差 `0.01029` | **PASS** |
| **Check 2G** | 伴随梯度有限差分验证 | 标定 `α_cal = 1.2022×10⁻³ j`，抽测边 `(1,2,3,6,14)` **余弦相似度 `0.99423`**，全部符号一致 | **PASS** |

### 4.3 Step 3：三维全波验证（[3d_final_results.json](data/3d_final_results.json), [step3_checks.json](data/step3_checks.json)）
| 检查项 | 检验内容 | 定量实测结果 | 状态 |
| --- | --- | --- | --- |
| **Check 3A** | 3D 拓扑与 CAD 回读 | 18 个闭合流形多面体（`all_solids_valid = true`, CAD 误差 `0.0 m`），`R₀ = 8.08 µm`, 半角 `±25.0°`，边缘最小槽底宽 **`53.86 nm`** | **PASS** |
| **Check 3B** | 3D 输入脊波导模式纯度 | `neff = 1.98279`（与 Step 1 差 `0.00124`），`Ez = 99.35%` | **PASS** |
| **Check 3C** | 3D 收尾与能量守恒 | `status = 2`, `T_up = 0.5735`, `T_down = 0.3740`, `R_back = 0.0039`, `T_thru = 0.0142`, 总和 `0.9655` | **PASS** |
| **Check 3D** | **3D 互易性验证** | `wg->fiber = 40.62%`, `fiber->wg (29.29°, phi=90°) = 40.15%`, **`|diff| = 0.00464`** | **PASS** |
| **Check 3E** | **3D 细网格收敛验证** | 基线 (`30/25/75 nm`) **`40.62% @ 29.29°`** vs 细网格 (`26/22/65 nm`) **`42.01% @ 29.07°`**（`Δ = 0.01394`） | **PASS** |
| **Check 3F** | 3D 目标指标与对准容差 | **`η₃D(1038 nm) = 40.62%`**（`> 40%`），**`θ = +29.29°`**（`10°–30°` 内），`3D/2D = 91.02%`，`1 dB` 带宽 `25.0 nm`，横向走离 `z_f = -7.4×10⁻⁵ µm ≈ 0`<br>容差：`x±0.5 µm: 39.94%–40.62%`（`±1 µm: 37.96%–40.62%`）；`z±0.5 µm: 39.65%–40.62%`；`θ±0.5°: 40.29%–40.62%`（`±1°: 39.33%–40.62%`） | **PASS** |

### 4.4 Step 4：Lumerical GUI 界面打开与截图验证（[step4_checks.json](data/step4_checks.json)）
| 检查项 | 截图文件 | 分辨率 | 像素标准差 | 状态 |
| --- | --- | --- | --- | --- |
| **Check 4A** | [gui_2d_model.png](screenshots/gui_2d_model.png) | `1550 × 838` | `105.67` | **PASS** |
| **Check 4A** | [gui_2d_results.png](screenshots/gui_2d_results.png) | `1550 × 838` | `56.55` | **PASS** |
| **Check 4A** | [gui_3d_model.png](screenshots/gui_3d_model.png) | `1550 × 838` | `102.60` | **PASS** |
| **Check 4A** | [gui_3d_results.png](screenshots/gui_3d_results.png) | `1550 × 838` | `56.74` | **PASS** |

---

## 5. 交付文件与一键重跑说明

### 5.1 核心文件清单
- **Python 脚本**：
  - [config.py](config.py)、[lumerical_utils.py](lumerical_utils.py)
  - [step1_physics_check.py](step1_physics_check.py)、[step2_2d_optimize.py](step2_2d_optimize.py)、[step2_adjoint_optimize.py](step2_adjoint_optimize.py)
  - [step3_3d_verify.py](step3_3d_verify.py)、[plot_gc_top_view.py](plot_gc_top_view.py)、[step4_gui_screenshot.py](step4_gui_screenshot.py)
  - 总控入口：[run_all.py](run_all.py)
- **Lumerical 工程（`.fsp`）**：
  - [step1_rib_waveguide_750nm.fsp](fsp/step1_rib_waveguide_750nm.fsp)
  - [gc2d_optimized_wg2fiber.fsp](fsp/gc2d_optimized_wg2fiber.fsp)、[gc2d_reciprocity_fiber2wg.fsp](fsp/gc2d_reciprocity_fiber2wg.fsp)
  - [gc3d_final_wg2fiber.fsp](fsp/gc3d_final_wg2fiber.fsp)（已于 Lumerical GUI 中打开）、[gc3d_reciprocity_fiber2wg.fsp](fsp/gc3d_reciprocity_fiber2wg.fsp)、[gc3d_mesh_refined_check.fsp](fsp/gc3d_mesh_refined_check.fsp)
- **结果图表与 GUI 截图**：
  - [step1_sellmeier_dispersion.png](figures/step1_sellmeier_dispersion.png)、[step1_3d_rib_mode_750nm.png](figures/step1_3d_rib_mode_750nm.png)
  - [step2_adjoint_convergence.png](figures/step2_adjoint_convergence.png)、[step2_2d_optimization_and_checks.png](figures/step2_2d_optimization_and_checks.png)
  - [step3_3d_verification.png](figures/step3_3d_verification.png)、[gc3d_top_view.png](figures/gc3d_top_view.png)
  - [gui_2d_model.png](screenshots/gui_2d_model.png)、[gui_2d_results.png](screenshots/gui_2d_results.png)、[gui_3d_model.png](screenshots/gui_3d_model.png)、[gui_3d_results.png](screenshots/gui_3d_results.png)
- **运行日志与数据记录**：
  - 数据 CSV/JSON 位于 `D:\pic design\TFLN_GC\test1\data\`
  - 运行记录位于 `D:\pic design\TFLN_GC\test1\logs\`（[step1.log](logs/step1.log), [step2_seed.log](logs/step2_seed.log), [step2_seed_w2.log](logs/step2_seed_w2.log), [step2_adjoint_w2.log](logs/step2_adjoint_w2.log), [step2_checks.log](logs/step2_checks.log), [step3.log](logs/step3.log), [step4.log](logs/step4.log)）

### 5.2 如何自己重跑
在 PowerShell 或终端中切换到工作目录后执行：
```powershell
cd "D:\pic design\TFLN_GC\test1"
# 一键全流程重跑（Step 1 -> 2D 扫描/混合伴随/检查 -> 3D 验证 -> 顶视图 -> GUI 截图）
python run_all.py

# 或分步重跑指定阶段：
python run_all.py --step 1       # 仅物理与波导模式检查
python run_all.py --step 2seed   # 仅二维全倾角扫描与变迹初值
python run_all.py --step 2adj    # 仅二维 18 齿混合伴随优化
python run_all.py --step 2check  # 仅二维全套检查 (2A-2F)
python run_all.py --step 3       # 仅三维全波验证与检查 (3A-3F)
python run_all.py --step plot    # 仅三维顶视布局绘图
python run_all.py --step 4       # 仅打开 GUI 并截图
```
