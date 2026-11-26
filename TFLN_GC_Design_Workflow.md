# 薄膜铌酸锂（TFLN）光栅耦合器标准设计流程（SOP）

> **适用范围**：X-cut / Z-cut 薄膜铌酸锂（含任意面内晶向旋转、倾斜侧壁刻蚀、有/无底部金属反射镜、指定波导宽与工作波段）的 **2D 物理定窗 → 伴随逆向优化 → 3D 共焦聚焦验证 → 闭环核验与 GUI 交付** 全流程。  
> **设计思想**：本流程融合了原工程（[opt.py](opt.py)、[sweep_theta_opt.py](sweep_theta_opt.py)、[sweep_initial_theta.py](sweep_initial_theta.py)、[initial_params.py](initial_params/initial_params.py)、[ln_slab_neff.py](initial_params/ln_slab_neff.py)）的**解析初值 / `lumopt` 高精度离散梯度 / 多波长宽带 FOM**优势，以及 `test1` 工程（[config.py](test1/config.py)、[lumerical_utils.py](test1/lumerical_utils.py)、[step1–step4](test1/run_all.py)）的**晶向旋转建模 / 全倾角能量定窗 / `conformal variant 0` 3D 共焦验证 / 17 项强制检查闭环**优势。

---

## 1. 两套方案优势融合对照表

| 设计环节 | 吸收自原工程（`opt.py` + `initial_params`）的优势 | 吸收自 `test1` 工程的优势 | 融合后的标准做法 |
| --- | --- | --- | --- |
| **参数与工艺单源管理** | [initial_params.py](initial_params/initial_params.py) 集中管理层厚/刻蚀/倾角并输出可追溯 JSON/meta | [config.py](test1/config.py) 将全部物理常数、Sellmeier 函数、流片工艺下限、目录路径统一单源化 | 唯一 `config.py` 冻结几何、材料与工艺边界，区分“数值非零余量”与“流片安全槽底宽（如 `≥ 50 nm`）” |
| **材料与模式核验** | [ln_slab_neff.py](initial_params/ln_slab_neff.py) 三层平板解析解与基模截止厚度校验（无需 Lumerical 许可即可秒算） | [step1_physics_check.py](test1/step1_physics_check.py) 使用 Zelmon/Malitson Sellmeier + `RotationGridAttribute` 实测任意晶向 `neff` 与 3D 脊波导 `TE0` 模纯度 | **解析 + 数值双检**：先用 `ln_slab_neff` 检查截止厚度，再用 FDTD/FDE 实测旋转角 `0° < θ_c < 90°` 单调性与 3D 输入波导模式 |
| **2D 倾角窗口定位** | [sweep_initial_theta.py](sweep_initial_theta.py) 按倾角扫描并由 `sweep_x` 自动定位初始光斑位置 | [step2_2d_optimize.py](test1/step2_2d_optimize.py) Phase 2A 采用“波导注入 + Poynting 解析重叠”，一次仿真扫遍全倾角并给出能量分配 | 先用“波导注入 + 解析重叠”快速扫描前后向全周期，定位 BOX 相长窗口、避开相消干涉谷（如 `4.7 µm` BOX 在 `18°` 的反射谷） |
| **变迹初始种子** | 相位匹配线性啁啾公式 $\Lambda = \lambda_c / (a + F b)$ 直接生成变迹齿宽/槽宽，物理意义明确 | 根据旋转角实测 `neff(θ_c)` 与 `SAFE_MIN_GAP_TOP_UM` 自动钳位，外加少数几步平滑包络 Nelder-Mead 预对齐 | 用相位匹配公式直接算出旋转晶向下的啁啾种子，再以 `≤ 30` 次平滑参数微调对齐目标倾角与 `T_up` |
| **2D 高自由度伴随优化** | `lumopt`（`use_deps=True`）直接从网格回读精确 $\Delta \varepsilon$，梯度几乎零噪声；支持多波长 Hamming/平坦宽带 FOM，并将 `x0` 纳入优化 | 支持 `RotationGridAttribute` 任意晶向旋转；Check 2G 有限差分标定校验；**L-BFGS-B + 精细 Adam + 每步解析更新 `x_f`** 避免线搜索早停 | **按晶向选择内核**：① 无晶向旋转（0°/90°）优先用 `lumopt` (`use_deps=True`)；② 含任意晶向旋转用“L-BFGS-B + 精细 Adam + 3–5 波长加权 FOM”，并强制 Check 2G 校验 |
| **3D 共焦聚焦与验证** | —（原工程仅止步于 2D） | [step3_3d_verify.py](test1/step3_3d_verify.py) 自动依据 Check 2C 选用 `conformal variant 0`，构造两区各向异性共焦多面体并自动调优 `R₀` 与 `pitch_scale` | 2D 收敛定型后必须进 3D 验证：用 Check 2C 决定 `conformal variant 0` vs `staircase`，执行 3D 调优、3D 互易性与 3D 细网格收敛检查 |
| **自动化运维与交付** | [opt.py](opt.py) `FilePlotter` 后台保存迭代图、`theta_vs_data*.csv` 隔离记录与异常日志 | [step4_gui_screenshot.py](test1/step4_gui_screenshot.py) + [run_all.py](test1/run_all.py) 实现一键全流程复现、GUI 截图自检与 `REPORT.md` 交付 | 全流程无交互弹窗运行（`Agg`/`FilePlotter`），分阶段落盘 JSON/CSV/FSP/PNG/LOG，末尾打开 GUI 截图并输出验收报告 |

---

## 2. 标准设计流程总览

```mermaid
flowchart TD
    S0["Stage 0: 规格冻结与工艺约束 (config.py)"] --> S1["Stage 1: 材料 Sellmeier / 截止厚度 / 晶向旋转与波导模双检 (Check 1A-1D)"]
    S1 --> S2A["Stage 2A: 2D 全倾角均匀扫参 (波导注入 + BOX 干涉定窗)"]
    S2A --> S2B["Stage 2B: 相位匹配啁啾初值 + 平滑包络对齐"]
    S2B --> S2C{"Stage 2C: 2D 伴随优化 (含任意晶向旋转?)"}
    S2C -- "否 (0°/90° 对角)" --> S2C1["lumopt (use_deps=True) + 多波长宽带 FOM"]
    S2C -- "是 (如 72° 旋转)" --> S2C2["Check 2G 梯度标定 -> L-BFGS-B + 精细 Adam + 解析 x_f"]
    S2C1 --> S2D["Stage 2D: 2D 全套验证 & 网格算法定型 (Check 2A-2F)"]
    S2C2 --> S2D
    S2D --> G2{"2D 达标且 conformal0/PVA 一致?"}
    G2 -- "未达标/角度偏差" --> S2B
    G2 -- "通过" --> S3["Stage 3: 3D 两区各向异性共焦聚焦 FDTD + R₀/pitch 自动调优"]
    S3 --> S3C["Stage 3 验证: 3D 拓扑 / 模式 / 能量 / 3D 互易性 / 3D 细网格 (Check 3A-3F)"]
    S3C --> G3{"eta_3D 达标且倾角在目标区间?"}
    G3 -- "需重定中心波长/倾角" --> S2C
    G3 -- "全部 PASS" --> S4["Stage 4: 顶视图绘制 + Lumerical GUI 截图 (Check 4A) + REPORT.md"]
```

---

## 3. 分阶段实施细则

### Stage 0：规格冻结与工艺边界定义（`config.py`）
在写任何仿真代码前，必须在单一配置文件中锁定以下 4 类参数：
1. **光学与晶体参数**：中心波长 $\lambda_c$、目标带宽 $\Delta\lambda$、偏振态（`TE`/`TM`）、晶体切割与传输角 $\theta_c$（如 X-cut 距 Y 轴 $72^\circ$）、Sellmeier 色散系数（LiNbO₃ 用 Zelmon 1997，SiO₂ 用 Malitson 1965）。
2. **层叠结构与输入波导**：总膜厚 $H$、刻蚀深度 $E$、残余平板 $H-E$、侧壁与垂直方向倾角 $\theta_{\text{tilt}}$（单侧展宽 $\Delta w = E\tan\theta_{\text{tilt}}$）、BOX 厚度 $t_{\text{BOX}}$、有无底部金属反射镜、上包层材料（空气或 SiO₂）、输入/输出波导顶宽 $W_{\text{top}}$。
3. **流片工艺硬约束（最易被忽略）**：
   - 最小齿顶宽 `MIN_TOOTH_TOP_UM`（如 `180 nm`）
   - 最小槽底开口 `MIN_GAP_FLOOR_UM`（流片建议 `≥ 50 nm`）
   - 由此反推最小槽顶宽：`SAFE_MIN_GAP_TOP_UM >= 2 * Δw + MIN_GAP_FLOOR_UM + 扇形边缘收缩余量`
   - 例如 $E = 200\text{ nm}$、$\theta_{\text{tilt}} = 30^\circ$ 时，$2\Delta w = 230.94\text{ nm}$，槽顶至少取 `295 nm` 才能保证 3D 扇形最外侧槽底仍有 `≥ 50 nm` 开口。
4. **系统靶标**：目标耦合效率 $\eta_{\text{target}}$、光纤模场半径 $w_0$、光纤允许倾角窗口 $[\theta_{\min}, \theta_{\max}]$、监视器高度 $y_{\text{mon}}$（必须位于空气包层近场散射完全展开处，如 `1.1 µm`）。

---

### Stage 1：材料、晶向与模式基准双检（解析 + FDE/FDTD）
1. **解析预检（吸收自 [ln_slab_neff.py](initial_params/ln_slab_neff.py)）**：
   - 校核 Sellmeier 公式在特征波长（`532 / 1038 / 1550 nm`）与文献值误差 $< 10^{-3}$（工作波长 $< 10^{-4}$）。
   - 求解三层平板 TE 基模截止厚度 $t_c$，确认刻蚀后残余平板厚度 $H-E > t_c$（确保槽底仍导模、不产生强泄漏），并按 $0^\circ$ / $90^\circ$ 解析解作为基准。
2. **数值核验（吸收自 [step1_physics_check.py](test1/step1_physics_check.py)）**：
   - 在 Lumerical 中写入宽带色散材料（`Sampled 3D data`）并校验 MCM 多系数拟合误差 $< 5\times 10^{-4}$。
   - 使用 `RotationGridAttribute`（`phi=0, theta=rad(θ_c), psi=0`）对厚平板（$H$）和薄平板（$H-E$）求解 `0° / θ_c / 90°` 模式，确认：
     - 满足严格单调性 $n_{\text{eff}}(0^\circ) < n_{\text{eff}}(\theta_c) < n_{\text{eff}}(90^\circ)$（若取反则说明晶轴/坐标映射出错）；
     - 2D 模式下目标偏振分量占比 `Ez_fraction > 95%`。
   - 建立真实 3D 输入脊波导（顶宽 $W_{\text{top}}$ + 30° 斜侧壁 + 72° 旋转 + 全厚 BOX），求得 3D 基模 $n_{\text{eff,WG}}$、偏振纯度（`> 85%`）及横向 $1/e^2$ 半宽。
3. **工具自检**：验证 2D/3D 重叠积分自重叠 $= 1.000000$，验证多边形逆时针绕向、流形闭合性与法向侧壁偏移精度。

---

### Stage 2A & 2B：BOX 干涉定窗与物理初值生成
1. **2D 全倾角均匀扫描（Waveguide-to-Fiber，单波长快扫）**：
   - 在固定 BOX 厚度和齿数 $N$ 下，从输入波导注入基模，用一条上方监视器记录 $E, H$，直接通过 Poynting 互易重叠积分扫遍倾角 $\theta \in [-30^\circ, -8^\circ] \cup [8^\circ, 34^\circ]$ 与光斑位置 $x_f$。
   - 同时输出四路能量比例：**`T_up`、`T_down_Si`、`R_back`、`T_thru`**，据此绘制全局相长/相消窗口地图：
     - 避开由 $t_{\text{BOX}}$ 导致的衬底反射相消谷（例如 $4.70\ \mu\text{m}$ SiO₂ 无 Au 镜在 $\sim 18^\circ$ 存在深谷 + 二阶 Bragg 反射带）；
     - 若存在多个相长窗口（如低角 `~10°` vs 高角 `~29°`），比较两者在目标角区间内的 `T_up`、`T_thru` 与峰值坡度，选定裕度最大的窗口（`test1` 实测 `~29°` 窗口辐射充分且平坦，远优于在 `10°` 边缘陡降的低角窗口）。
2. **物理啁啾种子生成（吸收自 [initial_params.py](initial_params/initial_params.py)）**：
   - 使用 Stage 1 实测的旋转后有效折射率 $n_{\text{thick}}(\theta_c)$、$n_{\text{thin}}(\theta_c)$ 代入线性相位匹配公式：
     $$a = n_{\text{thin}} - n_{\text{bg}}\sin\theta_{\text{target}}, \quad b = n_{\text{thick}} - n_{\text{thin}}, \quad \Lambda_i = \frac{\lambda_c}{a + F_i b}$$
   - 将首齿锚定为固定过渡宽度（如 `350 nm`），消除首齿宽度与 $x_f$ 的平移冗余自由度；对占空比 $F_i = F_0 - R(x_i - x_0)$ 施加工艺钳位，使所有初值满足 `tooth >= MIN_TOOTH_TOP_UM` 与 `gap >= SAFE_MIN_GAP_TOP_UM`。
   - 用 6 维平滑变迹参数 `[pitch0, c1, c2, g_start, g_end, gamma]` 做 `≤ 30` 步 Nelder-Mead 预对齐，使初始种子的自然倾角落在目标 3D 倾角略下方（预留约 $0.3^\circ\text{–}0.8^\circ$ 余量）。

---

### Stage 2C & 2D：二维伴随逆向优化与网格算法定型
1. **优化器双轨选型指南**：
   - **路线 A（无晶向旋转 `0°/90°`，或已验证 `lumopt` 支持旋转张量）**：
     - 直接使用 [opt.py](opt.py) 的 `lumopt`（`ParameterizedGeometry(..., dx=1e-5)` + `use_deps=True` + `ModeMatch` + `penalty_fun/penalty_jac`），结合 `101` 点或 `21` 点 Hamming/平坦目标做宽带 `L-BFGS-B` 优化。
   - **路线 B（含任意晶向旋转 `RotationGridAttribute`，如 72°）**：
     - 采用**手写 30° 斜侧壁边界积分伴随**，并强制先过 **Check 2G（有限差分校准与盲测验证）**：在 $m\in(1,2)$ 标定纯虚因子 $\alpha_{\text{cal}} = j c$，并在未参与标定的齿边缘上验证中心差分斜率（要求余弦相似度 $> 0.98$ 且全部符号一致）。
     - 优化器采用 **混合两阶段**：
       1. **Stage 1 (`L-BFGS-B`)**：按 `20 nm` 坐标缩放，目标变量 `[teeth[1..N-1], gaps[0..N-2], x_f]`，由一致的解析 $\partial\eta/\partial x_f$ 驱动大步收敛；
       2. **Stage 2 (精细 `Adam` + 每步精确 1D `x_f` 更新)**：小步长（`lr: 2.2 -> 0.5 nm`，单步钳位 `≤ 4 nm`）突破线搜索在 PVA 离散梯度微小噪声和边界框约束下的早停瓶颈。
     - **推荐升级项**：可在正向/伴随中取 `3–5` 个波长（如 $\lambda_c, \lambda_c \pm 12\text{ nm}$）加权平均，直接兼顾峰值与带宽。
2. **2D 全套验证与网格算法定型（Check 2A–2F）**：
   - 执行 51 点宽带扫描（`20 nm PVA`）、2D 互易性（光纤注入 vs 波导注入）、能量守恒、CAD 顶点零误差读回、Sellmeier 边缘波长色散敏感性。
   - **最关键一步（Check 2C）**：同时对比 `20 nm PVA`、`15 nm PVA`、`10 nm staircase`、`30/25 nm staircase` 与 **`30/25 nm conformal variant 0`**。
     - **判据**：若 `conformal variant 0` 正常运行（`status=2`）且相对 `20 nm PVA` 的效率和角度偏移显著小于 `staircase`（如 `test1` 中 `+0.07°` vs `+1.59°`），则 **3D 自动锁定使用 `conformal variant 0`**；否则回退到精细 `staircase` 并在 2D 目标角中预扣角度漂移量。

---

### Stage 3：三维两区各向异性共焦聚焦 FDTD 验证与闭环检查
1. **3D 几何建模（无自交闭合流形多面体）**：
   - 将 750 nm 顶宽脊波导无缝接扇形 Taper 至首齿，再构造第 $1 \dots N-1$ 齿的椭圆形共焦弧齿（两区分别按 $400\text{ nm}$ 平板与刻蚀区平均折射率在面内做各向异性椭圆修正）。
   - 所有多面体必须通过体积 $>0$、闭合流形拓扑与侧壁法向偏移精确校验。
2. **3D 仿真资源与边界铁律**：
   - **禁止使用 `Symmetric` / `Anti-Symmetric` 边界**：任意晶向旋转（如 $72^\circ$）存在非对角介电常数 $\varepsilon_{xz}$，会破坏 $z \to -z$ 镜像对称性。
   - **CPU 资源锁定与内存预算**：设置全波段下基线网格（如 `30/25/75 nm` + BOX `dy = 50–60 nm`），保持网格点数控制在主机物理内存安全线内；Check 3D 与 Check 3E 仅开启中心波长 `n_freq=1` 并关闭 `field_xy/field_xz` 切面以降低内存与耗时。
3. **自动闭环调优（最多 3 轮 Trial）**：
   - 初始聚焦半径 $R_0$ 使辐射横向宽 $w_z \approx w_0$；若 Trial 1 未同时满足“峰值对准 $\lambda_c \pm 4\text{ nm}$、效率达标且留有裕度、倾角严格在目标区间”，则按比例缩放：
     - 波长/倾角联合缩放：`p_scale` 按 $\lambda_c / \lambda_{\text{peak}}$ 与倾角纠偏共同确定；
     - 横向模斑匹配缩放：$R_0^{\text{new}} = R_0 \cdot (w_0 / w_{z,\text{meas}})$。
4. **必须全部执行的 3D 验证**：
   - Check 3A（3D 拓扑、边缘槽底开口 `≥ 50 nm`、CAD 读回 `0` 误差）
   - Check 3B（3D 输入脊波导模式纯度与 Step 1 $n_{\text{eff}}$ 一致性）
   - Check 3C（`status == 2`、四路能量守恒 `0.90–1.05`）
   - **Check 3D（3D 互易性验证）**：在最优位姿 $(x_f, z_f, \theta_{\text{opt}})$ 注入 3D 倾斜高斯光束（`angle_phi=90°, pol=90°`），验证波导输出 `T_backward` 与正算耦合效率吻合（差值 $< 0.05$）。
   - **Check 3E（3D 细网格收敛验证）**：加密三维网格（如 `26/22/65 nm`），确认效率与倾角均满足指标且与基线偏差 $< 0.03$。
   - Check 3F（`3D/2D` 比值通常 `88%–93%`、横向走离 $|z_f| < 0.5\ \mu\text{m}$、1 dB 带宽与 $x/z/\theta$ 对准容差）。

---

### Stage 4：自动化绘图、Lumerical GUI 截图与可复现交付
1. **无弹窗后台运行**：Python 绘图统一使用 `matplotlib.use("Agg")`（或 `FilePlotter`），避免弹窗阻塞后台优化任务。
2. **GUI 模型与结果截图（Check 4A）**：使用 `lumapi.FDTD(filename=..., hide=False)` 依次打开终版 2D/3D `.fsp` 文件，最大化窗口并抓取 CAD 模型图与 `visualize(getresult(...))` 场图，校验截图分辨率（`≥ 800×600`）与像素标准差（`> 5.0`），最后以独立进程拉起 Lumerical GUI 保留终版 3D 工程供人工审阅。
3. **一键可复现规范**：所有代码通过统一入口 `run_all.py`（支持 `--step` 分步重跑）将完整控制台日志落盘到 `logs/`，并输出结构化 `REPORT.md`。

---

## 4. 全流程 17 项检查统一验收矩阵

| 编号 | 检查项目 | 核心判据 / 通过阈值 | 常见失败原因与排障指引 |
| --- | --- | --- | --- |
| **1A** | Sellmeier 精度 | 文献参考点偏差 $< 10^{-3}$，工作波长 $< 10^{-4}$ | 波长单位 `m` 与 `µm` 混淆；公式符号（尤其 `- A4*lam^2`）写错 |
| **1B** | 平板模式与晶向旋转 | MCM 拟合误差 $< 5\times10^{-4}$；$n(0^\circ)<n(\theta_c)<n(90^\circ)$；`Ez > 95%` | `n_o`/`n_e` 轴序放反；FDTD 下边界未包住全厚 BOX |
| **1C** | 3D 输入脊波导模式 | `Ez > 85%`；记录 $n_{\text{eff}}$ 与横向 $1/e^2$ 半宽 | 脊高/侧壁角几何方向写反；mode monitor 跨度过小截断尾场 |
| **1D** | 重叠与几何自检 | 2D/3D 自重叠 $= 1.0\pm 10^{-6}$；多边形 CCW 且流形闭合 | 2D 多边形顶点顺序自交；3D 三角面片法向朝内（体积为负） |
| **2A** | 2D 互易性验证 | $|\eta_{\text{wg}\to\text{f}} - \eta_{\text{f}\to\text{wg}}| < 0.025$ | 反向高斯源 `angle theta` 符号取反；脉冲带宽/监视器位置不匹配 |
| **2B** | 2D 收尾与能量守恒 | `status == 2`；$0.94 \le T_{\text{up}}+T_{\text{down}}+R+T_{\text{thru}} \le 1.04$；积分误差 $< 1.5\%$ | `simulation_time` 太短未触发自关断；PML 距离结构过近 |
| **2C** | 2D 网格与算法收敛 | 加密网格效率差 $< 0.03$；选定 `conformal variant 0` vs `staircase` | 粗 `staircase` 导致斜侧壁阶梯化误差，造成倾角漂移 $> 1.5^\circ$ |
| **2D** | 2D 几何与 CAD 读回 | 齿数/槽数匹配；CAD 顶点差 $< 10^{-12}\text{ m}$；`min_gap_floor ≥ 50 nm` | 忘记检查侧壁展宽 $2\Delta w$ 导致槽底粘连闭合 |
| **2E** | 2D 宽带与对准容差 | $\eta_{2\text{D}} > \eta_{\text{target}}$ 且预留 3D 裕度；倾角在目标窗口内 | 伴随优化只看局部峰，未考虑 2D→3D 的 `~8–10%` 孔径/聚焦损耗 |
| **2F** | Sellmeier 色散敏感性 | 边缘波长全色散 vs 中心定折射率效率差 $< 0.03$ | 超宽带器件需在 3D 或分段波长重新确认色散漂移 |
| **2G** | 伴随梯度 FD 校核 | 盲测边有限差分余弦相似度 $> 0.98$ 且全部符号一致 | `alpha_cal` 实虚部/归一化功率因子或 `cumsum` 链式方向错误 |
| **3A** | 3D 拓扑与 CAD 读回 | $N$ 个闭合流形体；CAD 误差 $< 10^{-12}\text{ m}$；边缘槽底 `≥ 50 nm` | 扇形边缘弧长收缩使槽宽变窄，需用 `SAFE_MIN_GAP_TOP_UM` 留余量 |
| **3B** | 3D 输入模式纯度 | `Ez > 85%`；$|n_{\text{eff,3D}} - n_{\text{eff,Step1}}| < 0.03$ | `wg_source_mesh` 太粗或与 `LN_residual_slab` 存在重叠优先级错误 |
| **3C** | 3D 收尾与能量守恒 | `status == 2`；四路能量和 $\in [0.90, 1.05]$；Poynting 积分误差 $< 0.01$ | 强后向反射导致谐振未衰减完；BOX 区域网格 `dy` 过粗产生色散 |
| **3D** | 3D 互易性验证 | `status == 2`；$|\eta_{\text{3D,wg}\to\text{f}} - \eta_{\text{3D,f}\to\text{wg}}| < 0.05$ | 3D 高斯源 `angle_phi` 应设为 `90°`、`polarization_angle=90°` 才是 X-Y 面内倾斜 TE |
| **3E** | 3D 细网格收敛 | `status == 2`；相对基线 $|\Delta \eta| < 0.03$ 且仍满足全部目标 | 内存超限触发虚拟内存交换；需单波长并关闭切面监视器运行 |
| **3F** | 3D 最终指标与容差 | $\eta_{3\text{D}} \ge \eta_{\text{target}}$、倾角在目标区间、$|z_f| < 0.5\ \mu\text{m}$ | 若 $|z_f|$ 偏大，说明两区各向异性共焦因子 `navg_o`/`navg_e` 映射有误 |
| **4A** | GUI 截图完整性 | 4 张截图存在，分辨率 $\ge 800\times600$，像素 `std > 5.0` | 锁屏或无桌面会话导致 `ImageGrab` 黑屏；应优先用 `PrintWindow` |

---

## 5. 高频工程踩坑速查

1. **斜侧壁槽底粘连陷阱**：$30^\circ$ 侧壁、`200 nm` 刻蚀时，槽底比槽顶窄 $2 \times 200 \tan 30^\circ = 230.94\text{ nm}$。切勿把 `min_bottom_gap_um = 1 nm` 这种仅防自交的数值余量当作可流片下限，必须锁定安全下限（如槽底 $\ge 50\text{ nm}$、扇形顶槽宽 $\ge 295\text{ nm}$）。
2. **厚 BOX 无金属镜的横向走离与干涉谷**：$t_{\text{BOX}} = 4.70\ \mu\text{m}$ 且无 Au 镜时，向下透射光经 SiO₂/Si 界面反射的横向走离 $\Delta x = 2 t_{\text{BOX}} \tan\theta_{\text{ox}}$ 在 $30^\circ$ 下可达 $3.3\text{–}3.4\ \mu\text{m}$；必须通过 2D 全倾角扫描找准相长窗口，不能套用 $2\ \mu\text{m}$ 或 $3\ \mu\text{m}$ BOX 的经验周期。
3. **任意晶向旋转禁开对称边界**：72° 等旋转角度的各向异性介质具有非零非对角张量项，3D FDTD 必须跑完整 $z$ 域，严禁设 `Symmetric` / `Anti-Symmetric`。
4. **PML 与非均匀网格边界**：`grating_mesh` 与 `box_y_mesh` 必须在传播向完全贯通进 PML，防止网格步长在 PML 边界突变引起数值反射或发散；BOX 内应加设 `y` 向 `50–60 nm` 覆盖网格消除粗背景网格引入的相移误差。

---

## 6. 推荐新项目目录结构模板

每次新建 GC 设计任务（如 `D:\pic design\TFLN_GC\project_xxx\`），按以下自包含结构组织：

```text
project_xxx/
├── config.py                  # 单源参数、Sellmeier、工艺约束、目标指标
├── lumerical_utils.py         # lumapi、CPU资源、材料/旋转、几何构造、2D/3D重叠积分
├── step1_physics_check.py     # Check 1A-1D（可结合 ln_slab_neff 解析校验）
├── step2_2d_optimize.py       # Phase 2A 全倾角扫参、Phase 2B 平滑种子、--checks-only (2A-2F)
├── step2_adjoint_optimize.py  # Check 2G 梯度校验 + 混合伴随优化（或 lumopt 路线A接口）
├── step3_3d_verify.py         # 3D 共焦多面体建模、自动调优、Check 3A-3F
├── plot_gc_top_view.py        # 高清顶视 CAD 与晶轴标注图
├── step4_gui_screenshot.py    # GUI 模型与场分布截图 (Check 4A)
├── run_all.py                 # 一键全流程可复现总控（支持 --step 分步执行）
├── REPORT.md                  # 最终设计参数表、17 项检查结论与复现说明
├── data/                      # 全部 JSON/CSV 数据记录
├── fsp/                       # 全部 2D/3D Lumerical 工程与引擎日志
├── figures/                   # Matplotlib 物理与验证分析图
├── screenshots/               # Lumerical GUI 窗口截图
└── logs/                      # 分步标准输出运行记录
```
