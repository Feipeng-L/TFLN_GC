"""
LiNbO3 (x-cut) 光栅耦合器 —— 初始参数管理
================================================================================
由 Test12 (SiCOI) 的 initial_params.py 改造而来。

改动要点
--------------------------------------------------------------------------------
1. 材料：SiC (各向同性 2.593) -> x-cut 薄膜铌酸锂（各向异性）。
   x-cut + TE 时电场平行光轴，取 n_e；下文的 a/b 初值公式按 TE 推导。
2. 厚度：310 nm -> 400 nm；刻蚀深度：310 nm -> 200 nm（浅刻蚀）。
3. 波长：914 nm -> 1038 nm。
4. 背景折射率：光栅上方是空气（不是 SiO2），index_background 默认 1.0。
   旧的 1.6 既不是 SiO2 也不是空气，属于需要用真实上包层材料重新确定的量。
5. 若 n_effective_params.json 缺失或明显过期（波长不匹配），自动改用
   ln_slab_neff.py 的平板模式解析解给出 neff，并明确打印出来源。
6. JSON 新增 `meta` 字段（波长/厚度/刻蚀深度/偏振/来源），便于追溯是否过期。
"""

import os
import json

import numpy as np

# ============================================================================
# 目标器件常量（与 opt.py 保持一致）
# ============================================================================
LAMBDA_C_DEFAULT = 1038e-9     # 中心波长 1038 nm
HEIGHT_DEFAULT = 400e-9        # 薄膜铌酸锂厚度 400 nm
ETCH_DEPTH_DEFAULT = 200e-9    # 刻蚀深度 200 nm
BOX_SIO2_DEFAULT = 3e-6        # SiO2 BOX 厚度 3 µm
THETA_TILT_DEFAULT = 30.0      # 相对垂直方向；扫描入口从 opt.THETA_TILT 传入
N_GRATES_DEFAULT = 20         # 二维齿数；opt.py 和扫描入口共用此默认值

# x-cut LiNbO3 在 1038 nm 的主折射率（Sellmeier 计算，见 ln_slab_neff.py）
N_LN_O_DEFAULT = 2.2338        # 寻常光
N_LN_E_DEFAULT = 2.1574        # 非常光（x-cut + TE 使用此值）

POLARIZATION_DEFAULT = 'TE'
TOP_CLADDING_DEFAULT = 'air'   # 光栅上方为空气


class gcConfig:
    """LiNbO3 光栅耦合器初始参数管理类。"""

    def __init__(self, json_name='n_effective_params.json',
                 polarization=POLARIZATION_DEFAULT,
                 lambda_c=LAMBDA_C_DEFAULT,
                 top_cladding=TOP_CLADDING_DEFAULT,
                 index_background=None, theta_tilt_deg=THETA_TILT_DEFAULT,
                 n_grates=N_GRATES_DEFAULT):
        self.json_dir = os.path.dirname(os.path.abspath(__file__))
        self.json_name = json_name
        self.polarization = str(polarization).upper()
        self.top_cladding = str(top_cladding).lower()

        # --- 目标结构 ---
        self.lambda_c = float(lambda_c)
        self.height = HEIGHT_DEFAULT
        self.etch_depth = ETCH_DEPTH_DEFAULT
        self.box_sio2 = BOX_SIO2_DEFAULT
        self.theta_tilt_deg = float(theta_tilt_deg)

        # --- 材料 ---
        self.n_ln_o = N_LN_O_DEFAULT
        self.n_ln_e = N_LN_E_DEFAULT
        self.n_ln = self.n_ln_e if self.polarization == 'TE' else self.n_ln_o
        self.n_sio2 = 1.451

        # --- 初始参数 ---
        self.x0_initial = -2.5
        # 光栅上方是空气 -> 1.0；若加了 SiO2 上包层则用 1.444
        if index_background is not None:
            self.index_background = float(index_background)
        else:
            self.index_background = 1.0 if self.top_cladding == 'air' else 1.444
        self.R = 0.004         # 占空比随位置的变化率 (1/µm)：约 0.03/µm/15µm 的跨度
        # F0 是**第一个齿的占空比**（不是 fill factor 之外的量）：
        #     Lambda = lambda_c / (a + F*b),  w = F*Lambda,  g = (1-F)*Lambda
        # 取 0.42 让齿/槽大致等宽。旧版的 0.95 与旧几何（实际占空比 ~0.33）不自洽。
        # 初值生成时会按齿顶最小宽度及槽底开口限制占空比。
        self.F0 = 0.42
        if isinstance(n_grates, bool) or int(n_grates) != n_grates or n_grates < 1:
            raise ValueError("n_grates 必须是正整数")
        self.n_grates = int(n_grates)

        # --- 有效折射率数据 ---
        self.neff_source = 'unknown'
        self.neff_meta = {}
        self.neff_thin = None    # 200 nm 平板（槽底）
        self.neff_thick = None   # 400 nm 平板（齿顶）
        self._load_data()

    # ------------------------------------------------------------------
    def _load_data(self):
        """优先读取 json，其次退回到解析解。"""
        file_path = os.path.join(self.json_dir, self.json_name)
        data = None
        if os.path.exists(file_path):
            data = self._read_json(file_path)
        if data is None:
            print("[initial_params] 未找到 {0}，改用 ln_slab_neff 解析解。".format(self.json_name))

        if data is not None:
            try:
                self.neff_thin, self.neff_thick = self._parse_json(data)
                meta = data.get('meta', {}) if isinstance(data, dict) else {}
                if not meta:
                    # GC_initial_params.lsf 用 jsonsave 写的是纯矩阵，没有 meta；
                    # 它会额外写一个 n_effective_params_meta.txt，这里读它做溯源。
                    meta = self._read_meta_txt(file_path)
                self.neff_meta = meta
                lam_json = meta.get('lambda_c') or meta.get('lambda_c_m')
                if lam_json is None:
                    print("[initial_params] 警告：JSON 与 meta 文件都没有波长信息，"
                          "无法确认这份 neff 是否对应 {0:.0f} nm / {1:.0f} nm 刻蚀 "
                          "{2:.0f} nm。".format(self.lambda_c * 1e9, self.height * 1e9,
                                                self.etch_depth * 1e9))
                elif abs(float(lam_json) - self.lambda_c) > 1e-9:
                    print("[initial_params] 警告：JSON 波长 {0:.0f} nm 与目标 {1:.0f} nm "
                          "不一致，neff 很可能已过期，建议重新运行 GC_initial_params.lsf。"
                          .format(float(lam_json) * 1e9, self.lambda_c * 1e9))
                self.neff_source = meta.get('source', 'json')
                self.height = float(meta.get('height', self.height))
                self.etch_depth = float(meta.get('etch_depth', self.etch_depth))
                n_vert = meta.get('n_read_back_y')
                if n_vert is not None and abs(float(n_vert) - N_LN_O_DEFAULT) > 5e-3:
                    print("[initial_params] 警告：FDE 里竖直方向折射率回读为 {0}，"
                          "本次确认的映射应为 y 方向 n_o = {1}、z 方向 n_e。"
                          "请核对生成 JSON 的 MODE 工程。".format(
                              n_vert, N_LN_O_DEFAULT))
                print("[initial_params] 已从 JSON 读取 neff_thin={0:.4f}, "
                      "neff_thick={1:.4f}（来源: {2}）".format(
                          self.neff_thin, self.neff_thick, self.neff_source))
                return
            except Exception as exc:
                print("[initial_params] JSON 解析失败（{0}），改用解析解。".format(exc))

        self._fallback_neff()

    @staticmethod
    def _read_meta_txt(json_path):
        """读取 GC_initial_params.lsf 写出的 key: value 形式 meta 文件。"""
        meta_path = os.path.join(os.path.dirname(json_path), 'n_effective_params_meta.txt')
        meta = {}
        if not os.path.exists(meta_path):
            return meta
        try:
            with open(meta_path, 'r', encoding='utf-8', errors='ignore') as fh:
                for line in fh:
                    if ':' not in line:
                        continue
                    key, _, val = line.partition(':')
                    key, val = key.strip(), val.strip()
                    if not key or not val:
                        continue
                    try:
                        meta[key] = float(val)
                    except ValueError:
                        meta[key] = val
            meta.setdefault('source', 'FDE (GC_initial_params.lsf)')
        except Exception:
            pass
        return meta

    @staticmethod
    def _read_json(file_path):
        """Read scalar metadata and the real-valued _data array without LumDecoder.

        _parse_json handles Lumerical's matrix wrapper explicitly. Metadata is
        heterogeneous and must not be coerced wholesale into a NumPy array.
        """
        with open(file_path, 'r', encoding='utf-8-sig') as fh:
            return json.load(fh)

    @staticmethod
    def _parse_json(data):
        """兼容三种数据形态：LumDecoder(->list)、标准 {"_data": [...]}、旧式 [[...]]。"""
        node = data['n_effective_params'] if isinstance(data, dict) else data
        if isinstance(node, dict):
            if '_data' in node:
                arr = np.array(node['_data'], dtype=float).flatten()
            else:
                raise ValueError("无法识别的 n_effective_params 结构")
        else:
            arr = np.array(node, dtype=float).flatten()
        if arr.size < 2:
            raise ValueError("n_effective_params 至少需要 neff_thin 与 neff_thick")
        return float(arr[0]), float(arr[1])

    def _fallback_neff(self):
        """用平板波导解析解给出与当前材料/厚度/波长自洽的 neff。"""
        try:
            from .ln_slab_neff import neff_slab, ln_indices
        except Exception:
            try:
                from ln_slab_neff import neff_slab, ln_indices
            except Exception as exc:
                raise RuntimeError(
                    "既没有可用的 n_effective_params.json，也无法导入 ln_slab_neff"
                    "（{0}）。请先运行 MODE 中的 GC_initial_params.lsf。".format(exc))

        n_o, n_e = ln_indices(self.lambda_c)
        n_film = n_e if self.polarization == 'TE' else n_o
        self.neff_thin = neff_slab(self.etch_depth, self.lambda_c, n_film,
                                   n_sub=self.n_sio2, n_top=1.0)
        self.neff_thick = neff_slab(self.height, self.lambda_c, n_film,
                                    n_sub=self.n_sio2, n_top=1.0)
        self.neff_source = 'analytic-slab (fallback)'
        self.neff_meta = {
            'lambda_c': self.lambda_c,
            'height': self.height,
            'etch_depth': self.etch_depth,
            'polarization': self.polarization,
            'n_ln': n_film,
            'source': self.neff_source,
        }
        print("[initial_params] 使用解析解 neff：thin({0:.0f} nm)={1:.4f}, "
              "thick({2:.0f} nm)={3:.4f}, n_LN={4:.4f} [{5}]".format(
                  self.etch_depth * 1e9, self.neff_thin,
                  self.height * 1e9, self.neff_thick, n_film, self.polarization))

    # ------------------------------------------------------------------
    def to_dict(self, theta_deg=10.0):
        """导出逆向设计所需的初始参数字典。

        a、b 为光栅相位匹配公式的线性化系数：
            Lambda = lambda_c / (a + F*b)
            a = neff_thin - n_bg*sin(theta)       （薄区相位失配）
            b = neff_thick - neff_thin = eta*n_LN （刻蚀深度带来的有效折射率调制）
        """
        a_initial = self.neff_thin - self.index_background * np.sin(np.deg2rad(theta_deg))
        b_initial = self.neff_thick - self.neff_thin
        return {
            "x0": self.x0_initial,
            "R": self.R,
            "a": a_initial,
            "b": b_initial,
            "f0": self.F0,
            "theta_deg": float(theta_deg),
            "height": self.height,
            "etch_depth": self.etch_depth,
            "lambda_c": self.lambda_c,
            "n_grates": self.n_grates,
            "theta_tilt_deg": self.theta_tilt_deg,
            "theta_tilt_reference": "vertical",
            "polarization": self.polarization,
            "n_ln": self.n_ln,
            "neff_source": self.neff_source,
        }


if __name__ == '__main__':
    gc = gcConfig()
    print("来源:", gc.neff_source)
    for th in (6, 10, 20, 30):
        d = gc.to_dict(th)
        lam = d['lambda_c'] / (d['a'] + d['f0'] * d['b'])
        print("theta={0:>4.1f}°  a={1:.4f}  b={2:.4f}  "
              "初始周期≈{3:.1f} nm".format(th, d['a'], d['b'], lam * 1e9))
