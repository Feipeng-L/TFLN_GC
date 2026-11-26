"""Single source of truth for 18-tooth X-cut TFLN (72 deg from Y / 18 deg from Z) TE grating coupler design."""

import math
from pathlib import Path
import numpy as np

# Directories (completely self-contained inside D:\pic design\TFLN_GC\test1)
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
FSP_DIR = ROOT_DIR / "fsp"
FIGURES_DIR = ROOT_DIR / "figures"
SCREENSHOTS_DIR = ROOT_DIR / "screenshots"
LOGS_DIR = ROOT_DIR / "logs"

for _d in (DATA_DIR, FSP_DIR, FIGURES_DIR, SCREENSHOTS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Lumerical API & Executable
LUMERICAL_API_PATH = r"D:\Program Files\ANSYS Inc\v261\Lumerical\api\python"
LUMERICAL_FDTD_EXE = r"D:\Program Files\ANSYS Inc\v261\Lumerical\bin\fdtd-solutions.exe"
CPU_THREADS = 8

# Optical & Crystal Specifications
LAMBDA_C_M = 1038e-9
LAMBDA_MIN_M = 1013e-9
LAMBDA_MAX_M = 1063e-9
BANDWIDTH_M = 50e-9
CRYSTAL_ANGLE_FROM_Y_DEG = 72.0   # 72 deg from crystal Y, 18 deg from crystal Z

# Stack & Geometry Constants (meters unless _UM / _NM suffix)
N_TEETH = 18
N_TRENCHES = N_TEETH - 1
FILM_HEIGHT_M = 400e-9
ETCH_DEPTH_M = 200e-9
SLAB_RESIDUAL_M = FILM_HEIGHT_M - ETCH_DEPTH_M  # 200 nm
SIDEWALL_ANGLE_DEG = 30.0  # from vertical (= 60 deg from film plane)
DELTA_SIDEWALL_M = ETCH_DEPTH_M * math.tan(math.radians(SIDEWALL_ANGLE_DEG))  # 115.470054 nm
DELTA_SIDEWALL_UM = DELTA_SIDEWALL_M * 1e6

BOX_THICKNESS_M = 4.70e-6         # Fixed 4.7 um SiO2 BOX, NO bottom Au mirror
WG_TOP_WIDTH_M = 750e-9
WG_BOTTOM_WIDTH_M = WG_TOP_WIDTH_M + 2.0 * DELTA_SIDEWALL_M  # 980.940108 nm

# Fabrication Constraints
MIN_TOOTH_TOP_UM = 0.180
MIN_GAP_FLOOR_UM = 0.050
MIN_GAP_TOP_UM = max(MIN_TOOTH_TOP_UM, 2.0 * DELTA_SIDEWALL_UM + MIN_GAP_FLOOR_UM)  # 0.280940108 um
SAFE_MIN_GAP_TOP_UM = 0.295       # Guarantees >= 50 nm floor gap even at confocal sector edges
MAX_TOOTH_TOP_UM = 0.650
MAX_GAP_TOP_UM = 0.680

# Fiber & Coupling Target
FIBER_WAIST_W0_M = 3.3e-6         # HI1060-like mode field radius at 1038 nm (MFD = 6.6 um)
MONITOR_Y_M = 1.1e-6              # Upward radiation monitor plane (in air above 0.4 um LN film)
TARGET_EFFICIENCY = 0.40          # > 40%
MIN_FIBER_TILT_DEG = 10.0         # 10-30 deg target window
MAX_FIBER_TILT_DEG = 30.0

# Material Names in Lumerical (No Au mirror in this platform)
MAT_LN_NAME = "LN_Sellmeier_Xcut"
MAT_SIO2_NAME = "SiO2_Sellmeier"
MAT_SI_NAME = "Si (Silicon) - Palik"
MAT_SI_CONST_NAME = "Si_Substrate_1038"
ROT_ATTR_NAME = "LN_rot_72deg"

# Sellmeier Coefficients
# Congruent LiNbO3 (Zelmon et al., JOSA B 14, 3319, 1997): n^2 = A1 + A2/(lam_um^2 - A3) - A4*lam_um^2
SELLMEIER_LN_NO = (4.9048, 0.11768, 0.04750, 0.027169)
SELLMEIER_LN_NE = (4.5820, 0.099169, 0.044432, 0.021950)

# Fused Silica SiO2 (Malitson, JOSA 55, 1205, 1965)
SELLMEIER_SIO2_B = (0.6961663, 0.4079426, 0.8974794)
SELLMEIER_SIO2_C = (0.0684043, 0.1162414, 9.896161)


def ln_no(lam_m):
    """Ordinary refractive index of congruent LiNbO3 via Zelmon 1997 Sellmeier."""
    lam_um = np.asarray(lam_m, dtype=float) * 1e6
    a1, a2, a3, a4 = SELLMEIER_LN_NO
    val = np.sqrt(a1 + a2 / (lam_um ** 2 - a3) - a4 * (lam_um ** 2))
    return float(val) if np.ndim(lam_m) == 0 else val


def ln_ne(lam_m):
    """Extraordinary refractive index of congruent LiNbO3 via Zelmon 1997 Sellmeier."""
    lam_um = np.asarray(lam_m, dtype=float) * 1e6
    a1, a2, a3, a4 = SELLMEIER_LN_NE
    val = np.sqrt(a1 + a2 / (lam_um ** 2 - a3) - a4 * (lam_um ** 2))
    return float(val) if np.ndim(lam_m) == 0 else val


def sio2_n(lam_m):
    """Refractive index of fused silica (SiO2) via Malitson 1965 Sellmeier."""
    lam_um = np.asarray(lam_m, dtype=float) * 1e6
    l2 = lam_um ** 2
    b1, b2, b3 = SELLMEIER_SIO2_B
    c1, c2, c3 = SELLMEIER_SIO2_C
    n2 = (1.0
          + b1 * l2 / (l2 - c1 ** 2)
          + b2 * l2 / (l2 - c2 ** 2)
          + b3 * l2 / (l2 - c3 ** 2))
    val = np.sqrt(n2)
    return float(val) if np.ndim(lam_m) == 0 else val
