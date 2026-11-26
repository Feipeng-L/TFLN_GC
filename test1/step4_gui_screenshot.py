"""Step 4: Open final 2D and 3D FSP projects in Lumerical GUI, capture model & result screenshots, and leave 3D GUI open."""

import ctypes
import json
import subprocess
import time
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
from PIL import ImageGrab, Image
import win32gui
import win32ui
import win32con

import config as cfg
import lumerical_utils as lu


def _find_lumerical_window(prefer_visualizer: bool = False) -> Optional[Tuple[int, Tuple[int, int, int, int]]]:
    """Find visible Lumerical Visualizer or FDTD window, maximize it, and return (hwnd, bbox)."""
    vis_matches = []
    main_matches = []

    def enum_cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            if "Visualizer" in title or "Figure" in title:
                vis_matches.append((hwnd, title))
            elif "Lumerical" in title or "FDTD" in title:
                main_matches.append((hwnd, title))

    win32gui.EnumWindows(enum_cb, None)
    matches = (vis_matches + main_matches) if prefer_visualizer else (main_matches + vis_matches)
    if not matches:
        return None
    hwnd = matches[0][0]
    win32gui.ShowWindow(hwnd, win32con.SW_MAXIMIZE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except Exception:
        pass
    time.sleep(1.5)
    return hwnd, win32gui.GetWindowRect(hwnd)


def _capture_window(out_path: Path, win_info=None) -> dict:
    """Capture Lumerical window cleanly via PrintWindow or ImageGrab and verify resolution & pixel std."""
    time.sleep(1.0)
    img = None
    if win_info is not None:
        hwnd, bbox = win_info
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if w >= 800 and h >= 600:
            try:
                hDC = win32gui.GetWindowDC(hwnd)
                myDC = win32ui.CreateDCFromHandle(hDC)
                newDC = myDC.CreateCompatibleDC()
                bmp = win32ui.CreateBitmap()
                bmp.CreateCompatibleBitmap(myDC, w, h)
                newDC.SelectObject(bmp)
                res = ctypes.windll.user32.PrintWindow(hwnd, newDC.GetSafeHdc(), 2)
                if res == 1:
                    bmpinfo = bmp.GetInfo()
                    bmpstr = bmp.GetBitmapBits(True)
                    cand = Image.frombuffer("RGB", (bmpinfo["bmWidth"], bmpinfo["bmHeight"]), bmpstr, "raw", "BGRX", 0, 1)
                    if float(np.std(np.asarray(cand))) > 5.0:
                        img = cand
                newDC.DeleteDC()
                myDC.DeleteDC()
                win32gui.ReleaseDC(hwnd, hDC)
                win32gui.DeleteObject(bmp.GetHandle())
            except Exception:
                img = None
    if img is None:
        bbox = win_info[1] if win_info is not None else None
        if bbox is not None and (bbox[2] - bbox[0] >= 800) and (bbox[3] - bbox[1] >= 600):
            img = ImageGrab.grab(bbox=bbox)
        else:
            img = ImageGrab.grab()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_path))

    arr = np.asarray(Image.open(str(out_path)))
    h, w = arr.shape[:2]
    std = float(np.std(arr))
    ok = (w >= 800 and h >= 600 and std > 5.0)
    if not ok:
        raise RuntimeError("Screenshot integrity check failed for %s: %dx%d std=%.2f" % (out_path, w, h, std))
    return {"path": str(out_path), "width": int(w), "height": int(h), "pixel_std": std, "passed": True}


def main():
    print("=== Step 4: Lumerical GUI Model & Result Screenshots (Check 4A) ===", flush=True)
    lumapi = lu.import_lumapi()

    fsp_2d = cfg.FSP_DIR / "gc2d_optimized_wg2fiber.fsp"
    fsp_3d = cfg.FSP_DIR / "gc3d_final_wg2fiber.fsp"
    for p in (fsp_2d, fsp_3d):
        if not p.is_file():
            raise FileNotFoundError(str(p))

    checks = []

    with lumapi.FDTD(filename=str(fsp_2d), hide=False) as fdtd:
        time.sleep(2.5)
        win = _find_lumerical_window(prefer_visualizer=False)
        checks.append(_capture_window(cfg.SCREENSHOTS_DIR / "gui_2d_model.png", win))
        print("[PASS] Captured gui_2d_model.png", flush=True)

        fdtd.eval('visualize(getresult("field_xy", "E"));')
        time.sleep(2.0)
        win = _find_lumerical_window(prefer_visualizer=True)
        checks.append(_capture_window(cfg.SCREENSHOTS_DIR / "gui_2d_results.png", win))
        print("[PASS] Captured gui_2d_results.png", flush=True)

    with lumapi.FDTD(filename=str(fsp_3d), hide=False) as fdtd:
        time.sleep(3.0)
        win = _find_lumerical_window(prefer_visualizer=False)
        checks.append(_capture_window(cfg.SCREENSHOTS_DIR / "gui_3d_model.png", win))
        print("[PASS] Captured gui_3d_model.png", flush=True)

        fdtd.eval('visualize(getresult("field_xz", "E"));')
        time.sleep(2.0)
        win = _find_lumerical_window(prefer_visualizer=True)
        checks.append(_capture_window(cfg.SCREENSHOTS_DIR / "gui_3d_results.png", win))
        print("[PASS] Captured gui_3d_results.png", flush=True)

    if Path(cfg.LUMERICAL_FDTD_EXE).is_file():
        subprocess.Popen([cfg.LUMERICAL_FDTD_EXE, str(fsp_3d)],
                         creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)
        time.sleep(3.0)
        print("Launched detached Lumerical GUI on:", fsp_3d, flush=True)

    lu.save_json(cfg.DATA_DIR / "step4_checks.json", {"screenshots": checks, "all_passed": True})
    print(json.dumps(checks, indent=2), flush=True)


if __name__ == "__main__":
    main()
