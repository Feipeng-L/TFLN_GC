"""Master reproducible runner for the 18-tooth X-cut 72-deg TFLN grating coupler pipeline."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)


STEPS = [
    ("1", ["step1_physics_check.py"], "Step 1: Physics, Sellmeier, 72-deg rotation & 750nm rib WG mode"),
    ("2seed", ["step2_2d_optimize.py"], "Step 2 Seed: 18-tooth 2D FDTD full-angle sweep & smooth seed opt"),
    ("2adj", ["step2_adjoint_optimize.py", "--theta-target", "28.8"], "Step 2 Adjoint: 18-tooth 2D Maxwell boundary-perturbation L-BFGS-B"),
    ("2check", ["step2_2d_optimize.py", "--checks-only"], "Step 2 Checks: Full 2D broadband, reciprocity, mesh & dispersion checks"),
    ("3", ["step3_3d_verify.py"], "Step 3: 18-tooth 3D confocal FDTD verification, tuning & Checks 3A-3F"),
    ("plot", ["plot_gc_top_view.py"], "Plot: High-resolution 3D top-down CAD layout"),
    ("4", ["step4_gui_screenshot.py"], "Step 4: Lumerical GUI model & result screenshots"),
]


def main():
    parser = argparse.ArgumentParser(description="Re-run 18-tooth X-cut 72-deg TFLN Grating Coupler pipeline")
    parser.add_argument("--step", choices=["1", "2seed", "2adj", "2check", "3", "plot", "4", "all"], default="all",
                        help="Run a single step or all steps (default: all)")
    args = parser.parse_args()

    run_log = LOGS / "run_all.log"
    t0 = time.time()
    selected = STEPS if args.step == "all" else [s for s in STEPS if s[0] == args.step]

    with run_log.open("w", encoding="utf-8") as logf:
        for sid, cmd_args, desc in selected:
            header = "\n" + "=" * 72 + "\n" + desc + "\n" + "=" * 72 + "\n"
            print(header, flush=True)
            logf.write(header)
            logf.flush()
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / cmd_args[0]), *cmd_args[1:]],
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in proc.stdout:
                print(line, end="", flush=True)
                logf.write(line)
            code = proc.wait()
            if code != 0:
                msg = "\n[ERROR] Step %s (%s) failed with exit code %d\n" % (sid, " ".join(cmd_args), code)
                print(msg, flush=True)
                logf.write(msg)
                sys.exit(code)

        done_msg = "\nAll requested steps completed successfully in %.1f s.\n" % (time.time() - t0)
        print(done_msg, flush=True)
        logf.write(done_msg)


if __name__ == "__main__":
    main()
