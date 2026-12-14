"""Vergleich Floor-Behandlung der Kühlung: Revert (Standard, vorhandene Läufe) gegen Klemmen + 30-%-Kappe.

Drei Läufe, je eine freie GPU über autocvd (wartet nicht, bricht ab, wenn keine frei ist):
  sedov_nh100_128_clamp – wie sedov_scaled_shell_formation_20261209_2p5x/nh100_schure (128³, 2,5 t_sf)
  sedov_nh100_64_clamp  – wie sedov_scaled_shell_formation_20261209_grid64/nh100_schure (64³)
  medium_nh10_dv1p5_clamp – wie mach_turbgen_solenoidal_implicit_cfl1_t2_20261119/nh10p0_dv1p5 (Box 100 pc)
Gleiche Eingaben und Argumente wie die Originale; einziger Unterschied: ASTRO_COOLING_CLAMP_TO_FLOOR=1,
ASTRO_COOLING_MAX_FRACTION=0.3. Status in manifest.json.
"""
import json, os, socket, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE.parent
ROOT = P.parent
ORIGINAL = ROOT / ".venv/mach-sweep-original"
OVERLAY, ASTRONOMIX = ORIGINAL / "fd_riemann_rerun_overlay", ORIGINAL / "astronomix-fd-riemann"
PY = "/export/home/bgschwen/micromamba/envs/pde/bin/python"
OVERRIDE_ENV = {"ASTRO_COOLING_CLAMP_TO_FLOOR": "1", "ASTRO_COOLING_MAX_FRACTION": "0.3"}
SEDOV = str(P / "measure_homogeneous_shell_formation.py")
CASES = [
    {"id": "sedov_nh100_128_clamp", "reference": "sedov_scaled_shell_formation_20261209_2p5x/nh100_schure",
     "command": [PY, "-u", SEDOV, "--input", str(P / "sedov_scaled_shell_formation_20261209_2p5x/nh100_schure_medium.npz"),
                 "--output", str(HERE / "sedov_nh100_128_clamp_supernova.npz"), "--fd-riemann",
                 "--physical-explosion-energy-erg", "1e+51", "--explosion-radius", "0.03125", "--smoothing-cells", "2.0",
                 "--cfl", "0.1", "--duration", "0.007953056745357748", "--num-snapshots", "120",
                 "--phase-two-cooling-method", "implicit", "--save-invalid"]},
    {"id": "sedov_nh100_64_clamp", "reference": "sedov_scaled_shell_formation_20261209_grid64/nh100_schure",
     "command": [PY, "-u", SEDOV, "--input", str(P / "sedov_scaled_shell_formation_20261209_grid64/nh100_schure_medium.npz"),
                 "--output", str(HERE / "sedov_nh100_64_clamp_supernova.npz"), "--fd-riemann",
                 "--physical-explosion-energy-erg", "1e+51", "--explosion-radius", "0.03125", "--smoothing-cells", "1.0",
                 "--cfl", "0.1", "--duration", "0.004771834047214648", "--num-snapshots", "72",
                 "--phase-two-cooling-method", "implicit", "--save-invalid"]},
    {"id": "medium_nh10_dv1p5_clamp", "reference": "mach_turbgen_solenoidal_implicit_cfl1_t2_20261119/nh10p0_dv1p5",
     "command": [PY, "-u", str(P / "medium_cooling_variant.py"),
                 "--num-cells", "128", "--box-size", "1", "--t-end", "2", "--num-snapshots", "33", "--save-snapshots",
                 "--save-invalid", "--density", "1", "--pressure", "1", "--gamma", "1.6666666666666667", "--seed", "42",
                 "--cfl", "1", "--physical-box-size-pc", "100", "--physical-hydrogen-number-density", "10",
                 "--physical-temperature-k", "10000", "--physical-mean-molecular-weight", "0.61",
                 "--physical-mass-per-hydrogen-nucleus", "1.4", "--forcing-mode", "turbgen", "--driving-velocity", "1.5",
                 "--forcing-k-min", "2", "--forcing-k-max", "6", "--forcing-k-driving", "0.6",
                 "--forcing-amplitude-factor", "1", "--forcing-solenoidal-weight", "1", "--forcing-steps-per-turnover", "10",
                 "--fd-riemann", "--boundary", "periodic", "--cooling", "--cooling-model", "schure2009_cie",
                 "--cooling-method", "implicit", "--cooling-floor-temperature-k", "10000",
                 "--output", str(HERE / "medium_nh10_dv1p5_clamp.npz")]},
]


def write(manifest):
    tmp = HERE / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(HERE / "manifest.json")


def main():
    from autocvd import autocvd
    if (HERE / "manifest.json").exists():
        raise FileExistsError("manifest.json existiert bereits – Test nicht erneut starten.")
    gpus = autocvd(num_gpus=len(CASES), timeout=5, interval=1, set_env=False, progress=False)
    manifest = {"purpose": "Revert (astronomix-Standard) gegen clamp_to_floor=True + max_cooling_fraction=0.3",
                "override_env": OVERRIDE_ENV, "host": socket.gethostname(), "cases": CASES}
    for case, gpu in zip(CASES, gpus, strict=True):
        case.update({"gpu": gpu, "log": f"{case['id']}.log", "status": "running",
                     "start_utc": datetime.now(timezone.utc).isoformat()})
    write(manifest)

    def run(case):
        env = {**os.environ, **OVERRIDE_ENV, "PYTHONPATH": os.pathsep.join(map(str, (OVERLAY, ASTRONOMIX))),
               "CUDA_VISIBLE_DEVICES": str(case["gpu"]), "JAX_PLATFORMS": "cuda,cpu",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
        with (HERE / case["log"]).open("x") as log:
            rc = subprocess.run(case["command"], cwd=OVERLAY, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        case.update({"returncode": rc, "status": "complete" if rc == 0 else "failed",
                     "finish_utc": datetime.now(timezone.utc).isoformat()})
        write(manifest)

    with ThreadPoolExecutor(len(CASES)) as pool:
        list(pool.map(run, CASES))


if __name__ == "__main__":
    main()
