"""Testläufe vor dem Trainingsdatensatz: turbulentes Medium + Supernova an den Parametergrenzen.

Festlegungen (Nutzer/Professor, 14.–19.12.2026, siehe ARBEITSPROTOKOLL.md):
  - Box L = 4 R_sf(n), Endzeit der SN 10 t_sf, R_sf und t_sf aus dem 256³-Fit der Gitterstudie
  - k fest (TurbGen, solenoidal, k = 2–6), Felder ρ, P, v_x, v_y, v_z (float32)
  - 128³ für n_H < 10 cm⁻³, 256³ für n_H ≥ 10 cm⁻³; in diesen Tests 256³ als 256³ gespeichert,
    bei 100 cm⁻³ zusätzlich 128³ zum Vergleich
  - Kühlvarianten: „revert“ (astronomix-Standard) und „kkb“ (Klemmen + Kappe 0,3 + harter Boden 10⁴ K)
  - Medium: CFL 1, t_end = 2 Codezeiten, 33 Snapshots (für GIFs), Seed 42
  - SN: 10⁵¹ erg thermisch im Zentrum, Einbringung 4/2 Zellen (128³) bzw. 8/4 Zellen (256³), CFL 0,1,
    200 Diagnose-Zeitpunkte, davon jeder 4. als vollständiger 3D-Zustand (51 Zustände inkl. Start)
  - dv aus der Zuordnung mach_mapping_20261214 (mit Revert kalibriert; Machzahl wird nachgemessen)

Ablauf je Fall (eigenes Verzeichnis, eigene status.json, Belegung per .claim):
  1. Medium mit ``medium_cooling_variant.py`` (Overlay-Originalcode)
  2. SN mit ``measure_homogeneous_shell_formation.py`` (Originalsolver + Diagnosen + 3D-Zustände)

Aufrufe (aus dem Projekt-Hauptverzeichnis):
  python -m Praktikum_Datenzubereitung.run_training_test prepare /export/data/bgschwen/supernovae-thesis/<dir>
  python -m Praktikum_Datenzubereitung.run_training_test run <dir> --cells 128   # oder 256
``run`` nimmt nur freie GPUs (autocvd, kein Warten) und startet je GPU einen noch nicht belegten Fall
der gewählten Auflösung. Nichts wird überschrieben.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .physikalische_einheiten import PhysicalScaling

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORIGINAL = ROOT / ".venv/mach-sweep-original"
OVERLAY, ASTRONOMIX = ORIGINAL / "fd_riemann_rerun_overlay", ORIGINAL / "astronomix-fd-riemann"
PYTHON = "/export/home/bgschwen/micromamba/envs/pde/bin/python"
MEDIUM_SCRIPT = HERE / "medium_cooling_variant.py"
SN_SCRIPT = HERE / "measure_homogeneous_shell_formation.py"
MACH_MAPPING = HERE / "mach_mapping_20261214" / "mach_mapping.json"

RSF_FIT = (18.57, -0.428)   # R_sf = A n^b pc (256³, grid_convergence_summary.json)
TSF_FIT = (27.04, -0.573)   # t_sf = A n^b kyr (256³)
BOX_FACTOR = 4.0
END_TIME_FACTOR = 10.0
ENERGY_ERG = 1.0e51
TEMPERATURE_K = 1.0e4
MEDIUM = {"t_end": 2.0, "cfl": 1.0, "num_snapshots": 33, "seed": 42}
SN = {"cfl": 0.1, "num_snapshots": 200, "full_state_every": 4}
VARIANT_ENV = {
    "revert": {},
    "kkb": {"ASTRO_COOLING_CLAMP_TO_FLOOR": "1", "ASTRO_COOLING_MAX_FRACTION": "0.3", "ASTRO_TEMPERATURE_FLOOR": "1"},
}
# (n_H, Machzahl, Kühlvariante, Zellen)
CASES = [(0.1, m, v, 128) for v in ("revert", "kkb") for m in (0.5, 2.0)] + \
        [(100.0, m, v, c) for c in (256, 128) for v in ("revert", "kkb") for m in (0.5, 2.0)]
MIN_GPU_MEMORY_MIB = {128: 11000, 256: 39000}


def _tag(x: float) -> str:
    return f"{x:g}".replace(".", "p")


def _dv(n_h: float, mach: float, box_pc: float) -> float:
    """dv für Ziel-Machzahl: M = a dv^b je n·L aus den Sweep-Daten, a und b in log(n·L) interpoliert.

    Gleiche Fitgewichte wie ``analyze_mach_calibration``; Stützstellen n·L = 10 … 10⁴ pc cm⁻³.
    Für Box 4 R_sf stimmt das mit ``new_boxes`` überein (n·L ≤ 1000)."""
    sweep = json.loads(MACH_MAPPING.read_text())["sweep"]
    nls, la, bs = [], [], []
    for key in sorted(sweep, key=float):
        row = sweep[key]
        w = 1.0 / np.maximum(np.asarray(row["std"]), 0.02)
        b, loga = np.polyfit(np.log(row["dv"]), np.log(row["mach"]), 1, w=w)
        nls.append(np.log10(float(key))); la.append(loga); bs.append(b)
    x = np.log10(n_h * box_pc)
    if not nls[0] <= x <= nls[-1]:
        raise ValueError(f"n·L = {n_h * box_pc:g} außerhalb des Sweeps")
    a, b = np.exp(np.interp(x, nls, la)), np.interp(x, nls, bs)
    return float((mach / a) ** (1.0 / b))


def case_setup(n_h: float, mach: float, variant: str, cells: int, base: Path,
               box_factor: float = BOX_FACTOR, dv: float | None = None, case_id: str | None = None) -> dict:
    case_id = case_id or f"nh{_tag(n_h)}_M{_tag(mach)}_{variant}_{cells}"
    d = base / case_id
    r_sf = RSF_FIT[0] * n_h ** RSF_FIT[1]
    t_sf = TSF_FIT[0] * n_h ** TSF_FIT[1]
    box = box_factor * r_sf
    scaling = PhysicalScaling(box, n_h, TEMPERATURE_K, mean_molecular_weight=0.61)
    duration_code = END_TIME_FACTOR * t_sf / (1.0e3 * scaling.time_unit_myr)
    injection_cells, smoothing_cells = 4.0 * cells / 128, 2.0 * cells / 128
    dv = _dv(n_h, mach, box) if dv is None else dv
    medium = d / "medium.npz"
    medium_cmd = [
        PYTHON, "-u", str(MEDIUM_SCRIPT),
        "--num-cells", str(cells), "--box-size", "1", "--t-end", str(MEDIUM["t_end"]),
        "--num-snapshots", str(MEDIUM["num_snapshots"]), "--save-snapshots", "--save-invalid",
        "--density", "1", "--pressure", "1", "--gamma", "1.6666666666666667", "--seed", str(MEDIUM["seed"]),
        "--cfl", str(MEDIUM["cfl"]), "--physical-box-size-pc", repr(box),
        "--physical-hydrogen-number-density", repr(n_h), "--physical-temperature-k", repr(TEMPERATURE_K),
        "--physical-mean-molecular-weight", "0.61", "--physical-mass-per-hydrogen-nucleus", "1.4",
        "--forcing-mode", "turbgen", "--driving-velocity", repr(dv),
        "--forcing-k-min", "2", "--forcing-k-max", "6", "--forcing-k-driving", "0.6",
        "--forcing-amplitude-factor", "1", "--forcing-solenoidal-weight", "1", "--forcing-steps-per-turnover", "10",
        "--fd-riemann", "--boundary", "periodic", "--cooling", "--cooling-model", "schure2009_cie",
        "--cooling-method", "implicit", "--cooling-floor-temperature-k", "10000",
        "--output", str(medium),
    ]
    sn_cmd = [
        PYTHON, "-u", str(SN_SCRIPT), "--input", str(medium), "--output", str(d / "supernova.npz"),
        "--fd-riemann", "--physical-explosion-energy-erg", repr(ENERGY_ERG),
        "--explosion-radius", repr(injection_cells / cells), "--smoothing-cells", repr(smoothing_cells),
        "--cfl", str(SN["cfl"]), "--duration", repr(duration_code), "--num-snapshots", str(SN["num_snapshots"]),
        "--phase-two-cooling-method", "implicit", "--save-invalid",
        "--full-state-dir", str(d / "full_states"), "--full-state-every", str(SN["full_state_every"]),
    ]
    return {"id": case_id, "dir": str(d), "n_H": n_h, "target_mach": mach, "cooling_variant": variant,
            "cells": cells, "driving_velocity": dv, "r_sf_pc": r_sf, "t_sf_kyr": t_sf, "box_pc": box,
            "dx_pc": box / cells, "injection_cells": injection_cells, "smoothing_cells": smoothing_cells,
            "sn_duration_kyr": END_TIME_FACTOR * t_sf, "sn_duration_code": duration_code,
            "medium_time_unit_myr": scaling.time_unit_myr, "env": VARIANT_ENV[variant],
            "medium_command": medium_cmd, "sn_command": sn_cmd}


def prepare(base: Path, box_factor: float = BOX_FACTOR, mach: float | None = None,
            cells: int | None = None) -> None:
    if (base / "manifest.json").exists():
        raise FileExistsError(f"{base}/manifest.json existiert bereits.")
    base.mkdir(parents=True, exist_ok=True)
    selected = [c for c in CASES if (mach is None or c[1] == mach) and (cells is None or c[3] == cells)]
    cases = [case_setup(*c, base, box_factor=box_factor) for c in selected]
    for case in cases:
        Path(case["dir"]).mkdir(exist_ok=False)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "rsf_fit": RSF_FIT, "tsf_fit": TSF_FIT,
                "box_factor": box_factor, "end_time_factor": END_TIME_FACTOR, "medium": MEDIUM, "supernova": SN,
                "variant_env": VARIANT_ENV, "mach_mapping": str(MACH_MAPPING), "cases": cases}
    (base / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    for c in cases:
        print(f"{c['id']:24s} L={c['box_pc']:7.2f} pc dx={c['dx_pc']:.4f} pc dv={c['driving_velocity']:.2f} "
              f"SN-Ende={c['sn_duration_kyr']:.4g} kyr ({c['sn_duration_code']:.4g} Code)")
    print(f"{len(cases)} Fälle vorbereitet in {base}")


def _status(case: dict, **update) -> None:
    path = Path(case["dir"]) / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status.update(update)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _gpu_memory_mib(gpu: int) -> int:
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True, env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"})
    return int(out.stdout.strip())


def medium_summary(case: dict) -> dict:
    """Eingaben und am Mediumende (t = 2) gemessene Größen; schreibt ``medium_summary.json``.

    Machzahl wie in der Kalibrierung: Volumenmittel |v|/c_s mit c_s = sqrt(gamma P/rho); zusätzlich
    massengewichtet. Die mittlere Dichte ist in der periodischen Box erhalten (Kontrollwert).
    """
    d = Path(case["dir"])
    z = np.load(d / "medium.npz")
    meta = json.loads(str(z["metadata_json"]))
    lay, sc = meta["state_layout"], meta["physical_scaling"]
    a = np.asarray(z["primitive_state"], dtype=np.float64)
    rho, p = a[lay["density_index"]], a[lay["pressure_index"]]
    v = np.sqrt(sum(a[lay[f"velocity_{c}_index"]] ** 2 for c in "xyz"))
    mach = v / np.sqrt(5.0 / 3.0 * p / rho)
    n_unit = case["n_H"]                               # Medium startet mit ρ = 1 (Code) ≙ Eingabedichte
    temp = TEMPERATURE_K * p / rho                       # T = 10⁴ K · P/ρ (μ = 0,61)
    out = {
        "id": case["id"], "split": case.get("split"),
        "input": {"n_H_cm3": case["n_H"], "driving_velocity": case["driving_velocity"],
                  "target_mach": case.get("target_mach"), "turbulence_seed": case.get("turbulence_seed"),
                  "box_pc": case["box_pc"], "cells": case["cells"], "cooling_variant": case["cooling_variant"]},
        "measured_t2": {
            "time_code": float(z["final_time"]) if "final_time" in z.files else None,
            "mean_n_H_cm3": float(rho.mean() * n_unit), "mean_density_code": float(rho.mean()),
            "mach_volume": float(mach.mean()),
            "mach_mass": float((rho * mach).sum() / rho.sum()),
            "sigma_ln_rho": float(np.log(rho).std()),
            "n_H_min_cm3": float(rho.min() * n_unit), "n_H_max_cm3": float(rho.max() * n_unit),
            "T_mean_volume_K": float(temp.mean()), "T_min_K": float(temp.min()),
            "velocity_rms_km_s": float(np.sqrt((v ** 2).mean()) * sc["velocity_unit_km_per_s"]),
        },
    }
    (d / "medium_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    return out


def _run_case(case: dict, gpu: int) -> None:
    d = Path(case["dir"])
    env = {**os.environ, **case["env"], "PYTHONPATH": os.pathsep.join(map(str, (OVERLAY, ASTRONOMIX))),
           "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "JAX_PLATFORMS": "cuda,cpu",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    now = lambda: datetime.now(timezone.utc).isoformat()
    _status(case, host=socket.gethostname(), gpu=gpu, phase="medium", medium_start_utc=now())
    with (d / "medium.log").open("x") as log:
        rc = subprocess.run(case["medium_command"], cwd=OVERLAY, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    _status(case, medium_returncode=rc, medium_finish_utc=now())
    if rc != 0 or not (d / "medium.npz").exists():
        _status(case, phase="failed_medium")
        return
    try:
        _status(case, medium_measured=medium_summary(case)["measured_t2"])
    except Exception as exc:                       # Diagnose darf den Lauf nicht abbrechen
        _status(case, medium_summary_error=repr(exc))
    if case.get("sn_command") is None:          # reine Medienläufe (Kalibrierung)
        _status(case, phase="complete")
        return
    _status(case, phase="supernova", sn_start_utc=now())
    with (d / "supernova.log").open("x") as log:
        rc = subprocess.run(case["sn_command"], cwd=OVERLAY, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    _status(case, sn_returncode=rc, sn_finish_utc=now(), phase="complete" if rc == 0 else "failed_supernova")


def run(base: Path, cells: int, max_parallel: int | None) -> None:
    from autocvd import autocvd

    manifest = json.loads((base / "manifest.json").read_text())
    pending = [c for c in manifest["cases"] if c["cells"] == cells and not (Path(c["dir"]) / ".claim").exists()]
    if max_parallel:
        pending = pending[:max_parallel]
    if not pending:
        print("Keine offenen Fälle für diese Auflösung.")
        return
    gpus = autocvd(num_gpus=len(pending), timeout=5, interval=1, set_env=False, progress=False)
    small = [g for g in gpus if _gpu_memory_mib(g) < MIN_GPU_MEMORY_MIB[cells]]
    if small:
        raise RuntimeError(f"GPU(s) {small} haben zu wenig Speicher für {cells}³ (< {MIN_GPU_MEMORY_MIB[cells]} MiB).")
    claimed = []
    for case, gpu in zip(pending, gpus):
        try:
            fd = os.open(Path(case["dir"]) / ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            continue
        os.write(fd, f"{socket.gethostname()} GPU {gpu} {datetime.now(timezone.utc).isoformat()}\n".encode())
        os.close(fd)
        claimed.append((case, gpu))
        print(f"Starte {case['id']} auf {socket.gethostname()} GPU {gpu}", flush=True)
    with ThreadPoolExecutor(max(1, len(claimed))) as pool:
        list(pool.map(lambda cg: _run_case(*cg), claimed))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("output_dir", type=Path)
    p.add_argument("--box-factor", type=float, default=BOX_FACTOR, help="Box L = Faktor · R_sf (Standard 4)")
    p.add_argument("--mach", type=float, default=None, help="nur Fälle mit dieser Ziel-Machzahl")
    p.add_argument("--cells", type=int, choices=(128, 256), default=None, help="nur Fälle mit dieser Auflösung")
    r = sub.add_parser("run")
    r.add_argument("output_dir", type=Path)
    r.add_argument("--cells", type=int, choices=(128, 256), required=True)
    r.add_argument("--max-parallel", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output_dir, args.box_factor, args.mach, args.cells)
    else:
        run(args.output_dir, args.cells, args.max_parallel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
