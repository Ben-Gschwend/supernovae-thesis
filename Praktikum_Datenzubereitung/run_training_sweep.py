"""Trainingsdaten-Sweep: turbulentes Medium (KKB-Kühlung) + Supernova bis 10 t_sf, Box 6 R_sf.

Festlegungen (Nutzer, 20.12.2026): n_H log-gleichverteilt 0,1–100 cm⁻³, Ziel-Machzahl gleichverteilt
0,5–2, eigener Turbulenz-Seed je Lauf; 128³ für n_H < 10, 256³ für n_H ≥ 10 (SN-Zustände konservativ
auf 128³ heruntergerechnet); 51 SN-Zustände (Start nach Einbringung + 50 bis 10 t_sf); dv aus der
KKB-Kalibrierung (``kkb_mach_calibration_20261220``). Medium speichert nur den Endzustand.

  prepare <dir> [--num 400] [--seed S] [--num-test 100]   – Fälle + Manifest (startet nichts)
  run <dir> [--max-parallel N] [--only-cells 128|256]     – Worker für diesen Knoten: wartet per
        autocvd auf freie GPUs, nimmt 256³-Fälle nur auf GPUs mit ≥ 39 GB, sonst 128³; läuft, bis
        keine offenen Fälle mehr übrig sind (Belegung über ``.claim``, mehrere Knoten parallel möglich)
  status <dir>                                            – Übersicht
  retry-sn <dir> <id> [--timeout S]                       – nur die Supernova eines Laufs wiederholen
        (Medium vorhanden, SN fehlgeschlagen); wartet per autocvd auf eine passende freie GPU dieses Knotens
  summary <dir>                                           – Tabelle aller Läufe (Eingaben + bei t = 2
        gemessene Größen aus ``medium_summary.json``) als ``summary.csv`` im Batchverzeichnis
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import run_training_test as rt

BOX_FACTOR = 6.0
DENSITY_RANGE = (0.1, 100.0)
MACH_RANGE = (0.5, 2.0)
HIGH_RES_FROM = 10.0
CALIBRATION = Path(__file__).resolve().parent / "kkb_mach_calibration_20261220" / "kkb_mach_calibration.json"
MIN_GPU_MIB = {128: 11000, 256: 39000}


def dv_for_mach(mach: float) -> float:
    """dv aus der KKB-Kalibrierung: Mittel der Machzahl über alle Dichten, log-log-linear interpoliert."""
    per = json.loads(CALIBRATION.read_text())["per_density"]
    dvs = np.asarray(next(iter(per.values()))["dv"], dtype=float)
    mach_mean = np.mean([np.asarray(v["mach"], dtype=float) for v in per.values()], axis=0)
    if not mach_mean[0] <= mach <= mach_mean[-1]:
        raise ValueError(f"M = {mach} außerhalb des kalibrierten Bereichs {mach_mean[0]:.2f}–{mach_mean[-1]:.2f}")
    return float(np.exp(np.interp(np.log(mach), np.log(mach_mean), np.log(dvs))))


def _replace_arg(cmd: list[str], flag: str, value: str | None) -> list[str]:
    cmd = list(cmd)
    i = cmd.index(flag)
    if value is None:
        del cmd[i]
    else:
        cmd[i + 1] = value
    return cmd


def prepare(base: Path, num: int, seed: int, num_test: int) -> None:
    if (base / "manifest.json").exists():
        raise FileExistsError(f"{base}/manifest.json existiert bereits.")
    rng = np.random.default_rng(seed)
    log_n = rng.uniform(np.log10(DENSITY_RANGE[0]), np.log10(DENSITY_RANGE[1]), num)
    machs = rng.uniform(*MACH_RANGE, num)
    turb_seeds = rng.choice(np.arange(1, 10**6), size=num, replace=False)
    test = set(rng.choice(num, size=num_test, replace=False).tolist())
    base.mkdir(parents=True, exist_ok=True)
    cases = []
    for i in range(num):
        n_h, mach = float(10 ** log_n[i]), float(machs[i])
        cells = 256 if n_h >= HIGH_RES_FROM else 128
        cid = f"run{i:04d}"
        c = rt.case_setup(n_h, mach, "kkb", cells, base, box_factor=BOX_FACTOR, dv=dv_for_mach(mach), case_id=cid)
        c["medium_command"] = _replace_arg(_replace_arg(c["medium_command"], "--save-snapshots", None),
                                           "--seed", str(int(turb_seeds[i])))
        c["sn_command"] = c["sn_command"] + ["--full-state-downsample", str(cells // 128)]
        c.update(turbulence_seed=int(turb_seeds[i]), split="test" if i in test else "train",
                 stored_cells=128, full_state_downsample=cells // 128)
        cases.append(c)
        Path(c["dir"]).mkdir(exist_ok=False)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "purpose": "Trainingsdaten U-Net (400er-Sweep)",
        "sampling_seed": seed, "density_range_cm3": DENSITY_RANGE, "density_sampling": "log-uniform",
        "mach_range": MACH_RANGE, "mach_sampling": "uniform", "high_res_from_cm3": HIGH_RES_FROM,
        "box_factor": BOX_FACTOR, "end_time_factor": rt.END_TIME_FACTOR, "rsf_fit": rt.RSF_FIT,
        "tsf_fit": rt.TSF_FIT, "cooling_variant": "kkb", "variant_env": rt.VARIANT_ENV["kkb"],
        "dv_calibration": str(CALIBRATION), "medium": {**rt.MEDIUM, "seed": "je Lauf", "snapshots_saved": False},
        "supernova": rt.SN, "split": {"train": num - num_test, "test": num_test,
                                      "note": "zufällige Zuordnung, Vorschlag – vor dem Training bestätigen"},
        "cases": cases,
    }
    (base / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    cnt = Counter(c["cells"] for c in cases)
    print(f"{num} Fälle in {base}: {cnt[128]} × 128³, {cnt[256]} × 256³; "
          f"{num - num_test} Training / {num_test} Test")
    for c in cases[:5]:
        print(f"  {c['id']} n={c['n_H']:.3g} M={c['target_mach']:.2f} dv={c['driving_velocity']:.3f} "
              f"{c['cells']}³ L={c['box_pc']:.4g} pc seed={c['turbulence_seed']} {c['split']}")


def _claim(case: dict, gpu: int) -> bool:
    try:
        fd = os.open(Path(case["dir"]) / ".claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{socket.gethostname()} GPU {gpu} {datetime.now(timezone.utc).isoformat()}\n".encode())
    os.close(fd)
    return True


def _pending(manifest: dict, cells: int | None) -> list[dict]:
    return [c for c in manifest["cases"] if (cells is None or c["cells"] == cells)
            and not (Path(c["dir"]) / ".claim").exists()]


def run(base: Path, max_parallel: int, only_cells: int | None) -> None:
    from autocvd import autocvd

    manifest = json.loads((base / "manifest.json").read_text())
    active: dict[int, threading.Thread] = {}
    host = socket.gethostname()
    print(f"Worker auf {host}, höchstens {max_parallel} parallel", flush=True)
    while True:
        active = {g: t for g, t in active.items() if t.is_alive()}
        if not _pending(manifest, only_cells):
            break
        if len(active) >= max_parallel:
            time.sleep(60)
            continue
        try:
            gpu = autocvd(num_gpus=1, timeout=600, interval=30, set_env=False, progress=False)[0]
        except Exception:
            continue                                  # keine freie GPU in 10 min – weiter warten
        if gpu in active:
            time.sleep(60)
            continue
        mem = rt._gpu_memory_mib(gpu)
        order = [256, 128] if mem >= MIN_GPU_MIB[256] else [128]
        if only_cells:
            order = [c for c in order if c == only_cells]
        case = None
        for cells in order:
            for c in _pending(manifest, cells):
                if _claim(c, gpu):
                    case = c
                    break
            if case:
                break
        if case is None:
            if not _pending(manifest, only_cells):
                break
            time.sleep(300)                            # nur Fälle offen, die auf diese GPU nicht passen
            continue
        print(f"{datetime.now():%H:%M:%S} Starte {case['id']} ({case['cells']}³, n={case['n_H']:.3g}) "
              f"auf {host} GPU {gpu}", flush=True)
        t = threading.Thread(target=rt._run_case, args=(case, gpu), daemon=False)
        t.start()
        active[gpu] = t
        time.sleep(90)                                # Speicherbelegung abwarten, bevor autocvd erneut fragt
    for t in active.values():
        t.join()
    print(f"Worker auf {host} beendet: keine offenen Fälle mehr.", flush=True)


def status(base: Path) -> None:
    manifest = json.loads((base / "manifest.json").read_text())
    phases = Counter()
    for c in manifest["cases"]:
        s = Path(c["dir"]) / "status.json"
        phase = json.loads(s.read_text()).get("phase") if s.exists() else (
            "claimed" if (Path(c["dir"]) / ".claim").exists() else "offen")
        phases[(c["cells"], phase)] += 1
    for (cells, phase), n in sorted(phases.items()):
        print(f"{cells}³ {phase:18s} {n}")


def retry_supernova(base: Path, case_id: str, timeout: int) -> None:
    import subprocess
    from autocvd import autocvd

    manifest = json.loads((base / "manifest.json").read_text())
    case = next(c for c in manifest["cases"] if c["id"] == case_id)
    d = Path(case["dir"])
    st = json.loads((d / "status.json").read_text())
    if st.get("phase") != "failed_supernova" or not (d / "medium.npz").exists():
        raise RuntimeError(f"{case_id}: Phase {st.get('phase')!r} bzw. medium.npz fehlt – keine SN-Wiederholung.")
    if (d / "supernova.npz").exists() or any((d / "full_states").glob("state_*.npy")):
        raise RuntimeError(f"{case_id}: SN-Ergebnisse vorhanden – nicht überschreiben.")
    deadline = time.time() + timeout
    while True:
        gpu = autocvd(num_gpus=1, timeout=max(60, int(deadline - time.time())), interval=30,
                      set_env=False, progress=False)[0]
        if rt._gpu_memory_mib(gpu) >= MIN_GPU_MIB[case["cells"]]:
            break
        if time.time() > deadline:
            raise TimeoutError("keine passende GPU frei")
        time.sleep(120)
    n = len(list(d.glob("supernova_versuch*.log"))) + 1
    (d / "supernova.log").rename(d / f"supernova_versuch{n}.log")
    (d / "status.json").rename(d / f"status_sn_versuch{n}.json")
    (d / "full_states").rmdir()
    fresh = {k: v for k, v in st.items() if not k.startswith("sn_")}
    fresh.update(phase="supernova", sn_retry=n, host=socket.gethostname(), gpu=gpu,
                 sn_start_utc=datetime.now(timezone.utc).isoformat())
    rt._status(case, **fresh)
    print(f"{case_id}: Supernova-Wiederholung {n} auf {socket.gethostname()} GPU {gpu}", flush=True)
    env = {**os.environ, **case["env"], "PYTHONPATH": os.pathsep.join(map(str, (rt.OVERLAY, rt.ASTRONOMIX))),
           "CUDA_VISIBLE_DEVICES": str(gpu), "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "JAX_PLATFORMS": "cuda,cpu",
           "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    with (d / "supernova.log").open("x") as log:
        rc = subprocess.run(case["sn_command"], cwd=rt.OVERLAY, env=env, stdout=log,
                            stderr=subprocess.STDOUT).returncode
    rt._status(case, sn_returncode=rc, sn_finish_utc=datetime.now(timezone.utc).isoformat(),
               phase="complete" if rc == 0 else "failed_supernova")
    print(f"{case_id}: fertig, rc={rc}", flush=True)


def summary(base: Path) -> Path:
    import csv

    manifest = json.loads((base / "manifest.json").read_text())
    rows = []
    for c in manifest["cases"]:
        f = Path(c["dir"]) / "medium_summary.json"
        s = Path(c["dir"]) / "status.json"
        row = {"id": c["id"], "split": c["split"], "n_H_input_cm3": c["n_H"], "dv_input": c["driving_velocity"],
               "target_mach": c["target_mach"], "turbulence_seed": c["turbulence_seed"], "cells": c["cells"],
               "box_pc": c["box_pc"], "t_sf_kyr": c["t_sf_kyr"],
               "phase": json.loads(s.read_text()).get("phase") if s.exists() else "offen"}
        if f.exists():
            row.update({f"t2_{k}": v for k, v in json.loads(f.read_text())["measured_t2"].items()})
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    out = base / "summary.csv"
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} Läufe, {sum('t2_mach_volume' in r for r in rows)} mit Messwerten bei t = 2")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    pp = sub.add_parser("prepare")
    pp.add_argument("output_dir", type=Path)
    pp.add_argument("--num", type=int, default=400)
    pp.add_argument("--seed", type=int, default=20261220)
    pp.add_argument("--num-test", type=int, default=100)
    r = sub.add_parser("run")
    r.add_argument("output_dir", type=Path)
    r.add_argument("--max-parallel", type=int, default=8)
    r.add_argument("--only-cells", type=int, choices=(128, 256), default=None)
    sub.add_parser("status").add_argument("output_dir", type=Path)
    sub.add_parser("summary").add_argument("output_dir", type=Path)
    rs = sub.add_parser("retry-sn")
    rs.add_argument("output_dir", type=Path)
    rs.add_argument("case_id")
    rs.add_argument("--timeout", type=int, default=6 * 3600)
    args = p.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output_dir, args.num, args.seed, args.num_test)
    elif args.command == "run":
        run(args.output_dir, args.max_parallel, args.only_cells)
    elif args.command == "retry-sn":
        retry_supernova(args.output_dir, args.case_id, args.timeout)
    elif args.command == "summary":
        summary(args.output_dir)
    else:
        status(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
