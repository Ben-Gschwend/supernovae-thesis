"""Bereite homogene Phase-2-Läufe vor und führe sie parallel aus."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from .physikalische_einheiten import PhysicalScaling
from .run_training_dataset import _supernova_is_usable, _write_manifest
from .sedov_analytic import sedov_energy_constant


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / ".venv/mach-sweep-original"
OVERLAY = ORIGINAL / "fd_riemann_rerun_overlay"
ASTRONOMIX = ORIGINAL / "astronomix-fd-riemann"
PHASE_TWO = "Praktikum_Datenzubereitung.supernovae_turbolenz"
ORIGINAL_SCRIPT = OVERLAY / "Praktikum_Datenzubereitung/supernovae_turbolenz.py"
DIAGNOSTIC_SCRIPT = Path(__file__).with_name("measure_homogeneous_shell_formation.py")
DENSITIES = (0.1, 1.0, 10.0, 100.0)
SCALED_DENSITIES = (0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0)
CELLS = 128
BOX_PC = 100.0
TEMPERATURE_K = 1.0e4
ENERGY_ERG = 1.0e51
CFL = 0.1
SNAPSHOTS = 120
SCALED_END_TIME_FACTOR = 2.5
# Nutzerentscheidung 09.12.2026: Einbringung in Zellen statt pc. Bei L = 4 R_sf
# und 128 Zellen entsprechen 4 Zellen R_sf/8 und 2 Zellen R_sf/16.
INJECTION_CELLS = 4.0
SMOOTHING_CELLS = 2.0
# Fitparameter des einheitlichen 2,5-t_sf-Datensatzes (4-Zellen-Einbringung);
# dienen nur der Schätzung des Endradius bei erlaubtem Randkontakt.
LATE_FIT_PARAMETERS = (Path(__file__).with_name("sedov_scaled_shell_formation_20261209_2p5x_inj4cells")
                       / "sedov_shock_radii_points_fit_2p5x_with_inj4cells_parameters.json")


def _late_fit_reference(path):
    """Lies je Dichte (t_ref, R_ref, späte Steigung) am Ende des gefitteten Datenbereichs."""
    if path is None or not Path(path).is_file():
        return {}
    reference = {}
    for fit in json.loads(Path(path).read_text(encoding="utf-8"))["fits"]:
        t_ref = fit["fit_time_range_kyr"][1]
        x = t_ref / fit["t_break_kyr"]
        s = fit["smoothness_fixed"]
        r_ref = (fit["amplitude_pc"] * x**fit["slope_early"]
                 * (1.0 + x**s) ** ((fit["slope_late"] - fit["slope_early"]) / s))
        reference[float(fit["hydrogen_number_density_cm3"])] = (t_ref, r_ref, fit["slope_late"])
    return reference


def _source_hashes() -> dict[str, str]:
    sources = (
        ORIGINAL_SCRIPT,
        ASTRONOMIX / "astronomix/time_stepping/time_integration.py",
    )
    return {
        str(path.relative_to(ORIGINAL)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }


def prepare(output_dir: Path, end_time_kyr: float) -> None:
    if not math.isfinite(end_time_kyr) or end_time_kyr <= 0.0:
        raise ValueError("--end-time-kyr muss endlich und positiv sein.")
    hashes = _source_hashes()
    ambient = PhysicalScaling(BOX_PC, min(DENSITIES), TEMPERATURE_K, mean_molecular_weight=0.61)
    duration = end_time_kyr / (1.0e3 * ambient.time_unit_myr)
    beta = sedov_energy_constant(gamma=ambient.gamma)
    radius_pc = BOX_PC * beta * (ambient.explosion_energy_code(ENERGY_ERG) * duration**2)**0.2
    if radius_pc >= BOX_PC / 2:
        raise ValueError(
            f"Die analytische Front bei n_H={min(DENSITIES):g} cm⁻³ erreicht zum "
            f"Endzeitpunkt {radius_pc:.2f} pc. Setze eine kürzere Endzeit für die 100-pc-Box."
        )

    manifest = {
        "solver": "FD_RIEMANN_IDEAL_GAS",
        "original_source_sha256": hashes,
        "duration_kyr": end_time_kyr,
        "duration_code": duration,
        "max_sedov_radius_at_end_pc": radius_pc,
        "num_cells": [CELLS] * 3,
        "box_size_pc": BOX_PC,
        "cfl": CFL,
        "num_snapshots": SNAPSHOTS,
        "explosion_energy_erg": ENERGY_ERG,
        "explosion_radius_code": 0.03,
        "smoothing_cells": 2.0,
        "runs": [],
    }
    setups = [{"hydrogen_number_density_cm3": density, "box_size_pc": BOX_PC}
              for density in DENSITIES]
    _write_inputs(output_dir, manifest, setups, CELLS, (False, True))
    print(f"Endzeit {end_time_kyr:g} kyr, analytischer Maximalradius {radius_pc:.2f} pc.")


def _scaled_setups(densities, cells, end_time_factor, reference_manifest,
                    injection_cells=INJECTION_CELLS, smoothing_cells=SMOOTHING_CELLS,
                    allow_boundary_contact=False, late_fit_parameters=None, reference_fit=None):
    if cells < 8 or cells % 2:
        raise ValueError("--cells muss gerade und mindestens 8 sein.")
    if not math.isfinite(end_time_factor) or end_time_factor <= 1:
        raise ValueError("--end-time-factor muss endlich und größer als 1 sein.")
    if any(not math.isfinite(density) or density <= 0 for density in densities):
        raise ValueError("Alle Wasserstoffdichten müssen endlich und positiv sein.")
    if len(set(densities)) != len(densities):
        raise ValueError("Jede Wasserstoffdichte darf nur einmal vorkommen.")
    if not (math.isfinite(injection_cells) and injection_cells > 0):
        raise ValueError("--injection-cells muss endlich und positiv sein.")
    if not (math.isfinite(smoothing_cells) and smoothing_cells > 0):
        raise ValueError("--smoothing-cells muss endlich und positiv sein.")

    measured = {}
    if reference_manifest is not None:
        old = json.loads(reference_manifest.read_text(encoding="utf-8"))
        for case in old["runs"]:
            shell = case.get("shell_formation") or {}
            if case["cooling"] and case["status"] == "complete" and shell.get("status") == "measured":
                measured[case["hydrogen_number_density_cm3"]] = (shell["radius_pc"], shell["time_kyr"])
        missing = [density for density in densities if density not in measured]
        if missing:
            raise ValueError(f"Im Referenzmanifest fehlen belastbare Messwerte für n_H={missing}.")

    if reference_fit is not None:
        if measured:
            raise ValueError("--reference-fit und --reference-manifest schließen sich aus.")
        r_a, r_b, t_a, t_b = reference_fit
        measured = {density: (r_a * density**r_b, t_a * density**t_b) for density in densities}

    beta = sedov_energy_constant()
    late = _late_fit_reference(late_fit_parameters) if allow_boundary_contact else {}
    setups = []
    for density in densities:
        analytic_radius = 22.6 * density**(-0.42)
        analytic_time = 44.0 * density**(-0.55)
        radius, time = measured.get(density, (analytic_radius, analytic_time))
        if not (math.isfinite(radius) and radius > 0 and math.isfinite(time) and time > 0):
            raise ValueError(f"Ungültige Referenz für n_H={density:g}.")
        box = 4.0 * radius
        dx = box / cells
        # Einbringungsradius und Glättung in Zellen (ohne pc-Obergrenze).
        # Achtung: Bei einer Gitterstudie mit anderem --cells ändert sich so
        # die physikalische Größe des Profils; dort Zellzahlen anpassen.
        # Frühere Batches (bis 09.12.2026) nutzten min(3 pc, R_sf/8) und
        # min(1,5625 pc, R_sf/16) mit analytischem R_sf.
        injection_radius = injection_cells * dx
        smoothing_pc = smoothing_cells * dx
        if injection_radius >= radius:
            raise ValueError(f"n_H={density:g}: Einbringungsradius {injection_radius:.3g} pc >= R_sf.")
        scaling = PhysicalScaling(box, density, TEMPERATURE_K, mean_molecular_weight=0.61)
        end_time = end_time_factor * time
        duration = end_time / (1.0e3 * scaling.time_unit_myr)
        end_radius = box * beta * (scaling.explosion_energy_code(ENERGY_ERG) * duration**2)**0.2
        boundary = {}
        if end_radius + dx >= box / 2:
            if not allow_boundary_contact:
                raise ValueError(
                    f"n_H={density:g}: analytischer Endradius {end_radius:.3g} pc "
                    f"liegt zu nahe an der Boxfläche bei {box / 2:.3g} pc. "
                    "Verkürze das Zeitfenster."
                )
            # Sedov–Taylor R ∝ t^(2/5): Zeit, zu der die adiabatische Front die Boxfläche erreicht.
            sedov_contact = end_time * ((box / 2 - dx) / end_radius) ** 2.5
            boundary = {"boundary_contact_allowed": True, "box_half_pc": box / 2,
                        "sedov_contact_time_kyr": sedov_contact,
                        "late_slope_radius_at_end_pc": None, "late_slope_contact_time_kyr": None}
            message = (f"WARNUNG n_H={density:g}: Randkontakt erlaubt. Boxhälfte {box / 2:.4g} pc; "
                       f"Sedov–Taylor-Endradius {end_radius:.4g} pc (Kontakt ab ≈{sedov_contact:.4g} kyr)")
            if density in late:
                t_ref, r_ref, slope = late[density]
                late_radius = r_ref * (end_time / t_ref) ** slope
                late_contact = t_ref * ((box / 2 - dx) / r_ref) ** (1.0 / slope)
                boundary.update({"late_slope_reference": {"t_ref_kyr": t_ref, "radius_ref_pc": r_ref,
                                                          "slope": slope, "source": str(late_fit_parameters)},
                                 "late_slope_radius_at_end_pc": late_radius,
                                 "late_slope_contact_time_kyr": late_contact})
                message += (f"; späte Steigung {slope:.3f} ab {t_ref:.4g} kyr ({r_ref:.4g} pc): "
                            f"Endradius ≈{late_radius:.4g} pc, Kontakt ab ≈{late_contact:.4g} kyr")
            else:
                message += "; keine Fitreferenz für die späte Steigung"
            print(message + ".", flush=True)
        setups.append({
            "hydrogen_number_density_cm3": density,
            "reference_shell_radius_pc": radius, "reference_shell_time_kyr": time,
            "box_size_pc": box, "cell_width_pc": dx,
            "duration_kyr": end_time, "duration_code": duration,
            "sedov_radius_at_end_pc": end_radius,
            "explosion_radius_pc": injection_radius, "explosion_radius_code": injection_radius / box,
            "smoothing_pc": smoothing_pc, "smoothing_cells": smoothing_pc / dx,
            "injection_cells": injection_radius / dx,
            **boundary,
        })
    return setups


def prepare_scaled(output_dir, densities, cells, end_time_factor, reference_manifest, with_adiabatic,
                   injection_cells=INJECTION_CELLS, smoothing_cells=SMOOTHING_CELLS,
                   allow_boundary_contact=False, late_fit_parameters=LATE_FIT_PARAMETERS,
                   num_snapshots=SNAPSHOTS, reference_fit=None):
    if num_snapshots < 2:
        raise ValueError("--num-snapshots muss mindestens 2 sein.")
    setups = _scaled_setups(densities, cells, end_time_factor, reference_manifest,
                            injection_cells, smoothing_cells, allow_boundary_contact, late_fit_parameters,
                            reference_fit)
    manifest = {
        "solver": "FD_RIEMANN_IDEAL_GAS",
        "original_source_sha256": _source_hashes(),
        "diagnostic_script_sha256": hashlib.sha256(DIAGNOSTIC_SCRIPT.read_bytes()).hexdigest(),
        "num_cells": [cells] * 3, "box_to_shell_radius": 4.0,
        "end_time_factor": end_time_factor,
        "injection_rule": {"explosion_radius_cells": injection_cells, "smoothing_cells": smoothing_cells,
                           "pc_cap": None},
        "reference_manifest": str(reference_manifest.resolve()) if reference_manifest else None,
        "reference_fit": ({"r_sf_pc": [reference_fit[0], reference_fit[1]], "t_sf_kyr": [reference_fit[2], reference_fit[3]],
                           "form": "A * n_H**b"} if reference_fit else None),
        "analytic_reference": "Kim & Ostriker (2015), Gl. 7–8, https://arxiv.org/abs/1410.1537",
        "allow_boundary_contact": allow_boundary_contact,
        "cfl": CFL, "num_snapshots": num_snapshots, "explosion_energy_erg": ENERGY_ERG,
        "max_parallel": 7, "runs": [],
    }
    _write_inputs(output_dir, manifest, setups, cells, (True, False) if with_adiabatic else (True,))
    print("n_H [cm^-3] | R_sf [pc] | L [pc] | dx [pc] | t_end [kyr] | R_inj [pc] | Glättung [pc]")
    for case in setups:
        keys = ("hydrogen_number_density_cm3", "reference_shell_radius_pc", "box_size_pc",
                "cell_width_pc", "duration_kyr", "explosion_radius_pc", "smoothing_pc")
        print(" | ".join(f"{case[key]:.5g}" for key in keys))


def _write_inputs(output_dir, manifest, setups, cells, cooling_modes):
    output_dir.mkdir(parents=True, exist_ok=False)
    state = np.zeros((5, cells, cells, cells), dtype=np.float32)
    state[0] = state[4] = 1.0
    state_layout = {
        "density_index": 0, "velocity_x_index": 1, "velocity_y_index": 2,
        "velocity_z_index": 3, "pressure_index": 4,
    }
    for setup in setups:
        density = setup["hydrogen_number_density_cm3"]
        scaling = PhysicalScaling(setup["box_size_pc"], density, TEMPERATURE_K, mean_molecular_weight=0.61)
        for cooling in cooling_modes:
            name = f"nh{density:g}_{'schure' if cooling else 'adiabatic'}".replace(".", "p")
            medium = f"{name}_medium.npz"
            metadata = {
                "phase": "homogeneous_initial_medium",
                "valid": True,
                "t_end": 0.0,
                "box_size": [1.0] * 3,
                "num_cells": [cells] * 3,
                "gamma": scaling.gamma,
                "boundary": "periodic",
                "state_layout": state_layout,
                "physical_scaling": scaling.to_metadata(),
                "cooling": cooling,
            }
            if cooling:
                metadata.update({
                    "cooling_model": "schure2009_cie",
                    "cooling_method": "implicit",
                    "cooling_floor_temperature": scaling.temperature_code_from_kelvin(TEMPERATURE_K),
                    "cooling_floor_temperature_k": TEMPERATURE_K,
                    "cooling_table_source": "Schure et al. (2009), arXiv:0909.5204",
                })
            np.savez_compressed(
                output_dir / medium, primitive_state=state,
                metadata_json=json.dumps(metadata),
            )
            manifest["runs"].append({
                **setup, "id": name, "cooling": cooling,
                "input": medium, "output": f"{name}_supernova.npz", "log": f"{name}.log",
                "status": "prepared",
            })
    _write_manifest(output_dir / "manifest.json", manifest)
    print(f"{len(manifest['runs'])} Anfangszustände vorbereitet in {output_dir}")


def _run_case(command: list[str], log: Path, gpu: int) -> int:
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (OVERLAY, ASTRONOMIX))),
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "JAX_PLATFORMS": "cuda,cpu",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    with log.open("x", encoding="utf-8") as stream:
        return subprocess.run(
            command, cwd=OVERLAY, env=env, stdout=stream, stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def _validate_result(result: Path, duration: float) -> tuple[bool, str]:
    valid, diagnostic = _supernova_is_usable(result)
    if not valid:
        return valid, diagnostic
    with np.load(result, allow_pickle=False) as data:
        times = data["local_time_points"]
        if not math.isclose(float(times[-1]), duration, rel_tol=1e-5):
            return False, "Letzter Snapshot liegt außerhalb der erwarteten Endzeit."
    return True, diagnostic


def _check_manifest_sources(manifest: dict) -> None:
    if manifest["original_source_sha256"] != _source_hashes():
        raise ValueError("Die Originalquellen stimmen nicht mit dem Manifest überein.")
    expected = manifest.get("diagnostic_script_sha256")
    if expected and expected != hashlib.sha256(DIAGNOSTIC_SCRIPT.read_bytes()).hexdigest():
        raise ValueError("Das Diagnoseskript stimmt nicht mit dem Manifest überein.")


CLAIM_FILE = ".claim"


def run_waiting(output_dir: Path) -> int:
    """Warte ohne Sperre auf freie GPUs; übernimm den Batch nur, wenn kein anderer Knoten schneller war.

    Mehrere Knoten dürfen gleichzeitig auf denselben Batch warten. Wer zuerst
    GPUs bekommt, legt ``.claim`` atomar an (O_CREAT|O_EXCL, auf NFS ≥ 3 atomar);
    alle anderen beenden sich danach ohne zu rechnen.
    """
    path = output_dir / "manifest.json"
    claim = output_dir / CLAIM_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    _check_manifest_sources(manifest)
    cases = [case for case in manifest["runs"] if case["status"] == "prepared"]
    host = socket.gethostname()
    if not cases or claim.exists():
        print(f"Nichts zu tun auf {host}: Batch bereits übernommen oder ohne vorbereitete Fälle.", flush=True)
        return 0
    from autocvd import autocvd

    print(f"Warte auf {len(cases)} freie GPU(s) auf {host} …", flush=True)
    while True:
        gpus = autocvd(num_gpus=len(cases), timeout=None, interval=30, set_env=False, progress=False)
        if claim.exists():
            print(f"{host}: GPU frei, aber Batch bereits von {claim.read_text().strip()} übernommen – Ende.",
                  flush=True)
            return 0
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            print(f"{host}: Batch wurde gerade von einem anderen Knoten übernommen – Ende.", flush=True)
            return 0
        with os.fdopen(fd, "w") as stream:
            stream.write(f"{host} GPU {','.join(map(str, gpus))} {datetime.now(timezone.utc).isoformat()}\n")
        break
    with (output_dir / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        cases = [case for case in manifest["runs"] if case["status"] == "prepared"]
        if cases:
            print(f"{host}: Batch übernommen, GPU(s) {gpus}.", flush=True)
            _run_cases(cases, output_dir, path, manifest, gpus=gpus)
    return int(any(case["status"] != "complete" for case in manifest["runs"]))


def run(output_dir: Path, max_parallel: int | None = None, wait_for_gpu: bool = False) -> int:
    if wait_for_gpu:
        return run_waiting(output_dir)
    path = output_dir / "manifest.json"
    with (output_dir / ".batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        _check_manifest_sources(manifest)
        cases = [case for case in manifest["runs"] if case["status"] == "prepared"]
        if cases:
            parallel = max_parallel if max_parallel is not None else manifest.get("max_parallel", len(cases))
            if parallel < 1:
                raise ValueError("--max-parallel muss positiv sein.")
            for start in range(0, len(cases), parallel):
                _run_cases(cases[start:start + parallel], output_dir, path, manifest)
    return int(any(case["status"] != "complete" for case in manifest["runs"]))


def _run_cases(cases: list[dict], output_dir: Path, path: Path, manifest: dict,
               gpus: list[int] | None = None) -> None:
    from autocvd import autocvd

    for case in cases:
        if not (output_dir / case["input"]).is_file():
            raise FileNotFoundError(case["input"])
        if any((output_dir / case[key]).exists() for key in ("output", "log")):
            raise FileExistsError(f"Vorhandene Ausgaben für {case['id']}")
    if gpus is None:
        gpus = autocvd(num_gpus=len(cases), timeout=5, interval=1, set_env=False)
    if len(set(gpus)) != len(cases):
        raise RuntimeError(f"autocvd lieferte {gpus}, erwartet sind {len(cases)} verschiedene GPUs.")
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        running = {}
        for case, gpu in zip(cases, gpus, strict=True):
            log = output_dir / case["log"]
            entrypoint = [str(DIAGNOSTIC_SCRIPT)] if "diagnostic_script_sha256" in manifest else ["-m", PHASE_TWO]
            config = manifest | case
            command = [
                sys.executable, "-u", *entrypoint,
                "--input", str(output_dir / case["input"]),
                "--output", str(output_dir / case["output"]),
                "--fd-riemann", "--physical-explosion-energy-erg", str(manifest["explosion_energy_erg"]),
                "--explosion-radius", str(config["explosion_radius_code"]),
                "--smoothing-cells", str(config["smoothing_cells"]),
                "--cfl", str(manifest["cfl"]), "--duration", str(config["duration_code"]),
                "--num-snapshots", str(manifest["num_snapshots"]),
                "--phase-two-cooling-method", "implicit", "--save-invalid",
            ]
            case.update({
                "status": "running", "command": command, "host": socket.gethostname(),
                "cuda_visible_devices": gpu, "start_utc": datetime.now(timezone.utc).isoformat(),
            })
            _write_manifest(path, manifest)
            print(f"Starte {case['id']} auf GPU {gpu}. Log: {log}", flush=True)
            running[pool.submit(_run_case, command, log, gpu)] = case
        for future in as_completed(running):
            case = running[future]
            case["finish_utc"] = datetime.now(timezone.utc).isoformat()
            try:
                case["returncode"] = future.result()
                if case["returncode"] != 0:
                    case["status"] = "simulation_failed"
                else:
                    result = output_dir / case["output"]
                    valid, diagnostic = _validate_result(result, (manifest | case)["duration_code"])
                    if valid and "diagnostic_script_sha256" in manifest:
                        with np.load(result, allow_pickle=False) as data:
                            metadata = json.loads(data["metadata_json"].item())
                        case["shell_formation"] = metadata["shell_formation"]
                        case["box_boundary_disturbed"] = metadata["box_boundary_disturbed"]
                    case["status"] = "complete" if valid else "invalid"
                    case["diagnostic"] = diagnostic
            except (OSError, ValueError, KeyError) as error:
                case["status"] = "error"
                case["diagnostic"] = str(error)
            _write_manifest(path, manifest)
            print(f"{case['id']}: {case['status']}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    setup = subcommands.add_parser("prepare", help="Erzeuge nur Anfangsdateien und Manifest.")
    setup.add_argument("output_dir", type=Path)
    setup.add_argument("--end-time-kyr", type=float, default=50.0)
    scaled = subcommands.add_parser("prepare-scaled", help="Bereite eine Box mit L=4 R_sf je Dichte vor.")
    scaled.add_argument("output_dir", type=Path)
    scaled.add_argument("--densities", type=float, nargs="+", default=SCALED_DENSITIES)
    scaled.add_argument("--cells", type=int, default=CELLS, help="Zellzahl je Achse.")
    scaled.add_argument("--end-time-factor", type=float, default=SCALED_END_TIME_FACTOR,
                        help="Endzeit als Vielfaches von t_sf (Standard: %(default)s).")
    scaled.add_argument("--reference-manifest", type=Path, help="Nutze gemessene Schalenbildungsradien und -zeiten.")
    scaled.add_argument("--reference-fit", type=float, nargs=4, metavar=("R_A", "R_B", "T_A", "T_B"),
                        help="R_sf = R_A n^R_B pc und t_sf = T_A n^T_B kyr, z. B. 256³-Fit: 18.57 -0.428 27.04 -0.573.")
    scaled.add_argument("--with-adiabatic", action="store_true", help="Erzeuge zusätzlich adiabatische Kontrollfälle.")
    scaled.add_argument("--injection-cells", type=float, default=INJECTION_CELLS,
                        help="Nominaler Einbringungsradius in Zellen (Standard: %(default)s).")
    scaled.add_argument("--smoothing-cells", type=float, default=SMOOTHING_CELLS,
                        help="Tanh-Glättungsbreite in Zellen (Standard: %(default)s).")
    scaled.add_argument("--allow-boundary-contact", action="store_true",
                        help="Erlaube Endzeiten, bei denen die Front die Boxfläche erreicht (nur Warnung).")
    scaled.add_argument("--late-fit-parameters", type=Path, default=LATE_FIT_PARAMETERS,
                        help="Fitparameter-JSON für die Endradius-Schätzung mit später Steigung.")
    scaled.add_argument("--num-snapshots", type=int, default=SNAPSHOTS,
                        help="Anzahl gespeicherter Zeitpunkte (Standard: %(default)s).")
    start = subcommands.add_parser("run", help="Starte jeden vorbereiteten Fall auf einer freien GPU.")
    start.add_argument("output_dir", type=Path)
    start.add_argument("--max-parallel", type=int)
    start.add_argument("--wait-for-gpu", action="store_true",
                       help=("Unbegrenzt warten, bis autocvd völlig freie GPUs findet; mehrere Knoten dürfen "
                             "auf denselben Batch warten, nur der erste übernimmt ihn (.claim). Standard: 5 s."))
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if args.action == "prepare":
        prepare(output_dir, args.end_time_kyr)
        return 0
    if args.action == "prepare-scaled":
        prepare_scaled(output_dir, args.densities, args.cells, args.end_time_factor,
                       args.reference_manifest, args.with_adiabatic,
                       args.injection_cells, args.smoothing_cells, args.allow_boundary_contact,
                       args.late_fit_parameters, args.num_snapshots, args.reference_fit)
        return 0
    return run(output_dir, args.max_parallel, args.wait_for_gpu)


if __name__ == "__main__":
    raise SystemExit(main())
