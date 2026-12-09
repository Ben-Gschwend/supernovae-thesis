"""Erzeuge ein GIF der Schockradien aus dem homogenen Sedov-Batch.

Die skalierten Läufe liefern Schockradien aus 3D-Radialprofilen. Für ältere
Ausgaben werden die Radien wie bisher aus dem zentralen z-Schnitt bestimmt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from .physikalische_einheiten import HYDROGEN_MASS_G, PARSEC_CM
from .sedov_analytic import sedov_energy_constant


DEFAULT_DIR = Path("Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1")
DEFAULT_FILENAME = "sedov_shock_radii_8runs.gif"


def load_run(path: Path, label: str, density: float, cooling: bool, radius_floor_pc: float):
    with np.load(path, allow_pickle=False) as data:
        if {"time_kyr", "shock_radius_pc"}.issubset(data.files):
            metadata = json.loads(data["metadata_json"].item())
            shell = metadata.get("shell_formation", {})
            return {"label": label, "time": data["time_kyr"], "shock": data["shock_radius_pc"],
                    "shell": shell if shell.get("status") == "measured" else None}
        required = {"time_points", "density", "metadata_json"}
        if not required.issubset(data.files):
            raise ValueError(f"{path}: erforderliche Arrays fehlen: {required - set(data.files)}")
        rho = np.asarray(data["density"], dtype=float)
        times = np.asarray(data["time_points"], dtype=float)
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
    if rho.ndim != 3 or rho.shape[0] != times.size:
        raise ValueError(f"{path}: unerwartete Dichte-/Zeitform {rho.shape}, {times.shape}")
    scaling = metadata.get("physical_scaling") or {}
    box_pc = float(scaling.get("box_size_pc", 100.0))
    time_unit_myr = float(scaling["time_unit_Myr"])
    n = rho.shape[1]
    dx = box_pc / n
    coords = (np.arange(n) + 0.5) * dx - box_pc / 2
    xx, yy = np.meshgrid(coords, coords, indexing="ij")
    radius = np.hypot(xx, yy)
    dr = dx
    edges = np.arange(0.0, np.hypot(box_pc / 2, box_pc / 2) + dr, dr)
    bin_id = np.digitize(radius.ravel(), edges) - 1
    valid = (bin_id >= 0) & (bin_id < len(edges) - 1)
    counts = np.bincount(bin_id[valid], minlength=len(edges) - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shock, peak = [], []
    for frame in rho:
        vals = frame.ravel()
        sums = np.bincount(bin_id[valid], weights=vals[valid], minlength=len(edges) - 1)
        profile = sums / np.maximum(counts, 1)
        positive = np.isfinite(profile) & (profile > 0)
        log_profile = np.full_like(profile, np.nan)
        log_profile[positive] = np.log(profile[positive])
        gradient = np.gradient(log_profile, centers)
        candidates = np.isfinite(gradient) & (centers >= radius_floor_pc)
        shock.append(centers[np.nanargmax(np.where(candidates, gradient, np.nan))])
        peak.append(centers[np.nanargmax(np.where(candidates, profile, np.nan))])
    return {"label": label, "time": times * time_unit_myr * 1000, "shock": np.array(shock), "peak": np.array(peak)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--radius-floor-pc", type=float, default=3.0)
    args = parser.parse_args()
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    runs = []
    for case in manifest["runs"]:
        if not case["cooling"]:
            continue
        if case["status"] != "complete":
            raise ValueError(f"Lauf {case['id']} ist nicht complete.")
        density = float(case["hydrogen_number_density_cm3"])
        cooling = bool(case["cooling"])
        label = f"nH={density:g} cm⁻³, {'Cooling' if cooling else 'adiabatisch'}"
        runs.append(load_run(args.data_dir / case["output"], label, density, cooling, args.radius_floor_pc))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("tab10").colors
    lines = []
    if not runs:
        raise ValueError("Das Manifest enthält keine Läufe mit Cooling.")
    shell_markers = []
    for i, run in enumerate(runs):
        line, = ax.plot([], [], color=colors[i], lw=2, label=run["label"])
        if "peak" in run:
            ax.plot(run["time"], run["peak"], color=colors[i], ls=":", alpha=0.55)
        marker, = ax.plot([], [], "o", color=colors[i], ms=5)
        shell_markers.append(marker)
        lines.append(line)
    max_time = max(run["time"][-1] for run in runs)
    analytic_lines = []
    beta = sedov_energy_constant(gamma=5.0 / 3.0)
    energy_erg = float(manifest.get("explosion_energy_erg", 1.0e51))
    densities = sorted({float(case["hydrogen_number_density_cm3"])
                        for case in manifest["runs"] if case["cooling"]})
    for i, density in enumerate(densities):
        rho0 = 1.4 * HYDROGEN_MASS_G * density
        t_kyr = np.linspace(0.0, max_time, 240)
        t_seconds = t_kyr * 1.0e3 * 365.25 * 24.0 * 3600.0
        radius_pc = beta * (energy_erg * t_seconds**2 / rho0) ** 0.2 / PARSEC_CM
        analytic, = ax.plot(t_kyr, radius_pc, color=colors[i], ls="--", lw=1.5,
                            label=f"Sedov–Taylor nH={density:g} cm⁻³ (adiabatisch)")
        analytic_lines.append(analytic)
    legacy = all("peak" in run for run in runs)
    max_time = max(run["time"][-1] for run in runs)
    radii = np.concatenate([run["shock"] for run in runs])
    finite_radii = radii[np.isfinite(radii)]
    if not finite_radii.size:
        raise ValueError("In den gespeicherten Zuständen wurde keine Schockfront erkannt.")
    max_radius = max(50.0, 1.05 * finite_radii.max()) if legacy else 1.05 * finite_radii.max()
    title = ("Schockradius aus zentralen z-Schnitten (gepunktet: Dichtepeak)" if legacy
             else "Schockradius aus 3D-Profilen (Punkt: Schalenbildung)")
    ax.set(xlim=(0, max_time), ylim=(0, max_radius),
           xlabel="Zeit seit Explosion (kyr)", ylabel="Schockradius (pc)",
           title=title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    stamp = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top")
    frame_times = np.linspace(0, max_time, max(len(run["time"]) for run in runs))

    def update(time):
        for line, marker, run in zip(lines, shell_markers, runs, strict=True):
            end = np.searchsorted(run["time"], time, side="right")
            line.set_data(run["time"][:end], run["shock"][:end])
            shell = run.get("shell")
            if shell and shell["time_kyr"] <= time:
                marker.set_data([shell["time_kyr"]], [shell["radius_pc"]])
            else:
                marker.set_data([], [])
        stamp.set_text(f"t = {time:.1f} kyr")
        return [*lines, *shell_markers, stamp]

    animation = FuncAnimation(fig, update, frames=frame_times, interval=100, blit=False)
    base = args.output or args.data_dir / (DEFAULT_FILENAME if legacy else "sedov_shock_radii_scaled.gif")
    base.parent.mkdir(parents=True, exist_ok=True)
    output = base
    index = 1
    while output.exists():
        output = base.with_name(f"{base.stem}_{index}{base.suffix}")
        index += 1
    animation.save(output, writer=PillowWriter(fps=10))
    plt.close(fig)
    print(f"Gespeichert: {output}")


if __name__ == "__main__":
    main()
