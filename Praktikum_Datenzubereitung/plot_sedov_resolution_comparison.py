"""Radiale Profile zweier Auflösungen gegen die analytische Sedov–Taylor-Lösung.

Nachfolger von ``sedov_1d128_3d128_comparison.gif`` für die homogenen
Schalenbildungsläufe (mit Cooling): je Auflösung eine Zeile mit Dichte,
Radialgeschwindigkeit und Druck. Grau: einzelne Zellen der Mittelebene
(``z_index`` aus den Metadaten; die Diagnose speichert nur diesen Schnitt),
farbig: deren Mittel in radialen Ringen der Breite Δx, grün gestrichelt:
adiabatische Sedov–Taylor-Lösung (``sedov_analytic.sedov_profiles_at_time``,
γ = 5/3, E und ρ₀ = 1,4 m_H n_H aus den Metadaten, Umgebungsdruck aus dem
Anfangszustand). Physikalische Einheiten: pc, n_H [cm⁻³], km/s, P/k_B [K cm⁻³].

Ausgabe: GIF von t = 0 bis ``--end-factor`` · t_sf und PNG beim Snapshot,
der t_sf am nächsten liegt (t_sf der ersten ``--run``-Angabe mit ``--tsf-from``).

Beispiel:
    python -m Praktikum_Datenzubereitung.plot_sedov_resolution_comparison \
        --run 128 Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/nh0p1_schure_supernova.npz \
        --run 256 Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid256/nh0p1/nh0p1_schure_supernova.npz \
        --output-prefix Praktikum_Datenzubereitung/grid_convergence_20261209/sedov_profiles_nh0p1_128_256
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from .physikalische_einheiten import HYDROGEN_MASS_G, PARSEC_CM
from .sedov_analytic import sedov_profiles_at_time

K_B = 1.380649e-16
SECONDS_PER_KYR = 1.0e3 * 365.25 * 24.0 * 3600.0
COLORS = {64: "#1f77b4", 128: "#ff7f0e", 256: "#d62728"}


def _free_path(path: Path) -> Path:
    output, index = path, 1
    while output.exists():
        output = path.with_name(f"{path.stem}_{index}{path.suffix}")
        index += 1
    return output


def load_run(cells: int, path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["metadata_json"]))
    scale = meta["physical_scaling"]
    if meta["num_cells"][0] != cells:
        raise ValueError(f"{path}: {meta['num_cells']} Zellen statt {cells}")
    box = float(scale["box_size_pc"])
    dx = box / cells
    centers = (np.arange(cells) + 0.5) * dx - box / 2
    x, y = np.meshgrid(centers, centers, indexing="ij")
    z = centers[int(meta["z_index"])]
    radius = np.sqrt(x**2 + y**2 + z**2)
    rhat_x, rhat_y = x / radius, y / radius
    n_h = scale["density_unit_g_per_cm3"] / (1.4 * HYDROGEN_MASS_G)
    v_kms = scale["velocity_unit_km_per_s"]
    p_k = scale["pressure_unit_dyn_per_cm2"] / K_B
    vr = (np.asarray(data["velocity_x"]) * rhat_x + np.asarray(data["velocity_y"]) * rhat_y
          + np.asarray(data["velocity_z"]) * z / radius)
    return {
        "cells": cells,
        "path": str(path),
        "time_kyr": np.asarray(data["time_kyr"]),
        "radius_pc": radius.ravel(),
        "density": np.asarray(data["density"]).reshape(len(data["time_kyr"]), -1) * n_h,
        "velocity": vr.reshape(len(data["time_kyr"]), -1) * v_kms,
        "pressure": np.asarray(data["pressure"]).reshape(len(data["time_kyr"]), -1) * p_k,
        "dx_pc": dx,
        "t_sf_kyr": float(meta["shell_formation"]["time_kyr"]),
        "energy_erg": float(meta["injected_energy_erg"]),
        "n_h_ambient": float(scale["hydrogen_number_density_cm3"]),
        "ambient_pressure_k": float(np.median(np.asarray(data["pressure"])[0, :4, :4]) * p_k),
    }


def ring_mean(radius: np.ndarray, values: np.ndarray, dx: float, r_max: float):
    edges = np.arange(0.0, r_max + dx, dx)
    index = np.digitize(radius, edges) - 1
    ok = (index >= 0) & (index < len(edges) - 1)
    sums = np.bincount(index[ok], weights=values[ok], minlength=len(edges) - 1)
    counts = np.bincount(index[ok], minlength=len(edges) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sums / counts
    return 0.5 * (edges[1:] + edges[:-1]), mean


def analytic(run: dict, t_kyr: float, radius_pc: np.ndarray) -> dict | None:
    if t_kyr <= 0:
        return None
    rho0 = 1.4 * HYDROGEN_MASS_G * run["n_h_ambient"]
    sol = sedov_profiles_at_time(radius_pc * PARSEC_CM, t_kyr * SECONDS_PER_KYR,
                                 explosion_energy=run["energy_erg"], ambient_density=rho0,
                                 ambient_pressure=run["ambient_pressure_k"] * K_B)
    return {"density": sol["density"] / (1.4 * HYDROGEN_MASS_G), "velocity": sol["velocity"] / 1e5,
            "pressure": sol["pressure"] / K_B, "shock_radius_pc": sol["shock_radius"] / PARSEC_CM}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs=2, action="append", metavar=("ZELLEN", "NPZ"), required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--end-factor", type=float, default=1.25)
    parser.add_argument("--tsf-from", type=int, help="Auflösung, deren t_sf maßgeblich ist (Standard: höchste).")
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args(argv)

    runs = [load_run(int(c), Path(p)) for c, p in args.run]
    ref = next(r for r in runs if r["cells"] == (args.tsf_from or max(r["cells"] for r in runs)))
    t_sf = ref["t_sf_kyr"]
    times = ref["time_kyr"][ref["time_kyr"] <= args.end_factor * t_sf * (1 + 1e-9)]
    r_end = analytic(ref, times[-1], np.array([0.0]))["shock_radius_pc"]
    r_max = 1.35 * r_end
    r_line = np.linspace(0.0, r_max, 1500)
    frames = []
    for t in times:
        frame = []
        for run in runs:
            i = int(np.argmin(np.abs(run["time_kyr"] - t)))
            frame.append(i)
        frames.append((float(t), frame))

    sel = [run["radius_pc"] <= r_max for run in runs]
    limits = {}
    for name in ("density", "velocity", "pressure"):
        vals = np.concatenate([run[name][i][s] for (t, idx) in frames for run, i, s in zip(runs, idx, sel)])
        if name == "velocity":
            limits[name] = (min(-20.0, np.nanpercentile(vals, 0.1) * 1.1), np.nanmax(vals) * 1.1)
        else:
            positive = vals[vals > 0]
            limits[name] = (positive.min() / 1.5, positive.max() * 1.5)

    spec = (("density", r"$n_\mathrm{H}$ [cm$^{-3}$]", "Dichte", True),
            ("velocity", r"$v_r$ [km/s]", "Radialgeschwindigkeit", False),
            ("pressure", r"$P/k_\mathrm{B}$ [K cm$^{-3}$]", "Druck", True))
    fig, axes = plt.subplots(len(runs), 3, figsize=(16, 4.3 * len(runs)), sharex=True, squeeze=False)
    artists = []
    for row, run in enumerate(runs):
        row_art = {}
        for col, (name, ylabel, title, log) in enumerate(spec):
            ax = axes[row, col]
            sc = ax.scatter([], [], s=1.5, color="0.55", alpha=0.25, linewidths=0, rasterized=True,
                            label="Zellen (Mittelebene)")
            mean, = ax.plot([], [], color=COLORS.get(run["cells"], "C3"), lw=2.0, label=f"{run['cells']}³ Ringmittel")
            ana, = ax.plot([], [], "--", color="green", lw=2.0, label="Sedov–Taylor analytisch")
            shock = ax.axvline(np.nan, color="green", ls=":", lw=1)
            ax.set_xlim(0, r_max)
            ax.set_ylim(*limits[name])
            if log:
                ax.set_yscale("log")
            ax.grid(True, alpha=0.25)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title} – {run['cells']}³ (Δx = {run['dx_pc']:.3g} pc)")
            if row == len(runs) - 1:
                ax.set_xlabel("Radius r [pc]")
            if col == 0:
                ax.legend(fontsize=8, loc="upper left")
            row_art[name] = (sc, mean, ana, shock)
        artists.append(row_art)
    title = fig.suptitle("")

    def draw(k: int):
        t, idx = frames[k]
        for run, i, s, row_art in zip(runs, idx, sel, artists):
            sol = analytic(run, t, r_line)
            for name, (sc, mean, ana, shock) in row_art.items():
                vals = run[name][i]
                sc.set_offsets(np.column_stack([run["radius_pc"][s], vals[s]]))
                rc, m = ring_mean(run["radius_pc"], vals, run["dx_pc"], r_max)
                mean.set_data(rc, m)
                if sol is None:
                    ana.set_data([], [])
                    shock.set_xdata([np.nan])
                else:
                    ana.set_data(r_line, sol[name])
                    shock.set_xdata([sol["shock_radius_pc"]])
        lag = ", ".join(f"{run['cells']}³: t = {run['time_kyr'][i]:.1f} kyr" for run, i in zip(runs, idx))
        title.set_text(f"n_H = {ref['n_h_ambient']:g} cm⁻³ mit Cooling, t = {t:.1f} kyr = {t / t_sf:.2f} t_sf "
                       f"(t_sf = {t_sf:.1f} kyr aus {ref['cells']}³)   [{lag}]")
        return []

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    gif = _free_path(args.output_prefix.with_name(args.output_prefix.name + ".gif"))
    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(gif, writer=PillowWriter(fps=args.fps), dpi=90)
    k_sf = int(np.argmin(np.abs(np.array([f[0] for f in frames]) - t_sf)))
    draw(k_sf)
    # Für das Einzelbild die Achsen an diesen Zeitpunkt anpassen (das GIF nutzt feste Grenzen über alle Bilder).
    t_png, idx_png = frames[k_sf]
    for col, (name, _, _, log) in enumerate(spec):
        sim_vals = [run[name][i][s] for run, i, s in zip(runs, idx_png, sel)]
        # Die analytische Dichte geht im Inneren gegen 0 und würde die Skala dominieren.
        vals = np.concatenate(sim_vals if name == "density" else sim_vals + [analytic(ref, t_png, r_line)[name]])
        if log:
            lo, hi = vals[vals > 0].min() / 1.5, vals.max() * 2.0
        else:
            lo, hi = min(-10.0, vals.min() * 1.1), vals.max() * 1.15
        for row in range(len(runs)):
            axes[row, col].set_ylim(lo, hi)
    png = _free_path(args.output_prefix.with_name(args.output_prefix.name + "_tsf.png"))
    pdf = _free_path(png.with_suffix(".pdf"))
    fig.savefig(png, dpi=150)
    fig.savefig(pdf, dpi=150)
    plt.close(fig)
    print(f"{len(frames)} Bilder, t_end = {times[-1]:.1f} kyr; PNG bei t = {frames[k_sf][0]:.2f} kyr")
    print(f"Gespeichert: {gif}\n{png}\n{pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
