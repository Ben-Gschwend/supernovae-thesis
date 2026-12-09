"""Schockradien als Punkte je Snapshot darstellen und ein gebrochenes Potenzgesetz anpassen.

Ergänzt ``plot_homogeneous_shock_radii`` (das unverändert bleibt): Statt einer
Linie wird jeder gespeicherte Zeitpunkt als Punkt gezeigt; dazu kommt je Dichte
ein Fit des geglättet gebrochenen Potenzgesetzes

    R(t) = A (t/t_b)^a1 [1 + (t/t_b)^s]^((a2 - a1)/s),

mit früher Steigung ``a1`` (Sedov–Taylor: 0,4), später Steigung ``a2``
(pressure-driven snowplow: 2/7) und Knickzeit ``t_b``. Die Glättung ``s`` ist
fest. Gefittet wird in log R. Die gespeicherten Radien sind ganzzahlige
Vielfache der Zellbreite; als Unsicherheit dient die Standardabweichung der
Rundung, Δx/√12. Punkte mit R < ``--min-radius-cells`` Zellen (Einbringungsbereich)
werden nicht gefittet, aber angezeigt.

Nur Fälle mit Status ``complete`` und Cooling werden verwendet; andere werden
mit Hinweis übersprungen. Es werden nur vorhandene NPZ-Dateien gelesen (CPU).

Mehrere ``--data-dir`` sind möglich: Ein später genannter Ordner ersetzt Fälle
gleicher Dichte aus früher genannten (z. B. Wiederholungsläufe mit anderer
Einbringung). Die Herkunft jedes Falls steht in der Parameterdatei.

Mit ``--cut-at-boundary-contact`` werden alle Snapshots ab dem ersten Zeitpunkt
verworfen, an dem ``max_relative_boundary_pressure_change`` die Toleranz
(Standard 1 %) überschreitet (erster Randkontakt). Sie gehen weder in den Fit
noch in den Plot ein; der Kontaktzeitpunkt wird je Dichte gespeichert und im
Plot markiert.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import curve_fit

from .physikalische_einheiten import HYDROGEN_MASS_G, PARSEC_CM
from .sedov_analytic import sedov_energy_constant


def broken_power_law(t, amplitude, t_break, slope_early, slope_late, smoothness):
    x = t / t_break
    return amplitude * x**slope_early * (1.0 + x**smoothness) ** ((slope_late - slope_early) / smoothness)


def _free_path(path: Path) -> Path:
    output, index = path, 1
    while output.exists():
        output = path.with_name(f"{path.stem}_{index}{path.suffix}")
        index += 1
    return output


def fit_run(time, radius, dx, t_guess, min_radius_cells, smoothness):
    use = np.isfinite(radius) & (time > 0) & (radius >= min_radius_cells * dx)
    t, r = time[use], radius[use]
    sigma_log = (dx / np.sqrt(12.0)) / r

    def model(log_t, log_a, log_tb, a1, a2):
        return np.log(broken_power_law(np.exp(log_t), np.exp(log_a), np.exp(log_tb), a1, a2, smoothness))

    guess_tb = t_guess if np.isfinite(t_guess) else np.median(t)
    guess_a = np.interp(guess_tb, t, r)
    p0 = [np.log(guess_a), np.log(guess_tb), 0.4, 0.29]
    bounds = ([-np.inf, np.log(t.min()), 0.0, 0.0], [np.inf, np.log(t.max()), 1.0, 1.0])
    popt, pcov = curve_fit(model, np.log(t), np.log(r), p0=p0, sigma=sigma_log,
                           absolute_sigma=True, bounds=bounds, maxfev=20000)
    perr = np.sqrt(np.diag(pcov))
    residual = (np.log(r) - model(np.log(t), *popt)) / sigma_log
    amplitude, t_break = np.exp(popt[0]), np.exp(popt[1])
    return {
        "amplitude_pc": float(amplitude), "amplitude_err_pc": float(amplitude * perr[0]),
        "t_break_kyr": float(t_break), "t_break_err_kyr": float(t_break * perr[1]),
        "slope_early": float(popt[2]), "slope_early_err": float(perr[2]),
        "slope_late": float(popt[3]), "slope_late_err": float(perr[3]),
        "smoothness_fixed": smoothness,
        "num_points_fitted": int(use.sum()), "num_points_total": int(np.isfinite(radius).sum()),
        "min_radius_cells": min_radius_cells, "sigma_model": "dx/sqrt(12) in R, gefittet in log R",
        "reduced_chi2": float(np.sum(residual**2) / max(use.sum() - 4, 1)),
        "fit_time_range_kyr": [float(t.min()), float(t.max())],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True,
                        help="Batchordner; spätere ersetzen Fälle gleicher Dichte aus früheren.")
    parser.add_argument("--output", type=Path,
                        help="GIF-Pfad (Standard: <letzter data-dir>/sedov_shock_radii_points_fit.gif).")
    parser.add_argument("--min-radius-cells", type=float, default=6.0)
    parser.add_argument("--smoothness", type=float, default=5.0)
    parser.add_argument("--cut-at-boundary-contact", action="store_true",
                        help="Snapshots ab dem ersten Randkontakt weder fitten noch zeigen.")
    parser.add_argument("--boundary-tolerance", type=float, default=0.01,
                        help="Schwelle für die relative Druckänderung an der Boxfläche (Standard: %(default)s).")
    parser.add_argument("--extrapolate-to-kyr", type=float,
                        help="Fitkurven über das Datenende hinaus bis zu dieser Zeit verlängern.")
    parser.add_argument("--extrapolation-linestyle", default="-",
                        help="Linienstil der Extrapolation, z. B. '-' (Standard, durchgezogen) oder ':'.")
    parser.add_argument("--final-pdf-only", action="store_true",
                        help="Nur das letzte Bild der Animation als PDF und PNG speichern (kein GIF/JSON).")
    args = parser.parse_args()

    selected = {}
    energies = set()
    for data_dir in args.data_dir:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        energies.add(float(manifest.get("explosion_energy_erg", 1.0e51)))
        for case in manifest["runs"]:
            if not case["cooling"]:
                continue
            if case["status"] != "complete":
                print(f"Überspringe {data_dir.name}/{case['id']} (Status {case['status']}).")
                continue
            density = float(case["hydrogen_number_density_cm3"])
            if density in selected:
                print(f"n_H={density:g}: {selected[density][0].name} ersetzt durch {data_dir.name}.")
            selected[density] = (data_dir, case)
    if len(energies) != 1:
        raise ValueError(f"Unterschiedliche Explosionsenergien in den Manifesten: {energies}")
    energy_erg = energies.pop()
    runs = []
    for density in sorted(selected):
        data_dir, case = selected[density]
        with np.load(data_dir / case["output"], allow_pickle=False) as data:
            time, radius = np.asarray(data["time_kyr"], float), np.asarray(data["shock_radius_pc"], float)
            boundary_change = (np.asarray(data["max_relative_boundary_pressure_change"], float)
                               if "max_relative_boundary_pressure_change" in data.files else None)
        contact = {"boundary_cut_applied": bool(args.cut_at_boundary_contact),
                   "boundary_tolerance": args.boundary_tolerance,
                   "boundary_contact_time_kyr": None, "boundary_contact_snapshot_index": None,
                   "num_snapshots_removed_after_contact": 0}
        if boundary_change is None:
            contact["boundary_contact_status"] = "keine Randdiagnose in der NPZ-Datei"
            if args.cut_at_boundary_contact:
                raise ValueError(f"{data_dir.name}/{case['output']}: Randdiagnose fehlt, Schnitt unmöglich.")
        else:
            above = np.flatnonzero(boundary_change > args.boundary_tolerance)
            if above.size:
                first = int(above[0])
                contact.update(boundary_contact_status="Kontakt",
                               boundary_contact_time_kyr=float(time[first]),
                               boundary_contact_snapshot_index=first)
                if args.cut_at_boundary_contact:
                    contact["num_snapshots_removed_after_contact"] = int(time.size - first)
                    time, radius = time[:first], radius[:first]
                    print(f"n_H={density:g}: Randkontakt bei {time[-1] if time.size else 0:.4g}–"
                          f"{contact['boundary_contact_time_kyr']:.4g} kyr; "
                          f"{contact['num_snapshots_removed_after_contact']} Snapshots verworfen.")
            else:
                contact["boundary_contact_status"] = "kein Kontakt"
        shell = case.get("shell_formation") or {}
        shell = shell if shell.get("status") == "measured" else None
        dx = float(case["cell_width_pc"])
        fit = fit_run(time, radius, dx, shell["time_kyr"] if shell else np.nan,
                      args.min_radius_cells, args.smoothness)
        fit.update({"id": case["id"], "source_dir": str(data_dir), "hydrogen_number_density_cm3": density,
                    "cell_width_pc": dx, "explosion_radius_pc": case.get("explosion_radius_pc"),
                    "explosion_radius_cells": case["explosion_radius_pc"] / dx if "explosion_radius_pc" in case else None,
                    "shell_formation_time_kyr": shell["time_kyr"] if shell else None,
                    "shell_formation_radius_pc": shell["radius_pc"] if shell else None, **contact})
        runs.append({"density": density, "time": time, "radius": radius, "shell": shell, "fit": fit,
                     "label": f"nH={density:g} cm⁻³, Cooling"})
    if not runs:
        raise ValueError("Keine abgeschlossenen Läufe mit Cooling gefunden.")

    base = args.output or args.data_dir[-1] / "sedov_shock_radii_points_fit.gif"
    gif = _free_path(base)
    png = _free_path(gif.with_suffix(".png"))
    # Im PDF-only-Modus wird kein GIF geschrieben; Name daher vom Basisnamen ableiten.
    pdf = _free_path((base if args.final_pdf_only else gif).with_suffix(".pdf"))
    table = _free_path(gif.with_name(gif.stem + "_parameters.json"))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.get_cmap("tab10").colors
    max_time = max(run["time"][-1] for run in runs)
    contact_times = [run["fit"]["boundary_contact_time_kyr"] for run in runs
                     if run["fit"]["boundary_contact_time_kyr"] is not None]
    if contact_times:
        # Etwas Rand, damit die Kontaktlinie nicht auf der Achsenkante liegt.
        max_time = 1.04 * max([max_time, *contact_times])
    if args.extrapolate_to_kyr:
        if args.extrapolate_to_kyr <= max_time:
            raise ValueError("--extrapolate-to-kyr muss nach dem letzten Datenpunkt liegen.")
        max_time = args.extrapolate_to_kyr
    beta = sedov_energy_constant(gamma=5.0 / 3.0)
    points, fits, extrapolations, markers, contact_lines = [], [], [], [], []
    for i, run in enumerate(runs):
        points.append(ax.plot([], [], "o", color=colors[i], ms=3, label=run["label"])[0])
        fits.append(ax.plot([], [], "-", color=colors[i], lw=1.5)[0])
        extrapolations.append(ax.plot([], [], ls=args.extrapolation_linestyle, color=colors[i], lw=1.5)[0])
        contact_lines.append(ax.axvline(np.nan, color=colors[i], ls="-.", lw=1.0, alpha=0.8))
        markers.append(ax.plot([], [], "D", color=colors[i], mec="k", ms=6)[0])
        rho0 = 1.4 * HYDROGEN_MASS_G * run["density"]
        t_kyr = np.linspace(0.0, max_time, 240)
        t_s = t_kyr * 1.0e3 * 365.25 * 24.0 * 3600.0
        ax.plot(t_kyr, beta * (energy_erg * t_s**2 / rho0) ** 0.2 / PARSEC_CM, color=colors[i], ls="--",
                lw=1.0, alpha=0.6, label=f"Sedov–Taylor nH={run['density']:g} cm⁻³ (adiabatisch)")
    ax.plot([], [], "k-", lw=1.5, label=(
        "Fit: $R(t) = A\\,(t/t_b)^{a_1}\\,[1 + (t/t_b)^{s}]^{(a_2 - a_1)/s}$, "
        f"$s = {args.smoothness:g}$"))
    if args.extrapolate_to_kyr and args.extrapolation_linestyle != "-":
        ax.plot([], [], ls=args.extrapolation_linestyle, color="k", lw=1.5, label="Fit extrapoliert (ohne Daten)")
    ax.plot([], [], "kD", ms=6, label="gemessene Schalenbildung")
    if any(run["fit"]["boundary_contact_time_kyr"] is not None for run in runs):
        ax.plot([], [], "k-.", lw=1.0, label=f"erster Randkontakt (Δp/p > {args.boundary_tolerance:.0%})")

    def fit_curve(run, t):
        f = run["fit"]
        return broken_power_law(t, f["amplitude_pc"], f["t_break_kyr"], f["slope_early"], f["slope_late"],
                                f["smoothness_fixed"])

    radii = np.concatenate([run["radius"] for run in runs])
    top = np.nanmax(radii)
    if args.extrapolate_to_kyr:
        top = max(top, max(fit_curve(run, max_time) for run in runs))
    title = "Schockradius je Snapshot (Punkte) mit Fit"
    if args.extrapolate_to_kyr:
        title += f", extrapoliert bis {max_time:g} kyr (nach dem letzten Punkt ohne Daten)"
    ax.set(xlim=(0, max_time), ylim=(0, 1.05 * top),
           xlabel="Zeit seit Explosion (kyr)", ylabel="Schockradius (pc)", title=title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    stamp = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top")

    def update(now):
        for run, contact_line in zip(runs, contact_lines, strict=True):
            t_contact = run["fit"]["boundary_contact_time_kyr"]
            shown = t_contact is not None and t_contact <= now
            contact_line.set_xdata([t_contact, t_contact] if shown else [np.nan, np.nan])
        for run, pts, line, extra, marker in zip(runs, points, fits, extrapolations, markers, strict=True):
            end = np.searchsorted(run["time"], now, side="right")
            pts.set_data(run["time"][:end], run["radius"][:end])
            f = run["fit"]
            t_curve = np.linspace(f["fit_time_range_kyr"][0], min(now, run["time"][-1]), 200)
            visible = now >= f["fit_time_range_kyr"][0]
            line.set_data(t_curve if visible else [], fit_curve(run, t_curve) if visible else [])
            if args.extrapolate_to_kyr and now > run["time"][-1]:
                t_extra = np.linspace(run["time"][-1], now, 200)
                extra.set_data(t_extra, fit_curve(run, t_extra))
            else:
                extra.set_data([], [])
            shell = run["shell"]
            marker.set_data(*(([shell["time_kyr"]], [shell["radius_pc"]]) if shell and shell["time_kyr"] <= now
                              else ([], [])))
        stamp.set_text(f"t = {now:.1f} kyr")
        return [*points, *fits, *extrapolations, *markers, *contact_lines, stamp]

    if args.final_pdf_only:
        update(max_time)  # entspricht dem letzten GIF-Bild (frames enden bei max_time)
        fig.savefig(pdf)
        final_png = _free_path(base.with_suffix(".png"))
        fig.savefig(final_png, dpi=150)
        plt.close(fig)
        print(f"Gespeichert: {pdf}, {final_png}")
        return
    frames = np.linspace(0, max_time, max(len(run["time"]) for run in runs))
    FuncAnimation(fig, update, frames=frames, interval=100, blit=False).save(gif, writer=PillowWriter(fps=10))
    update(max_time)
    fig.savefig(png, dpi=150)
    fig.savefig(pdf)
    plt.close(fig)

    table.write_text(json.dumps({"data_dirs": [str(d) for d in args.data_dir], "model": "R = A (t/t_b)^a1 [1+(t/t_b)^s]^((a2-a1)/s)",
                                 "fits": [run["fit"] for run in runs]}, indent=2, ensure_ascii=False) + "\n")
    print("n_H | t_b [kyr] | t_sf gemessen [kyr] | a1 | a2 | chi2_red | Punkte")
    for run in runs:
        f = run["fit"]
        print(f"{f['hydrogen_number_density_cm3']:g} | {f['t_break_kyr']:.3g} ± {f['t_break_err_kyr']:.2g} | "
              f"{f['shell_formation_time_kyr']} | {f['slope_early']:.3f} ± {f['slope_early_err']:.3f} | "
              f"{f['slope_late']:.3f} ± {f['slope_late_err']:.3f} | {f['reduced_chi2']:.2f} | "
              f"{f['num_points_fitted']}/{f['num_points_total']}")
    print(f"Gespeichert: {gif}, {png}, {pdf}, {table}")


if __name__ == "__main__":
    main()
