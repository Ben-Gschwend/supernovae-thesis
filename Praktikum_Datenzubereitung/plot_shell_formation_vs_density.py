"""Gemessener Schalenbildungsradius gegen die Wasserstoffdichte (log-log und linear).

Die Schalenbildungszeit wird mitgefittet und in der Parameterdatei gespeichert,
aber nicht geplottet.

Liest die im Manifest gespeicherte Schalenbildungsmessung (Maximum der
Heißgasmasse, T > 2·10⁴ K) aller abgeschlossenen Cooling-Fälle. Mehrere
``--data-dir`` sind möglich; ein später genannter Ordner ersetzt Fälle gleicher
Dichte (wie in ``fit_shock_radii``). Fehlerbalken: Zeit = halber Abstand der
benachbarten Snapshots (``bracket_kyr``), Radius = Δx/2 (Rundung auf Zellkanten).
An beide Größen wird je ein Potenzgesetz ``X = X_1 (n_H / 1 cm⁻³)^b`` in log-log
gefittet. Zum Vergleich: Kim & Ostriker (2015), analytisch Gl. 7–8 und
numerisch (3D, homogen) Gl. 22–23. Nur vorhandene Daten werden gelesen (CPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, NullFormatter

# Kim & Ostriker (2015), arXiv:1410.1537, E_SN = 1e51 erg.
LITERATURE = {
    "analytisch (KO15 Gl. 7–8)": {"time": (44.0, -0.55), "radius": (22.6, -0.42), "ls": "--"},
    "numerisch 3D (KO15 Gl. 22–23)": {"time": (40.0, -0.59), "radius": (22.1, -0.43), "ls": ":"},
}


def _free_path(path: Path) -> Path:
    output, index = path, 1
    while output.exists():
        output = path.with_name(f"{path.stem}_{index}{path.suffix}")
        index += 1
    return output


def power_law_fit(density, value, sigma):
    """Gewichteter Fit von log X = log X_1 + b log n; gibt X_1, b und Fehler zurück."""
    x, y = np.log(density), np.log(value)
    w = 1.0 / (sigma / value) ** 2
    design = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    coef = cov @ design.T @ (w * y)
    chi2 = float(np.sum(w * (y - design @ coef) ** 2))
    dof = max(len(x) - 2, 1)
    # Fehler mit sqrt(chi2_red) skalieren, falls die Streuung größer als die Messfehler ist.
    scale = max(1.0, np.sqrt(chi2 / dof))
    err = np.sqrt(np.diag(cov)) * scale
    return {"prefactor": float(np.exp(coef[0])), "prefactor_err": float(np.exp(coef[0]) * err[0]),
            "exponent": float(coef[1]), "exponent_err": float(err[1]), "reduced_chi2": chi2 / dof}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, help="PDF-Pfad (Standard: <letzter data-dir>/shell_formation_vs_density.pdf).")
    args = parser.parse_args()

    selected = {}
    for data_dir in args.data_dir:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        for case in manifest["runs"]:
            shell = case.get("shell_formation") or {}
            if not case["cooling"] or case["status"] != "complete" or shell.get("status") != "measured":
                print(f"Überspringe {data_dir.name}/{case['id']} (Status {case['status']}, "
                      f"Schalenbildung {shell.get('status')}).")
                continue
            density = float(case["hydrogen_number_density_cm3"])
            if density in selected:
                print(f"n_H={density:g}: {selected[density][0].name} ersetzt durch {data_dir.name}.")
            selected[density] = (data_dir, case)
    if len(selected) < 2:
        raise ValueError("Mindestens zwei gemessene Schalenbildungen nötig.")

    rows = []
    for density in sorted(selected):
        data_dir, case = selected[density]
        shell = case["shell_formation"]
        low, high = shell["bracket_kyr"]
        rows.append({"id": case["id"], "source_dir": str(data_dir), "hydrogen_number_density_cm3": density,
                     "time_kyr": shell["time_kyr"], "time_err_kyr": 0.5 * (high - low) / 2,
                     "radius_pc": shell["radius_pc"], "radius_err_pc": 0.5 * case["cell_width_pc"],
                     "cell_width_pc": case["cell_width_pc"], "hot_mass_msun": shell.get("hot_mass_msun"),
                     "explosion_radius_cells": case.get("injection_cells")})
    density = np.array([r["hydrogen_number_density_cm3"] for r in rows])
    fits = {}
    for key in ("time", "radius"):
        unit = "kyr" if key == "time" else "pc"
        fits[key] = power_law_fit(density, np.array([r[f"{key}_{unit}"] for r in rows]),
                                  np.array([r[f"{key}_err_{unit}"] for r in rows]))

    # Beide Felder zeigen R_sf gegen n_H: links log-log, rechts lineare Achsen.
    # Die Schalenbildungszeit wird weiter gefittet und gespeichert, aber nicht gezeigt.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    radius = np.array([r["radius_pc"] for r in rows])
    radius_err = np.array([r["radius_err_pc"] for r in rows])
    f = fits["radius"]
    for ax, logarithmic in ((axes[0], True), (axes[1], False)):
        n_line = (np.geomspace(density.min() / 1.5, density.max() * 1.5, 300) if logarithmic
                  else np.linspace(0.8 * density.min(), 1.05 * density.max(), 600))
        ax.errorbar(density, radius, yerr=radius_err, fmt="o", color="C0", ms=6, capsize=3,
                    label="Simulation (Heißgasmassen-Maximum)", zorder=3)
        ax.plot(n_line, f["prefactor"] * n_line ** f["exponent"], "-", color="C0",
                label=(f"Fit: $R_{{sf}} = {f['prefactor']:.3g}\\,\\mathrm{{pc}}\\;n^{{{f['exponent']:.3f}"
                       f"\\pm{f['exponent_err']:.3f}}}$"))
        for name, lit in LITERATURE.items():
            prefactor, exponent = lit["radius"]
            ax.plot(n_line, prefactor * n_line ** exponent, lit["ls"], color="0.35",
                    label=f"{name}: ${prefactor:g}\\,\\mathrm{{pc}}\\;n^{{{exponent:g}}}$")
        ax.set(xlabel="Wasserstoffdichte $n_H$ (cm$^{-3}$)", ylabel="Schalenbildungsradius $R_{sf}$ (pc)")
        if logarithmic:
            ax.set(xscale="log", yscale="log", title="doppelt logarithmisch")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            # Zwischenwerte nur bei 2, 3 und 5 beschriften, sonst überlappen sie.
            ax.yaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v)), 6) in (2, 3, 5) else ""))
            ax.tick_params(which="minor", labelsize=7)
        else:
            ax.set(xlim=(-0.02 * density.max(), 1.05 * density.max()), ylim=(0, 1.15 * radius.max()),
                   title="lineare Achsen")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Gemessener Schalenbildungsradius gegen die Dichte (10⁵¹ erg, Schure-CIE-Cooling, 128³, L = 4 R_sf)")
    fig.tight_layout()

    pdf = _free_path(args.output or args.data_dir[-1] / "shell_formation_vs_density.pdf")
    png = _free_path(pdf.with_suffix(".png"))
    table = _free_path(pdf.with_name(pdf.stem + "_parameters.json"))
    fig.savefig(pdf)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    table.write_text(json.dumps({"data_dirs": [str(d) for d in args.data_dir],
                                 "model": "X = X_1 (n_H / 1 cm^-3)^b, gewichteter Fit in log-log",
                                 "fits": fits, "points": rows,
                                 "literature": {k: {"time": v["time"], "radius": v["radius"]}
                                                for k, v in LITERATURE.items()}},
                                indent=2, ensure_ascii=False) + "\n")
    print("n_H | t_sf [kyr] | R_sf [pc]")
    for r in rows:
        print(f"{r['hydrogen_number_density_cm3']:g} | {r['time_kyr']:.4g} ± {r['time_err_kyr']:.2g} | "
              f"{r['radius_pc']:.4g} ± {r['radius_err_pc']:.2g}")
    for key, f in fits.items():
        print(f"Fit {key}: {f['prefactor']:.4g} ± {f['prefactor_err']:.2g} · n^({f['exponent']:.4f} ± "
              f"{f['exponent_err']:.4f}), chi2_red = {f['reduced_chi2']:.2f}")
    print(f"Gespeichert: {pdf}, {png}, {table}")


if __name__ == "__main__":
    main()
