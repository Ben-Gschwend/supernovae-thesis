"""Gemessener Schalenbildungsradius und Sedov–Taylor-Radius bei t_sf gegen die Dichte.

Für jeden abgeschlossenen Cooling-Fall wird die im Manifest gespeicherte
Schalenbildungszeit ``t_sf`` (Maximum der Heißgasmasse, T > 2·10⁴ K) gelesen
und der adiabatische Sedov–Taylor-Radius zu genau diesem Zeitpunkt berechnet:

    R_ST(t_sf) = β (E t_sf² / ρ₀)^(1/5),   ρ₀ = 1,4 m_H n_H,  γ = 5/3.

Beide Größen werden gegen n_H aufgetragen (links log-log, rechts linear):
der gemessene Schockradius bei t_sf (gefüllte Punkte, Fit durchgezogen) und
R_ST(t_sf) (offene Punkte, Fit gestrichelt). An beide wird je ein Potenzgesetz
``R = R_1 (n_H / 1 cm⁻³)^b`` (gewichtet, log-log) gefittet. Fehlerbalken:
gemessen Δx/2 (Rundung auf Zellkanten), Sedov–Taylor ΔR/R = 0,4 Δt/t mit dem
halben Snapshot-Abstand aus ``bracket_kyr``. Mehrere ``--data-dir`` sind möglich; ein später genannter Ordner
ersetzt Fälle gleicher Dichte. Nur vorhandene Daten werden gelesen (CPU).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, FuncFormatter, NullFormatter

from .physikalische_einheiten import HYDROGEN_MASS_G, PARSEC_CM
from .sedov_analytic import sedov_energy_constant

SECONDS_PER_KYR = 1.0e3 * 365.25 * 24.0 * 3600.0


def _free_path(path: Path) -> Path:
    output, index = path, 1
    while output.exists():
        output = path.with_name(f"{path.stem}_{index}{path.suffix}")
        index += 1
    return output


def sedov_radius_pc(time_kyr, density_cm3, energy_erg, beta):
    rho0 = 1.4 * HYDROGEN_MASS_G * density_cm3
    return beta * (energy_erg * (time_kyr * SECONDS_PER_KYR) ** 2 / rho0) ** 0.2 / PARSEC_CM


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

    selected, energies = {}, set()
    for data_dir in args.data_dir:
        manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
        energies.add(float(manifest.get("explosion_energy_erg", 1.0e51)))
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
    if len(energies) != 1:
        raise ValueError(f"Unterschiedliche Explosionsenergien in den Manifesten: {energies}")
    energy_erg = energies.pop()
    beta = sedov_energy_constant(gamma=5.0 / 3.0)

    rows = []
    for density in sorted(selected):
        data_dir, case = selected[density]
        shell = case["shell_formation"]
        low, high = shell["bracket_kyr"]
        time_err = 0.25 * (high - low)  # halber Snapshot-Abstand
        r_st = sedov_radius_pc(shell["time_kyr"], density, energy_erg, beta)
        rows.append({"id": case["id"], "source_dir": str(data_dir), "hydrogen_number_density_cm3": density,
                     "shell_formation_time_kyr": shell["time_kyr"], "shell_formation_time_err_kyr": time_err,
                     "sedov_radius_at_shell_formation_pc": r_st,
                     "sedov_radius_err_pc": 0.4 * r_st * time_err / shell["time_kyr"],
                     "measured_shock_radius_pc": shell["radius_pc"],
                     "measured_shock_radius_err_pc": 0.5 * case["cell_width_pc"],
                     "measured_to_sedov_ratio": shell["radius_pc"] / r_st,
                     "cell_width_pc": case["cell_width_pc"], "explosion_radius_cells": case.get("injection_cells")})
    density = np.array([r["hydrogen_number_density_cm3"] for r in rows])
    series = {
        "measured": {"values": np.array([r["measured_shock_radius_pc"] for r in rows]),
                     "errors": np.array([r["measured_shock_radius_err_pc"] for r in rows]),
                     "label": "gemessene Schalenbildung", "symbol": "R_{sf}",
                     "marker": "o", "color": "C0", "face": "C0", "ls": "-", "lw": 1.8},
        "sedov": {"values": np.array([r["sedov_radius_at_shell_formation_pc"] for r in rows]),
                  "errors": np.array([r["sedov_radius_err_pc"] for r in rows]),
                  "label": "Sedov–Taylor-Radius bei $t_{sf}$", "symbol": "R_{ST}",
                  "marker": "s", "color": "C1", "face": "white", "ls": "--", "lw": 1.8},
    }
    fits = {key: power_law_fit(density, item["values"], item["errors"]) for key, item in series.items()}
    radius_max = max(item["values"].max() for item in series.values())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, logarithmic in ((axes[0], True), (axes[1], False)):
        n_line = (np.geomspace(density.min() / 1.5, density.max() * 1.5, 300) if logarithmic
                  else np.linspace(0.8 * density.min(), 1.05 * density.max(), 600))
        for key, item in series.items():
            fit = fits[key]
            ax.errorbar(density, item["values"], yerr=item["errors"], fmt=item["marker"], color=item["color"],
                        mfc=item["face"], ms=6, capsize=3, label=item["label"], zorder=3)
            ax.plot(n_line, fit["prefactor"] * n_line ** fit["exponent"], item["ls"], color=item["color"], lw=item["lw"],
                    label=(f"Fit: ${item['symbol']} = {fit['prefactor']:.3g}\\,\\mathrm{{pc}}\\;"
                           f"n^{{{fit['exponent']:.3f}\\pm{fit['exponent_err']:.3f}}}$"))
        ax.set(xlabel="Wasserstoffdichte $n_H$ (cm$^{-3}$)", ylabel="Radius bei Schalenbildung (pc)")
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
            ax.set(xlim=(-0.02 * density.max(), 1.05 * density.max()), ylim=(0, 1.15 * radius_max),
                   title="lineare Achsen")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Schalenbildungsradius gegen die Dichte: gemessen und Sedov–Taylor bei $t_{sf}$ "
                 "(10⁵¹ erg, γ = 5/3)")
    fig.tight_layout()

    pdf = _free_path(args.output or args.data_dir[-1] / "shell_formation_vs_density.pdf")
    png = _free_path(pdf.with_suffix(".png"))
    table = _free_path(pdf.with_name(pdf.stem + "_parameters.json"))
    fig.savefig(pdf)
    fig.savefig(png, dpi=150)
    plt.close(fig)
    table.write_text(json.dumps({
        "data_dirs": [str(d) for d in args.data_dir],
        "quantity": "R_ST(t_sf) = beta (E t_sf^2 / rho0)^(1/5), rho0 = 1.4 m_H n_H, gamma = 5/3",
        "sedov_beta": beta, "explosion_energy_erg": energy_erg,
        "model": "R = R_1 (n_H / 1 cm^-3)^b, gewichteter Fit in log-log",
        "fits": fits, "points": rows}, indent=2, ensure_ascii=False) + "\n")
    print("n_H | t_sf [kyr] | R_ST(t_sf) [pc] | gemessen [pc] | gemessen/R_ST")
    for r in rows:
        print(f"{r['hydrogen_number_density_cm3']:g} | {r['shell_formation_time_kyr']:.4g} | "
              f"{r['sedov_radius_at_shell_formation_pc']:.4g} ± {r['sedov_radius_err_pc']:.2g} | "
              f"{r['measured_shock_radius_pc']:.4g} | {r['measured_to_sedov_ratio']:.3f}")
    for key, fit in fits.items():
        print(f"Fit {key}: {fit['prefactor']:.4g} ± {fit['prefactor_err']:.2g} pc · n^({fit['exponent']:.4f} ± "
              f"{fit['exponent_err']:.4f}), chi2_red = {fit['reduced_chi2']:.2f}")
    print(f"Gespeichert: {pdf}, {png}, {table}")


if __name__ == "__main__":
    main()
