"""Kühlfunktion (Schure et al. 2009, CIE), wie sie der Originalcode des Mach-Sweeps verwendet.

Die Tabelle wird direkt aus ``.venv/mach-sweep-original/.../_cooling_tables.py``
gelesen (Funktion ``schure_cooling``). astronomix setzt sie so ein:

    dT/dt = −(γ−1) ρ μ/(μ_e μ_H) Λ(T)   ⇔   Kühlrate pro Volumen = n_e n_H Λ(T),
    n_e = ρ/(μ_e m_p), n_H = ρ/(μ_H m_p), T = μ m_p P/(k_B ρ),

mit X = 0,76, Z = 0,02 (Standard in ``CoolingParams``) → μ = 0,590, μ_e = 1,136,
μ_H = 1,316; unterhalb der Tabelle (T < 10^3,8 K) und am Floor (10⁴ K) keine Kühlung.
Die Dichte wird wie in unserer Skalierung über ρ = 1,4 m_H n_H aus n_H bestimmt.

Abbildung (drei Felder):
1. Λ(T) [erg cm³ s⁻¹] mit Floor (10⁴ K) und Heißgasgrenze (2·10⁴ K).
2. Kühlrate pro Volumen n_e n_H Λ(T) für die sieben Dichten.
3. Kühlzeit t_cool = (3/2) n k_B T / (n_e n_H Λ) für die sieben Dichten; Punkte:
   frisch geschocktes Gas zur Schalenbildung (T_s = 3/16 μ m_H v_s², v_s = 0,4 R_sf/t_sf,
   Dichte 4 n_H; Werte aus den 256³-Läufen), Striche: t_sf.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
TABLE_SOURCE = (HERE.parent / ".venv/mach-sweep-original/astronomix-fd-riemann/astronomix/_modules/_cooling"
                / "_cooling_tables.py")
K_B = 1.380649e-16
M_P = 1.67262192e-24
M_H = 1.6735575e-24
KYR = 3.15576e10
PC = 3.0856775814913673e18
X, Z = 0.76, 0.02
MU = 1.0 / (2 * X + 3 * (1 - X - Z) / 4 + Z / 2)
MU_E = 2.0 / (1 + X)
MU_H = 1.0 / X
DENSITIES = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]


def schure_table() -> tuple[np.ndarray, np.ndarray]:
    """log10 T [K] und log10 Λ [erg cm³ s⁻¹] aus der Funktion ``schure_cooling`` lesen."""
    text = TABLE_SOURCE.read_text(encoding="utf-8")
    body = text[text.index("def schure_cooling"):]
    body = body[:body.index("\ndef ", 1)]
    arrays = {}
    for name in ("log10_T", "log10_Lambda"):
        match = re.search(rf"{name} = np\.array\((\[.*?\])\)", body, re.S)
        arrays[name] = np.array(ast.literal_eval(match.group(1)), dtype=float)
    return arrays["log10_T"], arrays["log10_Lambda"]


def number_densities(n_h_phys: float):
    rho = 1.4 * M_H * n_h_phys
    return rho / (MU * M_P), rho / (MU_E * M_P), rho / (MU_H * M_P)  # n_gesamt, n_e, n_H (Code)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--t-range", type=float, nargs=2, default=(1e2, 1e12),
                        help="Temperaturbereich der x-Achse in K (außerhalb der Tabelle: keine Kühlung im Code).")
    parser.add_argument("--output-prefix", type=Path,
                        default=HERE / "grid_convergence_20261209" / "cooling_function")
    args = parser.parse_args(argv)
    log_t, log_l = schure_table()
    T, Lam = 10**log_t, 10**log_l
    shock = json.loads((HERE / "grid_convergence_20261209" / "grid_convergence_summary.json").read_text())
    sf = shock["shell_formation"]["256"]

    col = dict(zip(DENSITIES, plt.cm.viridis(np.linspace(0, 0.92, len(DENSITIES)))))
    fmt = FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$" if int(round(np.log10(v))) % 2 == 0 else "")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))

    ax = axes[0]
    ax.loglog(T, Lam, "k-", lw=2)
    i = int(np.argmax(Lam))
    ax.plot(T[i], Lam[i], "o", color="C3")
    ax.annotate(f"Maximum: {T[i]:.2g} K", (T[i], Lam[i]), xytext=(8, 4), textcoords="offset points", color="C3")
    ax.axvline(1e4, color="0.4", ls=":", lw=1.2, label="Floor 10⁴ K (keine Kühlung darunter)")
    ax.axvline(2e4, color="C1", ls="--", lw=1.2, label="Heißgasgrenze 2·10⁴ K")
    ax.axvspan(1e5, 1e6, color="C3", alpha=0.08, label="10⁵–10⁶ K: stärkste Kühlung")
    ax.set_ylabel(r"$\Lambda(T)$ [erg cm$^3$ s$^{-1}$]")
    ax.set_title("Kühlfunktion Schure et al. (2009), CIE")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    for n in DENSITIES:
        _, ne, nh = number_densities(n)
        ax.loglog(T, ne * nh * Lam, color=col[n], lw=1.6, label=f"{n:g} cm⁻³")
    ax.set_ylabel(r"Kühlrate $n_e n_H \Lambda$ [erg cm$^{-3}$ s$^{-1}$]")
    ax.set_title("Kühlrate pro Volumen (∝ n²)")
    ax.legend(fontsize=8, title="n_H", loc="lower right")

    ax = axes[2]
    table = []
    for n in DENSITIES:
        ntot, ne, nh = number_densities(n)
        ax.loglog(T, 1.5 * ntot * K_B * T / (ne * nh * Lam) / KYR, color=col[n], lw=1.6, label=f"{n:g} cm⁻³")
        s = sf[str(n)]
        vs = 0.4 * s["r_sf_pc"] * PC / (s["t_sf_kyr"] * KYR)
        Ts = 3 / 16 * MU * M_P * vs**2 / K_B
        ntot4, ne4, nh4 = number_densities(4 * n)
        tcool = 1.5 * ntot4 * K_B * Ts / (ne4 * nh4 * np.interp(np.log10(Ts), log_t, Lam)) / KYR
        ax.plot(Ts, tcool, "o", color=col[n], mec="k", ms=8, zorder=4)
        ax.hlines(s["t_sf_kyr"], Ts / 1.6, Ts * 1.6, color=col[n], lw=2.5, zorder=3)
        table.append({"n_H": n, "T_s_K": Ts, "t_cool_post_shock_kyr": tcool, "t_sf_kyr": s["t_sf_kyr"]})
    ax.plot([], [], "o", color="0.6", mec="k", label="Schockgas bei t_sf (T_s, 4 n_H)")
    ax.plot([], [], "-", color="0.6", lw=2.5, label="t_sf (256³)")
    ax.set_ylabel(r"Kühlzeit $t_\mathrm{cool}$ [kyr]")
    ax.set_title("Kühlzeit (Umgebungsdichte; Punkte: Schockgas)")
    ax.legend(fontsize=7, ncol=2, loc="upper left")

    for ax in axes:
        ax.set_xlim(*args.t_range)
        # Außerhalb der Tabelle liefert astronomix Λ = 0 (``_evaluate_piecewise_power_law``).
        for lo, hi in ((args.t_range[0], T[0]), (T[-1], args.t_range[1])):
            if hi > lo:
                ax.axvspan(lo, hi, color="0.85", zorder=0)
                ax.text(np.sqrt(lo * hi), 0.5, "Λ = 0\n(außerhalb der\nTabelle: keine\nKühlung im Code)",
                        transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=8, color="0.3")
        ax.set_xlabel("Temperatur T [K]")
        ax.grid(True, which="both", alpha=0.25)
        ax.xaxis.set_major_formatter(fmt)
    fig.suptitle(f"Kühlung im Originalcode: Rate = n_e n_H Λ(T), X = {X}, Z = {Z} (μ = {MU:.3f}, μ_e = {MU_E:.3f}, "
                 f"μ_H = {MU_H:.3f}), ρ = 1,4 m_H n_H")
    fig.tight_layout()
    files = []
    for ext in ("png", "pdf"):
        path = args.output_prefix.with_name(f"{args.output_prefix.name}.{ext}")
        fig.savefig(path, dpi=150)
        files.append(str(path))
    out = args.output_prefix.with_name(args.output_prefix.name + ".json")
    out.write_text(json.dumps({"mu": MU, "mu_e": MU_E, "mu_H": MU_H, "peak_T_K": float(T[i]),
                               "peak_Lambda": float(Lam[i]), "post_shock_at_tsf": table}, indent=2) + "\n")
    files.append(str(out))
    for row in table:
        print(f"n_H={row['n_H']:5g}: T_s={row['T_s_K']:.2e} K, t_cool(Schockgas)={row['t_cool_post_shock_kyr']:.3g} kyr, "
              f"t_sf={row['t_sf_kyr']:.3g} kyr")
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
