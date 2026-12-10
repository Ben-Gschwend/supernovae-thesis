"""Genauere Analyse der Auflösungsabhängigkeit der Schalenbildungszeit t_sf.

Grundlage sind dieselben Diagnose-NPZ wie in ``plot_grid_convergence.py``
(64³ / 128³ / 256³, L = 4 R_sf, Einbringung in pc konstant). Pro Lauf werden
drei Zeitmarken aus der Heißgasmasse M(T > 2·10⁴ K) bestimmt:

* ``argmax``  – Snapshot mit maximaler Heißgasmasse (bisherige Definition,
  Genauigkeit ± halber Snapshot-Abstand ≈ 1 %).
* ``parabel`` – Scheitel der Parabel durch das Maximum und seine beiden
  Nachbarsnapshots (zwischen den Snapshots aufgelöst; bei asymmetrischem
  Maximum leicht verzerrt).
* ``abfall50`` – Zeitpunkt nach dem Maximum, an dem M auf 50 % des Maximums
  gefallen ist (lineare Interpolation; der Abfall ist steil und daher genau
  messbar, misst aber das Ende statt den Beginn der Schalenbildung).

Zusätzlich das Maximum M_peak selbst (Parabelscheitel).

Für drei Gitter mit Verfeinerungsfaktor r = 2 wird die beobachtete
Konvergenzordnung p = ln[(f₆₄ − f₁₂₈)/(f₁₂₈ − f₂₅₆)] / ln 2 bestimmt und, falls
die Änderungen gleichsinnig sind (monotone Konvergenz), Richardson-extrapoliert:
f_∞ = f₂₅₆ + (f₂₅₆ − f₁₂₈)/(2^p − 1). Als zweite, robustere Schätzung wird
erste Ordnung (p = 1, typisch für schockerfassende Verfahren) angenommen.
Beides sind Schätzungen aus nur drei Gittern.

Ausgabe: ``<prefix>_tsf_vs_dx.{png,pdf}``, ``<prefix>_markers.{png,pdf}`` und
``<prefix>.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .plot_grid_convergence import COLORS, DENSITIES, HERE, MARKERS, RESOLUTIONS, load_runs

MARKER_NAMES = ("argmax", "parabel", "abfall50")
LABELS = {"argmax": "Maximum (Snapshot)", "parabel": "Maximum (Parabel)", "abfall50": "50 %-Abfall"}
DENS_COLORS = dict(zip(DENSITIES, plt.cm.viridis(np.linspace(0, 0.92, len(DENSITIES)))))


def time_markers(t: np.ndarray, m: np.ndarray) -> dict:
    i = int(np.argmax(m))
    if i == 0 or i == len(m) - 1:
        raise ValueError("Maximum der Heißgasmasse liegt am Rand der Zeitreihe.")
    t3, m3 = t[i - 1:i + 2], m[i - 1:i + 2]
    a, b, c = np.polyfit(t3, m3, 2)
    t_par = -b / (2 * a) if a < 0 else t[i]
    t_par = float(np.clip(t_par, t3[0], t3[-1]))
    m_par = float(np.polyval([a, b, c], t_par))
    after = np.arange(i, len(m))
    below = after[m[after] <= 0.5 * m[i]]
    if len(below) == 0:
        t_half = np.nan
    else:
        j = below[0]
        t_half = float(np.interp(0.5 * m[i], [m[j], m[j - 1]], [t[j], t[j - 1]]))
    return {"argmax": float(t[i]), "parabel": t_par, "abfall50": t_half,
            "m_peak": m_par, "dt_snapshot": float(np.median(np.diff(t)))}


def richardson(f64: float, f128: float, f256: float) -> dict:
    d1, d2 = f128 - f64, f256 - f128
    out = {"change_64_128": d1 / f64, "change_128_256": d2 / f128,
           "f_inf_p1": f256 + d2, "order_p": None, "f_inf_rich": None, "monotone": bool(d1 * d2 > 0)}
    if d1 * d2 > 0 and abs(d2) > 0:
        p = float(np.log(d1 / d2) / np.log(2.0))
        out["order_p"] = p
        if p > 0.05:
            out["f_inf_rich"] = f256 + d2 / (2.0**p - 1.0)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--output-prefix", type=Path,
                        default=HERE / "grid_convergence_20261209" / "tsf_convergence")
    args = parser.parse_args(argv)
    runs = load_runs(args.base)

    res_list = list(RESOLUTIONS)
    marks = {n: {res: time_markers(runs[res][n]["time_kyr"], runs[res][n]["hot_mass_msun"])
                 for res in res_list} for n in DENSITIES}
    analysis = {}
    for n in DENSITIES:
        analysis[n] = {}
        for key in MARKER_NAMES + ("m_peak",):
            vals = [marks[n][res][key] for res in res_list]
            analysis[n][key] = {"values": dict(zip(map(str, res_list), vals)), **richardson(*vals)}

    # Plot 1: t_sf / t_sf,256 gegen Δx / R_sf, ein Feld je Definition, plus M_peak.
    cells_per_rsf = np.array([res / 4 for res in res_list])  # L = 4 R_sf
    x = 1.0 / cells_per_rsf
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    for ax, key in zip(axes, MARKER_NAMES + ("m_peak",)):
        for n in DENSITIES:
            vals = np.array([marks[n][res][key] for res in res_list])
            ref = vals[-1]
            col = DENS_COLORS[n]
            ax.plot(x, vals / ref, "o-", color=col, label=f"{n:g} cm⁻³")
            r = analysis[n][key]
            ax.plot([0, x[-1]], [r["f_inf_p1"] / ref, 1.0], ":", color=col, lw=1)
        if key != "m_peak":
            err = np.median([marks[n][res_list[-1]]["dt_snapshot"] / marks[n][res_list[-1]][key]
                             for n in DENSITIES]) / 2
            ax.axhspan(1 - err, 1 + err, color="0.85", zorder=0, label="± halber Snapshot-Abstand")
        ax.set_xlim(0, x[0] * 1.08)
        ax.set_xticks([0] + list(x))
        ax.set_xticklabels(["0"] + [f"1/{int(c)}\n({res}³)" for c, res in zip(cells_per_rsf, res_list)])
        ax.set_xlabel(r"$\Delta x / R_\mathrm{sf}$")
        ax.grid(True, alpha=0.3)
        ax.set_title(LABELS.get(key, "maximale Heißgasmasse"))
        ax.set_ylabel("Wert / Wert bei 256³")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle("Auflösungsabhängigkeit der Schalenbildung (gepunktet: lineare Extrapolation Δx → 0, Ordnung 1)")
    fig.tight_layout()
    files = []
    for ext in ("png", "pdf"):
        path = args.output_prefix.with_name(f"{args.output_prefix.name}_tsf_vs_dx.{ext}")
        fig.savefig(path, dpi=150)
        files.append(str(path))
    plt.close(fig)

    # Plot 2: Verhältnis 256/128 und 128/64 je Definition gegen n_H.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    styles = {"argmax": ("o", "-"), "parabel": ("s", "--"), "abfall50": ("^", ":"), "m_peak": ("D", "-.")}
    for ax, (k, title) in zip(axes, (("change_64_128", "64³ → 128³"), ("change_128_256", "128³ → 256³"))):
        for key in MARKER_NAMES + ("m_peak",):
            mk, ls = styles[key]
            ax.plot(DENSITIES, [100 * analysis[n][key][k] for n in DENSITIES], ls, marker=mk,
                    label=LABELS.get(key, "M_peak"))
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(r"$n_\mathrm{H}$ [cm$^{-3}$]")
        ax.set_ylabel("relative Änderung [%]")
        ax.set_title(f"Änderung {title}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = args.output_prefix.with_name(f"{args.output_prefix.name}_markers.{ext}")
        fig.savefig(path, dpi=150)
        files.append(str(path))
    plt.close(fig)

    out = args.output_prefix.with_name(args.output_prefix.name + ".json")
    out.write_text(json.dumps({"markers": {str(n): {str(r): v for r, v in d.items()} for n, d in marks.items()},
                               "analysis": {str(n): v for n, v in analysis.items()},
                               "note": "Richardson aus drei Gittern (r=2); f_inf_p1 = lineare Extrapolation (p=1)."},
                              indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files.append(str(out))

    print("n_H | Def. | 64 / 128 / 256 [kyr] | Δ64→128 | Δ128→256 | p | f_inf(Rich) | f_inf(p=1)")
    for n in DENSITIES:
        for key in MARKER_NAMES + ("m_peak",):
            a = analysis[n][key]
            v = list(a["values"].values())
            p = f"{a['order_p']:.2f}" if a["order_p"] is not None else "–"
            fr = f"{a['f_inf_rich']:.4g}" if a["f_inf_rich"] is not None else "–"
            print(f"{n:5g} | {key:8s} | {v[0]:.4g} / {v[1]:.4g} / {v[2]:.4g} | {100*a['change_64_128']:+5.1f} % | "
                  f"{100*a['change_128_256']:+5.1f} % | {p} | {fr} | {a['f_inf_p1']:.4g}")
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
