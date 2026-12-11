"""Gitterstudie der Schalenbildung: 64³ / 128³ / 256³ in gemeinsamen Plots.

Liest die Diagnose-NPZ (``measure_homogeneous_shell_formation.py``) der drei
Auflösungen und erzeugt:

1. ``<prefix>_tsf_rsf.{png,pdf}``: t_sf und R_sf gegen n_H je Auflösung sowie
   die relative Änderung von t_sf zwischen aufeinanderfolgenden Gittern.
2. ``<prefix>_hot_mass.{png,pdf}``: Heißgasmasse M(T > 2e4 K) gegen t/t_sf(256³),
   ein Feld pro Dichte, alle Auflösungen zusammen.
3. ``<prefix>_radius_vs_sedov.{png,pdf}``: R(t)/R_ST(t) gegen t/t_sf(256³),
   ein Feld pro Dichte, alle Auflösungen zusammen.
4. ``<prefix>_summary.json``: Zahlenwerte aller Plots.

Sedov-Taylor: R_ST = β (E t² / ρ₀)^(1/5), β = 1,15167 (γ = 5/3), ρ₀ = 1,4 m_H n_H.
Radien vor ``--min-radius-cells`` Zellen werden nicht gezeigt (Einbringung).

Beispiel (aus dem Projekt-Hauptverzeichnis):
    python -m Praktikum_Datenzubereitung.plot_grid_convergence \
        --output-prefix Praktikum_Datenzubereitung/grid_convergence_20261209/grid_convergence
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
DENSITIES = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
TAG = {0.1: "nh0p1", 0.5: "nh0p5", 1.0: "nh1", 5.0: "nh5", 10.0: "nh10", 50.0: "nh50", 100.0: "nh100"}
# Spätere Verzeichnisse ersetzen frühere bei gleicher Dichte (128³: 0,1 und 0,5 aus inj4cells).
RESOLUTIONS = {
    64: ["sedov_scaled_shell_formation_20261209_grid64"],
    128: ["sedov_scaled_shell_formation_20261209_2p5x", "sedov_scaled_shell_formation_20261209_2p5x_inj4cells"],
    256: [f"sedov_scaled_shell_formation_20261209_grid256/{TAG[n]}" for n in DENSITIES],
}
COLORS = {64: "#1f77b4", 128: "#ff7f0e", 256: "#2ca02c"}
MARKERS = {64: "s", 128: "o", 256: "^"}
BETA_ST = 1.15167
M_H_G = 1.6735575e-24
PC_CM = 3.0856775814913673e18
KYR_S = 3.15576e10
E_SN = 1.0e51


def r_sedov_pc(t_kyr: np.ndarray, n_h: float, energy: float = E_SN) -> np.ndarray:
    rho = 1.4 * M_H_G * n_h
    return BETA_ST * (energy * (np.asarray(t_kyr) * KYR_S) ** 2 / rho) ** 0.2 / PC_CM


def load_runs(base: Path) -> dict[int, dict[float, dict]]:
    runs: dict[int, dict[float, dict]] = {}
    for res, dirs in RESOLUTIONS.items():
        runs[res] = {}
        for d in dirs:
            for npz in sorted((base / d).glob("*_schure_supernova.npz")):
                data = np.load(npz, allow_pickle=True)
                meta = json.loads(str(data["metadata_json"]))
                n = float(meta["physical_scaling"]["hydrogen_number_density_cm3"])
                if meta["num_cells"][0] != res:
                    raise ValueError(f"{npz}: {meta['num_cells']} statt {res}")
                if meta["shell_formation"].get("status") != "measured":
                    continue
                box = float(meta["physical_scaling"]["box_size_pc"])
                runs[res][n] = {
                    "file": str(npz.relative_to(base.parent)),
                    "time_kyr": np.asarray(data["time_kyr"]),
                    "radius_pc": np.asarray(data["shock_radius_pc"]),
                    "hot_mass_msun": np.asarray(data["hot_gas_mass_msun"]),
                    "dx_pc": box / res,
                    "energy_erg": float(meta["injected_energy_erg"]),
                    "t_sf_kyr": float(meta["shell_formation"]["time_kyr"]),
                    "r_sf_pc": float(meta["shell_formation"]["radius_pc"]),
                    "bracket_kyr": meta["shell_formation"]["bracket_kyr"],
                }
    return runs


def save(fig, prefix: Path, name: str) -> list[str]:
    out = []
    for ext in ("png", "pdf"):
        path = prefix.parent / f"{prefix.name}_{name}.{ext}"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        out.append(str(path))
    plt.close(fig)
    return out


def plot_tsf_rsf(runs, prefix: Path) -> tuple[list[str], dict]:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    summary = {}
    for res in RESOLUTIONS:
        ns = [n for n in DENSITIES if n in runs[res]]
        t = np.array([runs[res][n]["t_sf_kyr"] for n in ns])
        terr = np.array([[runs[res][n]["t_sf_kyr"] - runs[res][n]["bracket_kyr"][0],
                          runs[res][n]["bracket_kyr"][1] - runs[res][n]["t_sf_kyr"]] for n in ns]).T
        r = np.array([runs[res][n]["r_sf_pc"] for n in ns])
        rerr = np.array([runs[res][n]["dx_pc"] / 2 for n in ns])
        kw = dict(color=COLORS[res], marker=MARKERS[res], ms=6, capsize=3, lw=1.2, label=f"{res}³")
        axes[0].errorbar(ns, t, yerr=terr, **kw)
        axes[1].errorbar(ns, r, yerr=rerr, **kw)
    for low, high, ls in ((64, 128, "--"), (128, 256, "-")):
        ns = [n for n in DENSITIES if n in runs[low] and n in runs[high]]
        change = [100 * (runs[high][n]["t_sf_kyr"] / runs[low][n]["t_sf_kyr"] - 1) for n in ns]
        axes[2].plot(ns, change, ls, marker=MARKERS[high], color=COLORS[high], label=f"t_sf: {low}³ → {high}³")
        rchange = [100 * (runs[high][n]["r_sf_pc"] / runs[low][n]["r_sf_pc"] - 1) for n in ns]
        axes[2].plot(ns, rchange, ls, marker=MARKERS[high], color="0.55", mfc="none",
                     label=f"R_sf: {low}³ → {high}³")
        summary[f"{low}_to_{high}"] = {str(n): {"t_sf_change_percent": c, "r_sf_change_percent": rc}
                                        for n, c, rc in zip(ns, change, rchange)}
    axes[2].axhline(0, color="k", lw=0.8)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel(r"$n_\mathrm{H}$ [cm$^{-3}$]")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    minor = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.1e}"[0] in "25" else "")
    for ax in axes[:2]:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(minor)
    for ax in axes:
        ax.xaxis.set_major_formatter(fmt)
    axes[0].set_ylabel(r"$t_\mathrm{sf}$ [kyr]  (Fehler: Nachbarsnapshots)")
    axes[1].set_ylabel(r"$R_\mathrm{sf}$ [pc]  (Fehler: $\Delta x/2$)")
    axes[2].set_ylabel("relative Änderung [%]")
    axes[0].set_title("Schalenbildungszeit")
    axes[1].set_title("Schalenbildungsradius")
    axes[2].set_title("Änderung bei Gitterverfeinerung")
    fig.suptitle("Gitterstudie Schalenbildung (L = 4 R_sf, Einbringung in pc konstant)")
    return save(fig, prefix, "tsf_rsf"), summary


def _panel_grid():
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), sharex=True)
    axes = axes.ravel()
    axes[-1].axis("off")
    return fig, axes


def plot_hot_mass(runs, prefix: Path) -> list[str]:
    fig, axes = _panel_grid()
    for ax, n in zip(axes, DENSITIES):
        t_ref = runs[256][n]["t_sf_kyr"]
        for res in RESOLUTIONS:
            if n not in runs[res]:
                continue
            r = runs[res][n]
            m = r["hot_mass_msun"]
            ax.plot(r["time_kyr"] / t_ref, m, ".-", ms=3, lw=1, color=COLORS[res], label=f"{res}³")
            ax.axvline(r["t_sf_kyr"] / t_ref, color=COLORS[res], ls=":", lw=1)
        ax.set_title(rf"$n_\mathrm{{H}}$ = {n:g} cm$^{{-3}}$")
        ax.set_xlim(0, 1.5)
        ax.grid(True, alpha=0.3)
    for ax in axes[4:7]:
        ax.set_xlabel(r"$t / t_\mathrm{sf}(256^3)$")
    for ax in (axes[0], axes[4]):
        ax.set_ylabel(r"$M(T > 2\cdot10^4\,\mathrm{K})$ [M$_\odot$]")
    axes[0].legend(fontsize=8)
    fig.suptitle("Heißgasmasse; gepunktet: gemessenes Maximum (t_sf) je Auflösung")
    fig.tight_layout()
    return save(fig, prefix, "hot_mass")


def plot_radius_vs_sedov(runs, prefix: Path, min_cells: float) -> tuple[list[str], dict]:
    fig, axes = _panel_grid()
    summary = {}
    for ax, n in zip(axes, DENSITIES):
        t_ref = runs[256][n]["t_sf_kyr"]
        summary[str(n)] = {}
        for res in RESOLUTIONS:
            if n not in runs[res]:
                continue
            r = runs[res][n]
            t, rad = r["time_kyr"], r["radius_pc"]
            ok = (t > 0) & (rad >= min_cells * r["dx_pc"])
            ratio = rad[ok] / r_sedov_pc(t[ok], n, r["energy_erg"])
            x = t[ok] / t_ref
            ax.plot(x, ratio, ".-", ms=3, lw=1, color=COLORS[res], label=f"{res}³")
            err = r["dx_pc"] / 2 / r_sedov_pc(t[ok], n, r["energy_erg"])
            ax.fill_between(x, ratio - err, ratio + err, color=COLORS[res], alpha=0.12, lw=0)
            window = (x >= 0.5) & (x <= 1.0)
            summary[str(n)][str(res)] = {
                "mean_ratio_0p5_to_1_tsf": float(np.mean(ratio[window])) if window.any() else None,
                "ratio_at_tsf": float(r["r_sf_pc"] / r_sedov_pc(r["t_sf_kyr"], n, r["energy_erg"])),
            }
        ax.axhline(1, color="k", lw=0.8)
        ax.axvline(1, color="k", ls=":", lw=0.8)
        ax.set_title(rf"$n_\mathrm{{H}}$ = {n:g} cm$^{{-3}}$")
        ax.set_xlim(0, 1.5)
        ax.set_ylim(0.8, 1.1)
        ax.grid(True, alpha=0.3)
    for ax in axes[4:7]:
        ax.set_xlabel(r"$t / t_\mathrm{sf}(256^3)$")
    for ax in (axes[0], axes[4]):
        ax.set_ylabel(r"$R(t) / R_\mathrm{ST}(t)$")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Schockradius relativ zu Sedov-Taylor (Band: ±Δx/2; erst ab R ≥ {min_cells:g} Δx)")
    fig.tight_layout()
    return save(fig, prefix, "radius_vs_sedov"), summary


def plot_radius_vs_density(runs, prefix: Path) -> tuple[list[str], dict]:
    """Schalenbildungsradius gegen n_H, alle Auflösungen; links log-log, rechts linear.

    Gemessen: gefüllte Marker, Fit durchgezogen (Fehler Δx/2). Sedov–Taylor bei t_sf:
    offene Marker, Fit gestrichelt (ΔR/R = 0,4 Δt/t, Δt = halber Snapshot-Abstand).
    """
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    from .plot_shell_formation_vs_density import power_law_fit

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    n = np.array(DENSITIES)
    fits, points = {}, {}
    data = {}
    for res in RESOLUTIONS:
        rs = np.array([runs[res][d]["r_sf_pc"] for d in DENSITIES])
        rs_err = np.array([runs[res][d]["dx_pc"] / 2 for d in DENSITIES])
        t = np.array([runs[res][d]["t_sf_kyr"] for d in DENSITIES])
        dt = np.array([0.25 * (runs[res][d]["bracket_kyr"][1] - runs[res][d]["bracket_kyr"][0]) for d in DENSITIES])
        st = np.array([r_sedov_pc(t[i], d, runs[res][d]["energy_erg"]) for i, d in enumerate(DENSITIES)])
        st_err = 0.4 * st * dt / t
        data[res] = (rs, rs_err, st, st_err)
        fits[str(res)] = {"measured": power_law_fit(n, rs, rs_err), "sedov": power_law_fit(n, st, st_err)}
        points[str(res)] = {str(d): {"r_sf_pc": float(rs[i]), "r_st_at_tsf_pc": float(st[i])}
                            for i, d in enumerate(DENSITIES)}
    # Grenzfall Δx → 0: Sedov–Taylor bei der auf unendliche Auflösung extrapolierten Schalenbildungszeit.
    # t_sf je Gitter = Parabelscheitel der Heißgasmasse; Extrapolation erster Ordnung t_∞ = t₂₅₆ + (t₂₅₆ − t₁₂₈).
    # Fehler: Größe der Extrapolation |t_∞ − t₂₅₆| (mindestens halber Snapshot-Abstand) → ΔR/R = 0,4 Δt/t.
    from .analyze_tsf_convergence import time_markers

    t_inf, t_inf_err = [], []
    for d in DENSITIES:
        tp = {res: time_markers(runs[res][d]["time_kyr"], runs[res][d]["hot_mass_msun"]) for res in (128, 256)}
        t256, t128 = tp[256]["parabel"], tp[128]["parabel"]
        t_inf.append(t256 + (t256 - t128))
        t_inf_err.append(max(abs(t256 - t128), tp[256]["dt_snapshot"] / 2))
    t_inf, t_inf_err = np.array(t_inf), np.array(t_inf_err)
    r_inf = np.array([r_sedov_pc(t, d, runs[256][d]["energy_erg"]) for t, d in zip(t_inf, DENSITIES)])
    r_inf_err = 0.4 * r_inf * t_inf_err / t_inf
    fit_inf = power_law_fit(n, r_inf, r_inf_err)
    fits["dx0"] = {"sedov_at_extrapolated_tsf": fit_inf}
    points["dx0"] = {str(d): {"t_sf_inf_kyr": float(t), "t_sf_inf_err_kyr": float(e), "r_st_pc": float(r),
                              "r_st_err_pc": float(re)}
                     for d, t, e, r, re in zip(DENSITIES, t_inf, t_inf_err, r_inf, r_inf_err)}
    rmax = max(max(v[0].max(), v[2].max()) for v in data.values())
    for ax, log in ((axes[0], True), (axes[1], False)):
        line = (np.geomspace(n.min() / 1.5, n.max() * 1.5, 300) if log
                else np.linspace(0.8 * n.min(), 1.05 * n.max(), 600))
        for res in RESOLUTIONS:
            rs, rs_err, st, st_err = data[res]
            fm, fs = fits[str(res)]["measured"], fits[str(res)]["sedov"]
            c = COLORS[res]
            ax.errorbar(n, rs, yerr=rs_err, fmt=MARKERS[res], color=c, ms=6, capsize=3, zorder=3,
                        label=(f"{res}³ gemessen: $R_{{sf}} = {fm['prefactor']:.3g}\\,\\mathrm{{pc}}\\;"
                               f"n^{{{fm['exponent']:.3f}\\pm{fm['exponent_err']:.3f}}}$"))
            ax.plot(line, fm["prefactor"] * line ** fm["exponent"], "-", color=c, lw=1.5)
            ax.errorbar(n, st, yerr=st_err, fmt=MARKERS[res], color=c, mfc="white", ms=6, capsize=3, zorder=3,
                        label=(f"{res}³ Sedov–Taylor bei $t_{{sf}}$: $R_{{ST}} = {fs['prefactor']:.3g}\\,"
                               f"\\mathrm{{pc}}\\;n^{{{fs['exponent']:.3f}\\pm{fs['exponent_err']:.3f}}}$"))
            ax.plot(line, fs["prefactor"] * line ** fs["exponent"], "--", color=c, lw=1.5)
        ax.errorbar(n, r_inf, yerr=r_inf_err, fmt="*", color="k", ms=10, capsize=3, zorder=4,
                    label=(f"Δx → 0: Sedov–Taylor bei $t_{{sf,\\infty}}$: $R = {fit_inf['prefactor']:.3g}\\,"
                           f"\\mathrm{{pc}}\\;n^{{{fit_inf['exponent']:.3f}\\pm{fit_inf['exponent_err']:.3f}}}$"))
        ax.plot(line, fit_inf["prefactor"] * line ** fit_inf["exponent"], ":", color="k", lw=1.8)
        ax.set(xlabel="Wasserstoffdichte $n_H$ (cm$^{-3}$)", ylabel="Radius bei Schalenbildung (pc)")
        if log:
            ax.set(xscale="log", yscale="log", title="doppelt logarithmisch")
            ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            ax.yaxis.set_minor_formatter(FuncFormatter(
                lambda v, _: f"{v:g}" if round(v / 10 ** np.floor(np.log10(v)), 6) in (2, 3, 5) else ""))
            ax.tick_params(which="minor", labelsize=7)
        else:
            ax.set(xlim=(-0.02 * n.max(), 1.05 * n.max()), ylim=(0, 1.15 * rmax), title="lineare Achsen")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Schalenbildungsradius gegen die Dichte, alle Auflösungen: gemessen (gefüllt, durchgezogen) "
                 "und Sedov–Taylor bei $t_{sf}$ (offen, gestrichelt)", fontsize=11)
    fig.tight_layout()
    return save(fig, prefix, "radius_vs_density"), {"fits": fits, "points": points}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", type=Path, default=HERE)
    parser.add_argument("--output-prefix", type=Path,
                        default=HERE / "grid_convergence_20261209" / "grid_convergence")
    parser.add_argument("--min-radius-cells", type=float, default=6.0)
    args = parser.parse_args(argv)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.base)
    for res in RESOLUTIONS:
        missing = [n for n in DENSITIES if n not in runs[res]]
        if missing:
            raise SystemExit(f"{res}³: fehlende Dichten {missing}")
    files, change = plot_tsf_rsf(runs, args.output_prefix)
    files += plot_hot_mass(runs, args.output_prefix)
    f, sedov = plot_radius_vs_sedov(runs, args.output_prefix, args.min_radius_cells)
    files += f
    f, density_fits = plot_radius_vs_density(runs, args.output_prefix)
    files += f
    summary = {
        "inputs": {str(res): {str(n): runs[res][n]["file"] for n in DENSITIES} for res in RESOLUTIONS},
        "shell_formation": {str(res): {str(n): {k: runs[res][n][k] for k in
                                                ("t_sf_kyr", "r_sf_pc", "bracket_kyr", "dx_pc")}
                                       for n in DENSITIES} for res in RESOLUTIONS},
        "relative_change": change,
        "radius_over_sedov": sedov,
        "radius_vs_density": density_fits,
        "sedov_beta": BETA_ST,
        "min_radius_cells": args.min_radius_cells,
    }
    path = args.output_prefix.parent / f"{args.output_prefix.name}_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    files.append(str(path))
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
