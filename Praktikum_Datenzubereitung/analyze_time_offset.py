"""Woher kommt der Zeitversatz t₀ zwischen den Auflösungen? Messartefakt oder echter Vorsprung?

Für jede Auflösung (64³ / 128³ / 256³) und Dichte wird eine Messgröße Q(t) mit der
adiabatischen Sedov–Taylor-Lösung verglichen, Q(t) ≈ Q_ST(t + t₀), und t₀ gefittet
(kleinste Quadrate in ln Q, Fenster ``--window`` in Einheiten von t_sf(256³), vor
der Schalenbildung, damit Kühlverluste klein bleiben). Vier Messgrößen:

* ``R_kante``  – bisheriger Schockradius der Diagnose (steilster Abfall im
  3D-Radialprofil, auf Bin-Grenzen = ganze Δx gerundet).
* ``R_halb``   – Radius, an dem das 3D-Radialprofil außerhalb des Schalenmaximums
  auf (ρ_max + ρ₀)/2 fällt, linear zwischen Bin-Mitten interpoliert
  (unterzellgenau, unabhängig von der Kantendefinition).
* ``R_masse``  – massengewichteter mittlerer Radius ⟨r⟩ = ∫ r ρ r² dr / ∫ ρ r² dr des
  3D-Radialprofils bis r_cut = 1,25 R_ST(t) (Umgebungsgas eingeschlossen; Referenz
  mit demselben r_cut). Numerische Verschmierung verteilt Masse nur um, ihr
  Schwerpunkt bleibt nahezu erhalten – robust gegen die Glättung der Front.
* ``P_innen``  – mittlerer Druck der Zellen der Mittelebene mit r < 0,4 R_ST(t)
  (Sedov–Taylor: P ∝ t^(−6/5); keine Radiusmessung nötig).
* ``p_radial`` – radialer Impuls ∫ 4π r² ρ v_r dr aus Ringmitteln der Mittelebene
  (Sedov–Taylor: p ∝ t^(3/5); Integral, kaum randempfindlich).

Ist t₀ ein Messartefakt der Schockkante, tritt der auflösungsabhängige Versatz nur
bei ``R_kante`` auf. Läuft das grobe Gitter dynamisch voraus, zeigen alle Größen
denselben, mit Δx skalierenden Versatz. Ein für alle Auflösungen gleicher Anteil
von t₀ (z. B. durch Einbringung oder Kühlverluste) ist für diese Frage unerheblich;
entscheidend ist der Unterschied zwischen den Auflösungen.

Ausgabe: ``<prefix>.{png,pdf}`` und ``<prefix>.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from .physikalische_einheiten import HYDROGEN_MASS_G, PARSEC_CM
from .plot_grid_convergence import COLORS, DENSITIES, HERE, MARKERS, RESOLUTIONS
from .sedov_analytic import sedov_profiles_at_time

SECONDS_PER_KYR = 1.0e3 * 365.25 * 24.0 * 3600.0
QUANTITIES = ("R_kante", "R_halb", "R_masse", "P_innen", "p_radial")
MASS_CUT = 1.25  # Integrationsgrenze für R_masse in Einheiten von R_ST(t)
TITLES = {"R_kante": "Schockradius (Kante, bisher)", "R_halb": "Schockradius (Halbwert, unterzellgenau)",
          "R_masse": "massengewichteter mittlerer Radius (3D)",
          "P_innen": "Innendruck (r < 0,4 R_ST)", "p_radial": "radialer Impuls"}
INNER_FRACTION = 0.4


def load(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    meta = json.loads(str(d["metadata_json"]))
    s = meta["physical_scaling"]
    cells = int(meta["num_cells"][0])
    box_cm = s["box_size_pc"] * PARSEC_CM
    dx_cm = box_cm / cells
    c = (np.arange(cells) + 0.5) * dx_cm - box_cm / 2
    x, y = np.meshgrid(c, c, indexing="ij")
    z = c[int(meta["z_index"])]
    r = np.sqrt(x**2 + y**2 + z**2)
    v_unit = s["velocity_unit_km_per_s"] * 1e5
    rho = np.asarray(d["density"]) * s["density_unit_g_per_cm3"]
    vr = (np.asarray(d["velocity_x"]) * x + np.asarray(d["velocity_y"]) * y
          + np.asarray(d["velocity_z"]) * z) / r * v_unit
    return {
        "cells": cells, "n_h": float(s["hydrogen_number_density_cm3"]), "dx_cm": dx_cm,
        "energy": float(meta["injected_energy_erg"]), "t_sf": float(meta["shell_formation"]["time_kyr"]),
        "time_kyr": np.asarray(d["time_kyr"]), "r_edge_pc": np.asarray(d["shock_radius_pc"]),
        "profile": np.asarray(d["radial_density"]), "r_cm": r.ravel(),
        "rho": rho.reshape(len(rho), -1), "vr": vr.reshape(len(rho), -1),
        "p": np.asarray(d["pressure"]).reshape(len(rho), -1) * s["pressure_unit_dyn_per_cm2"],
        "floor_pc": float(meta["explosion_radius_code"]) * s["box_size_pc"] + 2 * meta["smoothing_cells"] * dx_cm / PARSEC_CM,
    }


def half_radius_pc(profile: np.ndarray, dx_pc: float, floor_pc: float) -> float:
    centers = (np.arange(len(profile)) + 0.5) * dx_pc
    ok = np.flatnonzero((centers >= floor_pc) & np.isfinite(profile))
    if ok.size < 3:
        return np.nan
    peak = ok[np.argmax(profile[ok])]
    level = 1.0 + 0.5 * (profile[peak] - 1.0)  # Umgebungsdichte = 1 in Codeeinheiten
    if profile[peak] < 1.2:
        return np.nan
    for k in range(peak, len(profile) - 1):
        if profile[k] >= level > profile[k + 1]:
            return float(np.interp(level, [profile[k + 1], profile[k]], [centers[k + 1], centers[k]]))
    return np.nan


def ring_integral_momentum(r: np.ndarray, rho: np.ndarray, vr: np.ndarray, dx: float, r_max: float) -> float:
    edges = np.arange(0.0, r_max + dx, dx)
    idx = np.digitize(r, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    num = np.bincount(idx[ok], weights=(rho * vr)[ok], minlength=len(edges) - 1)
    cnt = np.bincount(idx[ok], minlength=len(edges) - 1)
    mean = np.divide(num, cnt, out=np.zeros_like(num), where=cnt > 0)
    rc = 0.5 * (edges[1:] + edges[:-1])
    return float(np.sum(4 * np.pi * rc**2 * mean * dx))


class Sedov:
    """Sedov–Taylor-Referenzgrößen für eine Dichte (adiabatisch, γ = 5/3)."""

    def __init__(self, n_h: float, energy: float, p_ambient: float):
        self.rho0 = 1.4 * HYDROGEN_MASS_G * n_h
        self.energy, self.p0 = energy, p_ambient
        # Dimensionslose Profile einmal bei t = 1 s auswerten und dann skalieren.
        # Erst den Schockradius bestimmen, dann bis genau dorthin auswerten (sonst fehlt der Impuls hinter dem Schock).
        r_shock = sedov_profiles_at_time(np.array([0.0]), 1.0, explosion_energy=1.0, ambient_density=1.0,
                                         ambient_pressure=0.0)["shock_radius"]
        sol = sedov_profiles_at_time(np.linspace(0, r_shock * (1 - 1e-9), 20001), 1.0, explosion_energy=1.0,
                                     ambient_density=1.0, ambient_pressure=0.0)
        self.beta = sol["beta"]
        xi = sol["radius"] / sol["shock_radius"]
        inner = xi < INNER_FRACTION
        self.p_inner_dimless = np.mean(sol["pressure"][inner] * xi[inner]**2) / np.mean(xi[inner]**2) \
            / (sol["shock_speed"]**2)  # Volumenmittel, in Einheiten ρ₀ v_s²
        dxi = xi[1] - xi[0]
        self.mom_dimless = np.sum(4 * np.pi * xi**2 * sol["density"] * sol["velocity"] * dxi) \
            / sol["shock_speed"]  # in Einheiten ρ₀ R³ v_s
        self.xi, self.rho_tilde, self.dxi = xi, sol["density"], dxi

    def mass_mean_radius_pc(self, t_kyr, r_cut_cm):
        """⟨r⟩_Masse bis r_cut für die Sedov-Lösung zur Zeit t (außerhalb des Schocks Umgebungsdichte)."""
        R = self.radius_cm(np.asarray(t_kyr) * SECONDS_PER_KYR)
        out = []
        for Ri, rc in zip(np.atleast_1d(R), np.atleast_1d(r_cut_cm)):
            xc = rc / Ri
            m_in = np.sum(self.xi**2 * self.rho_tilde * self.dxi)
            r_in = np.sum(self.xi**3 * self.rho_tilde * self.dxi)
            m_out = (xc**3 - 1.0) / 3.0 if xc > 1 else 0.0
            r_out = (xc**4 - 1.0) / 4.0 if xc > 1 else 0.0
            out.append(Ri * (r_in + r_out) / (m_in + m_out) / PARSEC_CM)
        return np.asarray(out)

    def radius_cm(self, t_s):
        return self.beta * (self.energy * t_s**2 / self.rho0) ** 0.2

    def quantity(self, name: str, t_kyr):
        t = np.asarray(t_kyr) * SECONDS_PER_KYR
        R = self.radius_cm(t)
        vs = 0.4 * R / t
        if name in ("R_kante", "R_halb"):
            return R / PARSEC_CM
        if name == "P_innen":
            return self.p_inner_dimless * self.rho0 * vs**2 + self.p0
        if name == "p_radial":
            return self.mom_dimless * self.rho0 * R**3 * vs
        raise KeyError(name)


def measure(run: dict, sedov: Sedov, t_ref: float, window) -> dict:
    t = run["time_kyr"]
    sel = np.flatnonzero((t >= window[0] * t_ref) & (t <= window[1] * t_ref) & (t < run["t_sf"]))
    dx_pc = run["dx_cm"] / PARSEC_CM
    out = {k: [] for k in QUANTITIES}
    for i in sel:
        out["R_kante"].append(run["r_edge_pc"][i])
        out["R_halb"].append(half_radius_pc(run["profile"][i], dx_pc, run["floor_pc"]))
        r_st = sedov.radius_cm(t[i] * SECONDS_PER_KYR)
        rc = (np.arange(len(run["profile"][i])) + 0.5) * run["dx_cm"]
        inside = (rc < MASS_CUT * r_st) & np.isfinite(run["profile"][i])
        w = rc[inside] ** 2 * run["profile"][i][inside]
        out["R_masse"].append(np.sum(rc[inside] * w) / np.sum(w) / PARSEC_CM)
        out.setdefault("r_cut", []).append(MASS_CUT * r_st)
        inner = run["r_cm"] < INNER_FRACTION * r_st
        # Volumengewichtung (r²) wie in der Referenz.
        w = run["r_cm"][inner] ** 2
        out["P_innen"].append(np.sum(run["p"][i][inner] * w) / np.sum(w))
        out["p_radial"].append(ring_integral_momentum(run["r_cm"], run["rho"][i], run["vr"][i],
                                                      run["dx_cm"], 1.3 * r_st))
    out.setdefault("r_cut", [])
    return {"t": t[sel], **{k: np.asarray(v) for k, v in out.items()}}


def model(sedov: Sedov, name: str, t_kyr, r_cut=None):
    if name == "R_masse":
        return sedov.mass_mean_radius_pc(t_kyr, r_cut)
    return sedov.quantity(name, t_kyr)


def fit_offset(t, q, sedov: Sedov, name: str, t_ref: float, r_cut=None) -> float:
    ok = np.isfinite(q) & (q > 0)
    rc = None if r_cut is None else np.asarray(r_cut)[ok]
    f = lambda t0: np.sum((np.log(q[ok]) - np.log(model(sedov, name, np.maximum(t[ok] + t0, 1e-9), rc)))**2)
    return float(minimize_scalar(f, bounds=(-0.6 * t_ref, 0.6 * t_ref), method="bounded").x)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-prefix", type=Path, default=HERE / "grid_convergence_20261209" / "time_offset_origin")
    parser.add_argument("--window", type=float, nargs=2, default=(0.3, 0.8))
    args = parser.parse_args(argv)

    paths = {}
    for res, dirs in RESOLUTIONS.items():
        for d in dirs:
            for p in sorted((HERE / d).glob("*_schure_supernova.npz")):
                n = float(json.loads(str(np.load(p, allow_pickle=True)["metadata_json"]))
                          ["physical_scaling"]["hydrogen_number_density_cm3"])
                paths[(res, n)] = p
    results, curves, sedovs = {}, {}, {}
    for n in DENSITIES:
        runs = {res: load(paths[(res, n)]) for res in RESOLUTIONS}
        ref = runs[256]
        p_amb = float(np.median(ref["p"][0][ref["r_cm"] > 0.45 * ref["r_cm"].max()]))
        sedov = Sedov(n, ref["energy"], p_amb)
        sedovs[n] = sedov
        t_ref = ref["t_sf"]
        results[str(n)] = {}
        curves[n] = {}
        for res, run in runs.items():
            m = measure(run, sedov, t_ref, args.window)
            curves[n][res] = m
            entry = {}
            for q in QUANTITIES:
                t0 = fit_offset(m["t"], m[q], sedov, q, t_ref, m["r_cut"])
                entry[q] = {"t0_kyr": t0, "t0_over_tsf256": t0 / t_ref,
                            "mean_ratio_to_sedov": float(np.nanmean(m[q] / model(sedov, q, m["t"], m["r_cut"])))}
            results[str(n)][str(res)] = entry
        print(f"n_H = {n:g}: " + " | ".join(
            f"{q}: " + " / ".join(f"{100 * results[str(n)][str(r)][q]['t0_over_tsf256']:+.1f}" for r in RESOLUTIONS)
            for q in QUANTITIES) + "  [t₀ in % t_sf(256³), 64/128/256]")

    # Plot: t₀/t_sf je Messgröße gegen die Auflösung, Dichten als Linien; zweite Zeile: Verhältnis zu Sedov–Taylor.
    dens_col = dict(zip(DENSITIES, plt.cm.viridis(np.linspace(0, 0.92, len(DENSITIES)))))
    res_list = list(RESOLUTIONS)
    fig, axes = plt.subplots(2, len(QUANTITIES), figsize=(23, 8.5))
    for j, q in enumerate(QUANTITIES):
        ax = axes[0, j]
        for n in DENSITIES:
            y = [100 * results[str(n)][str(r)][q]["t0_over_tsf256"] for r in res_list]
            ax.plot(res_list, y, "o-", color=dens_col[n], label=f"{n:g} cm⁻³")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(res_list)
        ax.set_xticklabels([f"{r}³" for r in res_list])
        ax.set_title(TITLES[q], fontsize=10)
        ax.set_ylabel(r"Zeitversatz $t_0$ [% von $t_\mathrm{sf}(256^3)$]")
        ax.grid(True, alpha=0.3)
        ax = axes[1, j]
        n = 1.0
        for res in res_list:
            m = curves[n][res]
            ax.plot(m["t"], m[q] / model(sedovs[n], q, m["t"], m["r_cut"]), MARKERS[res] + "-", color=COLORS[res],
                    ms=4, label=f"{res}³")
        ax.axhline(1, color="k", lw=0.8)
        ax.set_xlabel("t [kyr]  (n_H = 1 cm⁻³)")
        ax.set_ylabel(r"$Q / Q_\mathrm{ST}$")
        ax.grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle(f"Zeitversatz-Fit Q(t) = Q_ST(t + t₀) für vier Messgrößen, Fenster {args.window[0]:g}–{args.window[1]:g} "
                 "t_sf(256³) vor der Schalenbildung; unten: Q/Q_ST für 1 cm⁻³")
    fig.tight_layout()
    files = []
    for ext in ("png", "pdf"):
        path = args.output_prefix.with_name(f"{args.output_prefix.name}.{ext}")
        fig.savefig(path, dpi=150)
        files.append(str(path))
    plt.close(fig)
    out = args.output_prefix.with_name(args.output_prefix.name + ".json")
    out.write_text(json.dumps({"window_tsf256": list(args.window), "inner_fraction": INNER_FRACTION,
                               "results": results}, indent=2, ensure_ascii=False) + "\n")
    files.append(str(out))
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
