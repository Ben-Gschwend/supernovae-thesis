"""Zuordnung Antriebsgeschwindigkeit dv → Machzahl aus dem 20er-Mach-Sweep, übertragen auf Boxen L = 4 R_sf(n).

Grundlage: 20 TurbGen-Mediumläufe vom 19.11.2026 (128³, Box 100 pc für alle Dichten, k = 2–6,
k_driving = 0,6, solenoidal, Schure-CIE-Cooling implizit, Floor 10⁴ K, t_end = 2 Codezeiten).
Die drei bei CFL 1 ungültigen 100-cm⁻³-Läufe stammen aus der CFL-0,1-Wiederholung ``_retry3``.

Skalierungsargument (Annahme, aus den Codeeinheiten abgeleitet): Die Geschwindigkeitseinheit
v₀ = sqrt(p₀/ρ₀) hängt nur von T_ref = 10⁴ K und μ ab, die Zeiteinheit ist L/v₀. Ohne Cooling ist das
Medium in Codeeinheiten daher für jede Box und Dichte identisch; die einzige Größe, die den Lauf
unterscheidet, ist die Stärke der Kühlung: t_cool/t_cross ∝ 1/(n_H L). Bei gleichem k (in
Boxeinheiten), gleichem dv und gleichem n_H·L sollte also dieselbe Machzahl entstehen.
Im Sweep: n_H·L = 10 / 100 / 1000 / 10⁴ pc cm⁻³; neue Boxen (L = 4 R_sf, 256³-Fit): ≈ 20–1030.

Machzahl: räumliches Mittel der lokalen Machzahl |v|/c_s (wie in der Sweep-Tabelle), gemittelt über
t = 1,5–2 (Codezeit); Fehler = Standardabweichung in diesem Fenster. Zum Vergleich massengewichtet.

Ausgabe ``mach_mapping_20261214/``: ``mach_mapping.{png,pdf}`` und ``mach_mapping.json`` mit dv für
Ziel-Machzahlen je Dichte der neuen Boxen.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "mach_mapping_20261214"
SWEEP_DIRS = ("mach_turbgen_solenoidal_implicit_cfl1_t2_20261119",
              "mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119_retry3")  # spätere ersetzen frühere
GAMMA = 5.0 / 3.0
WINDOW = (1.5, 2.0)
TARGET_MACH = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
NEW_DENSITIES = [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
BOX_FACTOR = 4.0
RSF_FIT = (18.57, -0.428)  # R_sf = A n^b pc (256³, grid_convergence_summary.json)


def timeseries() -> dict:
    """Machzahl-Zeitreihen aus den Snapshot-NPZ (≈ 1,2 GB je Lauf); Ergebnis wird zwischengespeichert."""
    cache = OUT / "mach_timeseries.json"
    if cache.exists():
        return json.loads(cache.read_text())
    runs = {}
    for d in SWEEP_DIRS:
        for f in sorted((HERE / d).glob("nh*_dv*.npz")):
            runs[f.stem] = f
    out = {}
    for key, f in runs.items():
        z = np.load(f)
        meta = json.loads(str(z["metadata_json"]))
        lay = meta["state_layout"]
        s = z["states"]
        rho, p = s[:, lay["density_index"]], s[:, lay["pressure_index"]]
        v2 = sum(s[:, lay[f"velocity_{c}_index"]] ** 2 for c in "xyz")
        cs = np.sqrt(GAMMA * p / rho)
        out[key] = {"t": z["time_points"].tolist(), "src": f.parent.name,
                    "mach_local": (np.sqrt(v2) / cs).mean(axis=(1, 2, 3)).tolist(),
                    "mach_massw": np.sqrt((rho * v2).sum(axis=(1, 2, 3)) / (rho * cs**2).sum(axis=(1, 2, 3))).tolist(),
                    "dv": meta["driving_velocity"], "n": meta["physical_scaling"]["hydrogen_number_density_cm3"],
                    "L_pc": meta["physical_scaling"]["box_size_pc"]}
    OUT.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def window_stats(run: dict, key: str = "mach_local"):
    t, m = np.array(run["t"]), np.array(run[key])
    sel = (t >= WINDOW[0]) & (t <= WINDOW[1])
    prev = (t >= WINDOW[0] - 0.5) & (t < WINDOW[0])
    return m[sel].mean(), m[sel].std(), m[prev].mean()


def main() -> int:
    data = timeseries()
    nl_values = sorted({r["n"] * r["L_pc"] for r in data.values()})
    table, fits = {}, {}
    for nl in nl_values:
        rows = sorted((r["dv"], *window_stats(r), window_stats(r, "mach_massw")[0])
                      for r in data.values() if np.isclose(r["n"] * r["L_pc"], nl))
        dv, m, s, mprev, mmw = map(np.array, zip(*rows))
        table[nl] = {"dv": dv, "mach": m, "std": s, "mach_prev": mprev, "mach_massw": mmw}
        w = 1 / np.maximum(s, 0.02)
        b, loga = np.polyfit(np.log(dv), np.log(m), 1, w=w)
        fits[nl] = (np.exp(loga), b)

    # Interpolation in log(n L) zwischen den Sweep-Werten (nur 10–1000; 10⁴ liegt außerhalb der neuen Boxen)
    use = [nl for nl in nl_values if nl <= 1000.0]
    la = np.interp
    def coeffs(nl):
        x = np.log10(nl)
        xs = np.log10(use)
        return (np.exp(la(x, xs, [np.log(fits[u][0]) for u in use])), la(x, xs, [fits[u][1] for u in use]))

    new = []
    for n in NEW_DENSITIES:
        L = BOX_FACTOR * RSF_FIT[0] * n ** RSF_FIT[1]
        a, b = coeffs(n * L)
        dvs = {str(M): float((M / a) ** (1 / b)) for M in TARGET_MACH}
        new.append({"n_H": n, "L_pc": L, "nL": n * L, "a": float(a), "b": float(b), "dv_for_mach": dvs})

    # ---------- Plot ----------
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(nl_values)))
    col = dict(zip(nl_values, cmap))
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
    for r in data.values():
        nl = r["n"] * r["L_pc"]
        ax[0].plot(r["t"], r["mach_local"], color=col[nl], lw=0.6 + 0.4 * r["dv"],
                   label=None)
    for nl in nl_values:
        ax[0].plot([], [], color=col[nl], lw=2, label=f"n·L = {nl:g} pc cm⁻³ ({nl / 100:g} cm⁻³)")
    ax[0].axvspan(*WINDOW, color="0.85", zorder=0, label="Mittelungsfenster")
    ax[0].set(xlabel="Codezeit (Box 100 pc)", ylabel="Machzahl (räumliches Mittel, lokal)",
              title="Zeitverlauf der 20 Sweep-Läufe (Linienstärke ∝ dv)")
    ax[0].legend(fontsize=7)

    dvl = np.linspace(0.3, 4.5, 200)
    for nl in nl_values:
        tb = table[nl]
        ax[1].errorbar(tb["dv"], tb["mach"], yerr=tb["std"], fmt="o", color=col[nl], capsize=3,
                       label=f"n·L = {nl:g}: M = {fits[nl][0]:.2f} dv$^{{{fits[nl][1]:.2f}}}$")
        ax[1].plot(dvl, fits[nl][0] * dvl ** fits[nl][1], "-", color=col[nl], lw=1)
        ax[1].plot(tb["dv"], tb["mach_massw"], "x", color=col[nl], ms=6)
    ax[1].plot([], [], "kx", label="massengewichtet (Vergleich)")
    ax[1].axvspan(1, 3, color="0.93", zorder=0)
    ax[1].text(2, 0.12, "gemessener dv-Bereich", ha="center", fontsize=8, color="0.4")
    ax[1].set(xlabel="Antriebsgeschwindigkeit dv (Codeeinheiten ≈ 11,6 km/s)", ylabel="Machzahl",
              title="Machzahl gegen dv (Mittel t = 1,5–2, Fehler = Streuung)", xlim=(0, 4.5), ylim=(0, 3.6))
    ax[1].legend(fontsize=7)

    nls = np.geomspace(10, 1000, 100)
    for i, M in enumerate(TARGET_MACH):
        dvc = [(M / coeffs(x)[0]) ** (1 / coeffs(x)[1]) for x in nls]
        c = plt.cm.plasma(i / len(TARGET_MACH))
        ax[2].plot(nls, dvc, color=c, label=f"M = {M:g}")
        ax[2].plot([e["nL"] for e in new], [e["dv_for_mach"][str(M)] for e in new], "o", color=c, ms=4)
    for e in new:
        ax[2].annotate(f"{e['n_H']:g}", (e["nL"], 0.15), ha="center", fontsize=7, color="0.3")
    ax[2].axhspan(1, 3, color="0.93", zorder=0)
    ax[2].set(xscale="log", xlabel="n_H · L (pc cm⁻³); Punkte/Zahlen: neue Boxen L = 4 R_sf (n_H in cm⁻³)",
              ylabel="benötigtes dv", title="dv für Ziel-Machzahl (grau: im Sweep gemessener dv-Bereich)",
              ylim=(0, 5))
    ax[2].legend(fontsize=7, ncol=2)
    for a_ in ax:
        a_.grid(True, which="both", alpha=0.25)
    fig.suptitle("TurbGen k = 2–6: Machzahl aus dem 20er-Sweep (Box 100 pc) und Übertrag auf L = 4 R_sf über n·L")
    fig.tight_layout()
    files = []
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"mach_mapping.{ext}", dpi=150)
        files.append(str(OUT / f"mach_mapping.{ext}"))
    summary = {
        "assumption": "gleiche Machzahl bei gleichem dv, k (Boxeinheiten) und n_H*L; T_ref = 1e4 K",
        "window_code_time": WINDOW,
        "sweep": {str(nl): {k: v.tolist() for k, v in table[nl].items()} | {"fit_a": fits[nl][0], "fit_b": fits[nl][1]}
                  for nl in nl_values},
        "new_boxes": new,
        "rsf_fit": RSF_FIT, "box_factor": BOX_FACTOR,
    }
    (OUT / "mach_mapping.json").write_text(json.dumps(summary, indent=2) + "\n")
    files.append(str(OUT / "mach_mapping.json"))
    for nl in nl_values:
        tb = table[nl]
        print(f"nL={nl:6g}: " + "  ".join(f"dv={d:g}: M={m:.2f}±{s:.2f} (davor {p:.2f})"
                                          for d, m, s, p in zip(tb["dv"], tb["mach"], tb["std"], tb["mach_prev"])))
    print("\nn_H    L[pc]   nL    " + "  ".join(f"M={M:g}" for M in TARGET_MACH))
    for e in new:
        print(f"{e['n_H']:5g} {e['L_pc']:6.1f} {e['nL']:6.0f}  " + "  ".join(f"{e['dv_for_mach'][str(M)]:5.2f}" for M in TARGET_MACH))
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
