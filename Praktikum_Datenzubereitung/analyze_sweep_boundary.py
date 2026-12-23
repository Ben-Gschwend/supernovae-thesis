"""Randkontakt des heißen Gases in den Läufen eines Sweeps (nur Lesen, CPU).

Je Lauf und gespeichertem Zustand: Anteil heißer Zellen (T > 10⁵ K, T = 10⁴ K · P/ρ) auf den sechs
Boxflächen; erster Kontaktzeitpunkt in t_sf. Im Endzustand: größter und 90-%-Abstand heißer Zellen vom
Zentrum in R_sf (Boxhälfte = 3 R_sf bei L = 6 R_sf).

  python -m Praktikum_Datenzubereitung.analyze_sweep_boundary <batch_dir> --output-dir DIR [--workers N]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HOT_K = 1.0e5


def _faces_hot(a, lay):
    t = 1.0e4 * a[lay["pressure"]] / a[lay["density"]]
    hot = t > HOT_K
    faces = [hot[0], hot[-1], hot[:, 0], hot[:, -1], hot[:, :, 0], hot[:, :, -1]]
    return float(np.mean([f.mean() for f in faces])), hot


def analyze_case(case: dict) -> dict:
    d = Path(case["dir"])
    idx = json.loads((d / "full_states" / "index.json").read_text())
    lay = idx["fields"]
    tsf = case["t_sf_kyr"]
    contact, frac_end, rmax, r90 = None, 0.0, 0.0, 0.0
    series = []
    for k, s in enumerate(idx["states"]):
        a = np.load(d / "full_states" / s["file"])
        frac, hot = _faces_hot(a, lay)
        t = s["time_kyr"] / tsf
        series.append((round(t, 4), frac))
        if contact is None and frac > 0:
            contact = t
        if k == len(idx["states"]) - 1:
            frac_end = frac
            n = hot.shape[0]
            x = (np.arange(n) + 0.5) / n * 6.0 - 3.0                 # Box = 6 R_sf, Zentrum 0
            r = np.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
            if hot.any():
                rmax, r90 = float(r[hot].max()), float(np.percentile(r[hot], 90))
    return {"id": case["id"], "n_H": case["n_H"], "target_mach": case["target_mach"], "cells": case["cells"],
            "contact_t_over_tsf": contact, "hot_face_fraction_end": frac_end,
            "hot_rmax_end_rsf": rmax, "hot_r90_end_rsf": r90, "series": series}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("batch_dir", type=Path)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    args = p.parse_args(argv)
    cases = json.loads((args.batch_dir / "manifest.json").read_text())["cases"]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(analyze_case, cases, chunksize=2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "boundary_contact.json").write_text(json.dumps(res, indent=1) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = np.array([r["n_H"] for r in res]); m = np.array([r["target_mach"] for r in res])
    tc = np.array([r["contact_t_over_tsf"] if r["contact_t_over_tsf"] is not None else np.nan for r in res])
    rmax = np.array([r["hot_rmax_end_rsf"] for r in res])
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ok = np.isnan(tc)
    ax[0].scatter(n[ok], m[ok], c="0.6", s=14, label=f"kein Kontakt bis 10 t_sf ({ok.sum()})")
    sc = ax[0].scatter(n[~ok], m[~ok], c=tc[~ok], cmap="plasma", vmin=0, vmax=10, s=30, edgecolor="k",
                       label=f"Kontakt ({(~ok).sum()})")
    fig.colorbar(sc, ax=ax[0], label="erster Randkontakt [t_sf]")
    ax[0].set(xscale="log", xlabel="n_H [cm⁻³]", ylabel="Ziel-Machzahl", title="Heißes Gas (T > 10⁵ K) am Boxrand")
    ax[0].legend(fontsize=8)
    ax[1].scatter(n, rmax, c=m, cmap="viridis", s=14)
    ax[1].axhline(3, color="k", ls="--", label="Boxhälfte 3 R_sf")
    ax[1].set(xscale="log", xlabel="n_H [cm⁻³]", ylabel="äußerste heiße Zelle bei 10 t_sf [R_sf]",
              title="Ausdehnung des heißen Gases (Farbe: Machzahl)")
    ax[1].legend(fontsize=8)
    for a in ax: a.grid(alpha=0.3)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(args.output_dir / f"boundary_contact.{e}", dpi=140)
    print(f"{len(res)} Läufe; Kontakt bei {(~ok).sum()}; frühester Kontakt "
          f"{np.nanmin(tc) if (~ok).any() else '-'} t_sf; R_max bei 10 t_sf: Median {np.median(rmax):.2f}, "
          f"max {rmax.max():.2f} R_sf")
    for r in sorted((r for r in res if r["contact_t_over_tsf"] is not None), key=lambda r: r["contact_t_over_tsf"])[:15]:
        print(f"  {r['id']} n={r['n_H']:.3g} M={r['target_mach']:.2f} Kontakt {r['contact_t_over_tsf']:.2f} t_sf, "
              f"Flächenanteil Ende {100*r['hot_face_fraction_end']:.2f} %, R_max {r['hot_rmax_end_rsf']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
