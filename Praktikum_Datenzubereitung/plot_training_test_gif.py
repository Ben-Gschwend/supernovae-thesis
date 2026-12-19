"""GIF je Testfall: turbulentes Medium (Snapshots) und danach die Supernova bis 10 t_sf.

Zeigt den zentralen z-Schnitt mit n_H [cm⁻³] (log), T [K] (log, T = 10⁴ K · P/ρ in unserer Skalierung
mit μ = 0,61) und |v| [km/s]. Farbskalen sind über den ganzen Film fest (Perzentile über alle Bilder).
Liest nur gespeicherte Dateien (``medium.npz`` mit ``states``, ``supernova.npz`` mit Mittelebenen);
startet keine Simulation.

  python -m Praktikum_Datenzubereitung.plot_training_test_gif <case_dir> [--copy-to DIR] [--sn-stride 2]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm, Normalize

M_H = 1.6735575e-24


def _frames(case_dir: Path, sn_stride: int):
    z = np.load(case_dir / "medium.npz")
    meta = json.loads(str(z["metadata_json"]))
    lay = meta["state_layout"]
    sc = meta["physical_scaling"]
    states = z["states"]
    k = states.shape[-1] // 2
    mid = states[..., k]                                     # (t, var, x, y)
    t_med = np.asarray(z["time_points"]) * sc["time_unit_Myr"]
    frames = []
    for i in range(mid.shape[0]):
        frames.append(("Medium", f"t = {t_med[i]:.3g} Myr (Antrieb an)", mid[i, lay["density_index"]],
                       mid[i, lay["pressure_index"]],
                       np.sqrt(sum(mid[i, lay[f"velocity_{c}_index"]] ** 2 for c in "xyz"))))
    s = np.load(case_dir / "supernova.npz")
    smeta = json.loads(str(s["metadata_json"]))
    t_kyr = s["time_kyr"]
    manifest_case = json.loads((case_dir.parent / "manifest.json").read_text())
    case = next(c for c in manifest_case["cases"] if Path(c["dir"]).name == case_dir.name)
    t_sf = case["t_sf_kyr"]
    for i in range(0, len(t_kyr), sn_stride):
        frames.append(("Supernova", f"t = {t_kyr[i]:.3g} kyr = {t_kyr[i] / t_sf:.2f} t_sf",
                       s["density"][i], s["pressure"][i],
                       np.sqrt(s["velocity_x"][i] ** 2 + s["velocity_y"][i] ** 2 + s["velocity_z"][i] ** 2)))
    return frames, sc, case, smeta


def make_gif(case_dir: Path, sn_stride: int = 2, fps: int = 10) -> Path:
    frames, sc, case, smeta = _frames(case_dir, sn_stride)
    n_unit = sc["density_unit_g_per_cm3"] / (1.4 * M_H)
    v_unit = sc["velocity_unit_km_per_s"]
    L = sc["box_size_pc"]
    dens = [f[2] * n_unit for f in frames]
    temp = [f[3] / f[2] * 1.0e4 for f in frames]
    vel = [f[4] * v_unit for f in frames]
    allv = lambda arr, q: float(np.percentile(np.concatenate([a[::4, ::4].ravel() for a in arr]), q))
    norms = [LogNorm(max(allv(dens, 0.5), 1e-30), allv(dens, 99.9)),
             LogNorm(max(min(allv(temp, 0.5), 1e4) * 0.9, 1.0), max(allv(temp, 99.9), 2e4)),
             Normalize(0.0, allv(vel, 99.5))]
    labels = ["n_H [cm⁻³]", "T [K]", "|v| [km/s]"]
    cmaps = ["viridis", "inferno", "magma"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    ext = [0, L, 0, L]
    ims = []
    for ax, norm, lab, cm, data in zip(axes, norms, labels, cmaps, (dens, temp, vel)):
        im = ax.imshow(data[0].T, origin="lower", extent=ext, norm=norm, cmap=cm)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label=lab)
        ax.set(xlabel="x [pc]", ylabel="y [pc]")
        ims.append(im)
    title = fig.suptitle("")
    variant = {"revert": "Revert (Standard)", "kkb": "Klemmen + Kappe + Boden"}[case["cooling_variant"]]
    head = (f"n_H = {case['n_H']:g} cm⁻³, Ziel-M = {case['target_mach']:g}, {variant}, {case['cells']}³, "
            f"L = {L:.3g} pc")
    fig.tight_layout(rect=(0, 0, 1, 0.92))

    def update(i):
        phase, tlabel, *_ = frames[i]
        for im, data in zip(ims, (dens, temp, vel)):
            im.set_data(data[i].T)
        title.set_text(f"{head}\n{phase}: {tlabel}   (Mittelebene z = L/2)")
        return ims

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    out = case_dir / f"{case_dir.name}.gif"
    if out.exists():
        raise FileExistsError(out)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("case_dirs", type=Path, nargs="+")
    p.add_argument("--copy-to", type=Path, default=None)
    p.add_argument("--sn-stride", type=int, default=2)
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args(argv)
    for d in args.case_dirs:
        out = make_gif(d, args.sn_stride, args.fps)
        print(out, f"{out.stat().st_size / 1e6:.1f} MB", flush=True)
        if args.copy_to:
            args.copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, args.copy_to / out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
