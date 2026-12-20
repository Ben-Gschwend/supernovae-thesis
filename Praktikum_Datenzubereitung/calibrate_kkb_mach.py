"""dv-Kalibrierung der Machzahl mit Klemmen + Kappe + Boden (KKB) für Boxen L = 6 R_sf.

Nur turbulente Medien (keine Supernova), 128³, sonst wie ``run_training_test`` (TurbGen k = 2–6,
implizite Schure-Kühlung, CFL 1, t_end = 2, 33 Snapshots für die Machzahl-Zeitreihe).

  prepare <dir>                       – Fälle und Manifest anlegen (startet nichts)
  run <dir> [--max-parallel N]        – freie GPUs per autocvd (Runner aus run_training_test)
  analyze <dir> [--output-dir DIR]    – Fit M = a dv^b je Dichte, Interpolation in log n, Plot + JSON
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import run_training_test as rt

DENSITIES = (0.1, 1.0, 10.0, 100.0)
DVS = (0.5, 1.0, 2.0, 3.0, 4.0)
BOX_FACTOR = 6.0
CELLS = 128
WINDOW = (1.5, 2.0)


def prepare(base: Path) -> None:
    if (base / "manifest.json").exists():
        raise FileExistsError(f"{base}/manifest.json existiert bereits.")
    base.mkdir(parents=True, exist_ok=True)
    cases = []
    for n in DENSITIES:
        for dv in DVS:
            cid = f"nh{rt._tag(n)}_dv{rt._tag(dv)}_kkb_{CELLS}"
            c = rt.case_setup(n, 0.0, "kkb", CELLS, base, box_factor=BOX_FACTOR, dv=dv, case_id=cid)
            c["target_mach"] = None
            c["sn_command"] = None
            cases.append(c)
            Path(c["dir"]).mkdir(exist_ok=False)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "purpose": "dv-Kalibrierung KKB, Box 6 R_sf",
                "rsf_fit": rt.RSF_FIT, "box_factor": BOX_FACTOR, "medium": rt.MEDIUM,
                "variant_env": rt.VARIANT_ENV, "window_code_time": WINDOW, "cases": cases}
    (base / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    for c in cases:
        print(f"{c['id']:22s} L={c['box_pc']:7.2f} pc  n·L={c['n_H'] * c['box_pc']:8.1f}  dv={c['driving_velocity']}")
    print(f"{len(cases)} Medien vorbereitet in {base}")


def _mach_series(path: Path):
    z = np.load(path)
    lay = json.loads(str(z["metadata_json"]))["state_layout"]
    out = []
    for a in z["states"]:
        rho, p = a[lay["density_index"]], a[lay["pressure_index"]]
        v = np.sqrt(sum(a[lay[f"velocity_{q}_index"]] ** 2 for q in "xyz"))
        out.append(float((v / np.sqrt(5.0 / 3.0 * p / rho)).mean()))
    return np.asarray(z["time_points"]), np.asarray(out)


def analyze(base: Path, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest = json.loads((base / "manifest.json").read_text())
    data = {}
    for c in manifest["cases"]:
        f = Path(c["dir"]) / "medium.npz"
        if not f.exists():
            print("fehlt:", c["id"]); continue
        t, m = _mach_series(f)
        w = (t >= WINDOW[0]) & (t <= WINDOW[1])
        data.setdefault(c["n_H"], []).append((c["driving_velocity"], float(m[w].mean()), float(m[w].std()), t, m))
    fits = {}
    for n, rows in sorted(data.items()):
        dv, M, s = (np.array([r[i] for r in rows]) for i in range(3))
        b, loga = np.polyfit(np.log(dv), np.log(M), 1, w=1 / np.maximum(s, 0.02))
        fits[n] = (float(np.exp(loga)), float(b))
    ns = np.log10(sorted(fits))
    def dv_for(n, M):
        x = np.log10(n)
        la = np.interp(x, ns, [np.log(fits[k][0]) for k in sorted(fits)])
        b = np.interp(x, ns, [fits[k][1] for k in sorted(fits)])
        return float((M / np.exp(la)) ** (1 / b))
    table = {str(n): {"dv": [r[0] for r in data[n]], "mach": [r[1] for r in data[n]], "std": [r[2] for r in data[n]],
                      "a": fits[n][0], "b": fits[n][1]} for n in sorted(data)}
    check = {f"{n:g}": {f"{M:g}": dv_for(n, M) for M in (0.5, 1.0, 1.5, 2.0)} for n in (0.1, 0.3, 1, 3, 10, 30, 100)}
    output_dir.mkdir(parents=True, exist_ok=True)
    out = {"source": str(base), "box_factor": BOX_FACTOR, "window_code_time": WINDOW,
           "method": "M = Volumenmittel |v|/c_s; Fit M = a dv^b je n_H (Gewicht 1/max(std,0.02)); a,b linear in log10 n_H",
           "per_density": table, "dv_for_mach_examples": check}
    (output_dir / "kkb_mach_calibration.json").write_text(json.dumps(out, indent=2) + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(data)))
    for col, (n, rows) in zip(cols, sorted(data.items())):
        for dv, M, s, t, m in rows:
            ax[0].plot(t, m, color=col, lw=0.5 + 0.4 * dv)
        ax[0].plot([], [], color=col, label=f"{n:g} cm⁻³")
        dv, M, s = (np.array([r[i] for r in rows]) for i in range(3))
        ax[1].errorbar(dv, M, yerr=s, fmt="o", color=col, capsize=3,
                       label=f"{n:g} cm⁻³: M = {fits[n][0]:.2f} dv$^{{{fits[n][1]:.2f}}}$")
        x = np.linspace(0.4, 4.2, 100); ax[1].plot(x, fits[n][0] * x ** fits[n][1], color=col, lw=1)
    ax[0].axvspan(*WINDOW, color="0.9", zorder=0)
    ax[0].set(xlabel="Codezeit", ylabel="Machzahl (Volumenmittel)", title="KKB-Medien, Box 6 R_sf, 128³")
    ax[1].axhspan(0.5, 2.0, color="0.93", zorder=0)
    ax[1].set(xlabel="dv (Codeeinheiten)", ylabel="Machzahl (Mittel t = 1,5–2)", title="Kalibrierung M(dv)")
    for a in ax: a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(output_dir / f"kkb_mach_calibration.{e}", dpi=140)
    print(json.dumps({k: v for k, v in out.items() if k != "per_density"}, indent=1))
    for n in sorted(fits):
        print(f"n={n:g}: a={fits[n][0]:.3f} b={fits[n][1]:.3f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare").add_argument("output_dir", type=Path)
    r = sub.add_parser("run"); r.add_argument("output_dir", type=Path); r.add_argument("--max-parallel", type=int)
    a = sub.add_parser("analyze"); a.add_argument("output_dir", type=Path)
    a.add_argument("--plot-dir", type=Path, default=Path(__file__).resolve().parent / "kkb_mach_calibration_20261220")
    args = p.parse_args(argv)
    if args.command == "prepare":
        prepare(args.output_dir)
    elif args.command == "run":
        rt.run(args.output_dir, CELLS, args.max_parallel)
    else:
        analyze(args.output_dir, args.plot_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
