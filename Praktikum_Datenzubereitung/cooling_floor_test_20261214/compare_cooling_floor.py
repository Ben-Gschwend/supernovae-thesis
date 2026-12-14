"""Auswertung des Floor-Tests: Medium (Revert gegen Klemmen) und Sedov 64³/128³ bei 100 cm⁻³."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parent
G = 5 / 3
MEDIA = {"Revert (Standard)": P / "mach_turbgen_solenoidal_implicit_cfl1_t2_20261119/nh10p0_dv1p5.npz",
         "Klemmen + 30 %-Kappe": HERE / "medium_nh10_dv1p5_clamp.npz"}
SEDOV = {64: (P / "sedov_scaled_shell_formation_20261209_grid64/nh100_schure_supernova.npz",
              HERE / "sedov_nh100_64_clamp_supernova.npz"),
         128: (P / "sedov_scaled_shell_formation_20261209_2p5x/nh100_schure_supernova.npz",
               HERE / "sedov_nh100_128_clamp_supernova.npz")}


def medium_series(path):
    z = np.load(path)
    lay = json.loads(str(z["metadata_json"]))["state_layout"]
    s = z["states"]
    rho, p = s[:, lay["density_index"]], s[:, lay["pressure_index"]]
    v2 = sum(s[:, lay[f"velocity_{c}_index"]] ** 2 for c in "xyz")
    cs = np.sqrt(G * p / rho)
    T = p / rho  # = 1 bei 10⁴ K (Skalierung μ = 0,61)
    return {"t": z["time_points"], "mach": (np.sqrt(v2) / cs).mean(axis=(1, 2, 3)),
            "T_med": np.median(T, axis=(1, 2, 3)), "T_p95": np.percentile(T.reshape(len(T), -1), 95, axis=1),
            "rho_std": np.std(np.log(rho), axis=(1, 2, 3)), "final_T": T[-1].ravel(), "final_rho": rho[-1].ravel()}


def main():
    med = {k: medium_series(v) for k, v in MEDIA.items()}
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
    for (lab, d), c in zip(med.items(), ("C0", "C3")):
        ax[0].plot(d["t"], d["mach"], "-o", ms=3, color=c, label=lab)
        ax[1].plot(d["t"], d["T_med"], "-", color=c, label=f"{lab}: Median")
        ax[1].plot(d["t"], d["T_p95"], "--", color=c, label=f"{lab}: 95-%-Quantil")
        ax[2].plot(d["t"], d["rho_std"], "-", color=c, label=lab)
        ax[3].hist(np.log10(d["final_T"]), bins=120, histtype="step", color=c, density=True, label=lab)
    ax[0].set(xlabel="Codezeit", ylabel="Machzahl (räuml. Mittel, lokal)", title="Machzahl, 10 cm⁻³, dv = 1,5, Box 100 pc")
    ax[1].set(xlabel="Codezeit", ylabel="P/ρ  (1 ≙ 10⁴ K)", title="Temperatur (∝ P/ρ)", yscale="log")
    ax[2].set(xlabel="Codezeit", ylabel="σ(ln ρ)", title="Dichteschwankung")
    ax[3].set(xlabel="log₁₀(P/ρ) im Endzustand", ylabel="Häufigkeit", title="Temperaturverteilung Endzustand", yscale="log")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"cooling_floor_medium.{ext}", dpi=140)

    out = {"medium": {}, "sedov": {}}
    for lab, d in med.items():
        t = d["t"]; w = (t >= 1.5) & (t < 1.99)
        out["medium"][lab] = {"mach_mean_t1p5_1p95": float(d["mach"][w].mean()), "mach_std": float(d["mach"][w].std()),
                              "mach_final": float(d["mach"][-1]), "T_median_t1p5_1p95": float(d["T_med"][w].mean()),
                              "T_median_final": float(d["T_med"][-1]), "sigma_lnrho_t1p5_1p95": float(d["rho_std"][w].mean())}
    for res, (a, b) in SEDOV.items():
        za, zb = np.load(a), np.load(b)
        ha, hb = za["hot_gas_mass_msun"], zb["hot_gas_mass_msun"]
        sa, sb = (json.loads(str(z["metadata_json"]))["shell_formation"] for z in (za, zb))
        i = sa["snapshot_index"]
        out["sedov"][str(res)] = {"revert": sa, "clamp": sb,
                                  "max_rel_diff_hot_mass_until_tsf": float(np.max(np.abs(hb[:i + 1] - ha[:i + 1]) / ha[:i + 1])),
                                  "max_rel_diff_hot_mass_all": float(np.max(np.abs(hb - ha) / ha))}
    (HERE / "cooling_floor_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
