"""Use the original Phase 2 solver with lightweight 3D shock diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from astronomix._modules._cooling._cooling import get_effective_molecular_weights

from Praktikum_Datenzubereitung import supernovae_turbolenz as original

import cooling_variants  # liegt im selben Verzeichnis (Aufruf per Dateipfad)


HOT_GAS_TEMPERATURE_K = 2.0e4
SOLAR_MASS_G = 1.988409870698051e33
BOUNDARY_PRESSURE_TOLERANCE = 0.01

# Optionale Kühlvarianten (Klemmen, Kappe, Boden) über Umgebungsvariablen, siehe cooling_variants.py.
cooling_variants.patch_cooling_builder(original)


def _parse_full_state_args():
    """Eigene Zusatzoptionen vor dem Original-Parser aus sys.argv entfernen.

    --full-state-dir DIR    vollständige 3D-Zustände (float32, Felder wie primitive_state) als .npy speichern
    --full-state-every N    jeden N-ten aufgezeichneten Zeitpunkt speichern (Index 0 = Startzustand nach
                            der Einbringung, letzter Index = Endzeit; Standard 1)
    --full-state-downsample F  vor dem Speichern konservativ um Faktor F je Achse vergröbern
                            (Masse, Impuls, Gesamtenergie je F³ Zellen gemittelt; Standard 1 = aus)
    """
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--full-state-dir", type=Path, default=None)
    parser.add_argument("--full-state-every", type=int, default=1)
    parser.add_argument("--full-state-downsample", type=int, default=1)
    extra, rest = parser.parse_known_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    if extra.full_state_every < 1:
        raise ValueError("--full-state-every muss mindestens 1 sein.")
    if extra.full_state_downsample < 1:
        raise ValueError("--full-state-downsample muss mindestens 1 sein.")
    return extra


def conservative_downsample(state, layout, factor, gamma=5.0 / 3.0):
    """Primitiven Zustand (var, x, y, z) konservativ um ``factor`` je Achse vergröbern.

    Mittelt Masse, Impuls und Gesamtenergie über factor³ Zellen und rechnet zurück. Der Druck bleibt
    positiv, weil die kinetische Energie des Mittelwerts höchstens das Mittel der kinetischen Energie ist.
    """
    if factor == 1:
        return np.asarray(state, dtype=np.float32)
    a = np.asarray(state, dtype=np.float64)
    n = a.shape[1] // factor
    if a.shape[1] % factor or a.shape[1:] != (a.shape[1],) * 3:
        raise ValueError(f"Gitter {a.shape[1:]} nicht durch {factor} teilbar bzw. nicht kubisch.")
    block = lambda x: x.reshape(n, factor, n, factor, n, factor).mean(axis=(1, 3, 5))
    rho = a[layout["density"]]
    vel = [a[layout[f"velocity_{c}"]] for c in "xyz"]
    energy = a[layout["pressure"]] / (gamma - 1.0) + 0.5 * rho * sum(v * v for v in vel)
    rho_c = block(rho)
    vel_c = [block(rho * v) / rho_c for v in vel]
    p_c = (gamma - 1.0) * (block(energy) - 0.5 * rho_c * sum(v * v for v in vel_c))
    out = np.empty((a.shape[0], n, n, n), dtype=np.float32)
    out[layout["density"]], out[layout["pressure"]] = rho_c, p_c
    for c, v in zip("xyz", vel_c):
        out[layout[f"velocity_{c}"]] = v
    return out


def _record_snapshots(cells, hot_pressure_ratio, full_state_dir=None, full_state_every=1,
                      layout=None, downsample=1):
    coords = np.arange(cells, dtype=float) + 0.5 - cells / 2
    r_squared = coords[:, None, None]**2 + coords[None, :, None]**2 + coords[None, None, :]**2
    bins = np.sqrt(r_squared).astype(np.int32).ravel()
    bin_count = cells // 2
    cell_counts = np.bincount(bins)[:bin_count]
    device_bins = jnp.asarray(bins)
    records = []

    saved_states = []

    def store(time, plane, sums, hot_mass, face_delta, valid, *full):
        index = len(records)
        if full and index % full_state_every == 0:
            name = f"state_{index:04d}.npy"
            np.save(full_state_dir / name, conservative_downsample(full[0], layout, downsample))
            saved_states.append({"record_index": index, "time_code": float(time), "file": name})
        records.append((float(time), np.array(plane), np.array(sums),
                        float(hot_mass), float(face_delta), np.array(valid)))

    def record(time, state, variables):
        # Depending on boundary handling, the callback may include ghost cells.
        start = (state.shape[1] - cells) // 2
        inside = slice(start, start + cells)
        state = state[:, inside, inside, inside]
        rho = state[variables.density_index]
        pressure = state[variables.pressure_index]
        sums = jax.ops.segment_sum(rho.ravel(), device_bins, num_segments=bin_count)
        hot_mass = jnp.sum(jnp.where(pressure > hot_pressure_ratio * rho, rho, 0.0))
        face_delta = jnp.max(jnp.stack([
            jnp.max(jnp.abs(jnp.take(pressure, jnp.array([0, cells - 1]), axis=axis) - 1.0))
            for axis in range(3)
        ]))
        valid = jnp.stack([
            jnp.all(jnp.isfinite(state)), (jnp.min(rho) > 0) & (jnp.min(pressure) > 0),
        ])
        full = (state,) if full_state_dir is not None else ()
        jax.debug.callback(store, time, state[..., cells // 2], sums, hot_mass, face_delta, valid, *full,
                           ordered=True)

    return record, records, cell_counts, saved_states


def shock_radii(profiles, dx, search_floor):
    """Find the outward density drop of the compressed shell."""
    centers = (np.arange(profiles.shape[1]) + 0.5) * dx
    radii = np.full(profiles.shape[0], np.nan)
    for i, profile in enumerate(profiles):
        eligible = np.flatnonzero(
            (centers[:-1] >= search_floor) & np.isfinite(profile[:-1])
            & (profile[:-1] > 1.05) & np.isfinite(profile[1:]) & (profile[1:] > 0)
        )
        if not eligible.size:
            continue
        peak = eligible[np.argmax(profile[eligible])]
        outer = eligible[eligible >= peak]
        slope = (np.log(profile[outer + 1]) - np.log(profile[outer])) / dx
        candidate = np.argmin(slope)
        if slope[candidate] < 0:
            radii[i] = (outer[candidate] + 1) * dx
    return radii


def shell_formation(times, hot_mass, radii, face_delta, dx, box):
    if not np.isfinite(hot_mass).all() or hot_mass.max() <= 0:
        return {"status": "hot_mass_unavailable"}
    i = int(np.argmax(hot_mass))
    if not 0 < i < len(times) - 1 or hot_mass[i] <= max(hot_mass[0], hot_mass[-1]):
        return {"status": "peak_not_bracketed"}
    if np.any(face_delta[:i + 1] > BOUNDARY_PRESSURE_TOLERANCE):
        return {"status": "boundary_disturbed"}
    if not np.isfinite(radii[i]):
        return {"status": "shock_not_detected"}
    if radii[i] + 2 * dx >= box / 2:
        return {"status": "shock_near_box_boundary"}
    return {
        "status": "measured", "time_kyr": float(times[i]), "radius_pc": float(radii[i]),
        "hot_mass_msun": float(hot_mass[i]), "snapshot_index": i,
        "bracket_kyr": [float(times[i - 1]), float(times[i + 1])],
    }


def main():
    full_state = _parse_full_state_args()
    args = original._parse_args()
    if full_state.full_state_dir is not None:
        full_state.full_state_dir.mkdir(parents=True, exist_ok=False)
    primitive, medium = original._load_medium(args.input)
    config, params, variables, state, medium_time, energy, cooling, _, cooling_params, method = (
        original._build_phase_two(primitive, medium, args)
    )
    print(f"Kühlvariante: {cooling_variants.describe(cooling_params)}", flush=True)
    cells = primitive.shape[1]
    scaling = original._physical_scaling_from_metadata(medium)
    box = scaling.box_size_pc
    dx = box / cells
    radius_pc = args.explosion_radius * box
    smoothing_pc = args.smoothing_cells * dx
    mu, _, _ = get_effective_molecular_weights(
        cooling_params.hydrogen_mass_fraction, cooling_params.metal_mass_fraction
    )
    threshold = scaling.temperature_code_from_kelvin(HOT_GAS_TEMPERATURE_K) / mu
    layout = {name.removesuffix("_index"): int(i) for name, i in medium["state_layout"].items()}
    recorder, records, cell_counts, saved_states = _record_snapshots(
        cells, threshold, full_state.full_state_dir, full_state.full_state_every,
        layout, full_state.full_state_downsample)
    config = config._replace(return_snapshots=False, activate_snapshot_callback=True)
    config = cooling_variants.apply_floor(config)
    # Keep the cadence ceiling from the original full-snapshot path.
    params = params._replace(dt_max=min(params.dt_max, args.duration / args.num_snapshots))
    print(f"FD-Riemann: {cells}³, L={box:.4g} pc, dx={dx:.4g} pc, Cooling={cooling}, "
          f"E={energy * scaling.energy_unit_erg:.6g} erg", flush=True)
    final = original.time_integration(state, config, params, variables, snapshot_callable=recorder)
    final.block_until_ready()
    jax.effects_barrier()
    if len(records) < 2:
        raise RuntimeError("Die Simulation hat weniger als zwei Snapshots geliefert.")

    records.sort(key=lambda row: row[0])
    times, planes, sums, hot_mass, face_delta, flags = map(np.asarray, zip(*records))
    times_kyr = times * scaling.time_unit_myr * 1000
    profiles = sums / cell_counts
    cell_mass_msun = scaling.density_unit_g_per_cm3 * (scaling.length_unit_cm / cells)**3 / SOLAR_MASS_G
    hot_mass *= cell_mass_msun
    radii = shock_radii(profiles, dx, radius_pc + 2 * smoothing_pc)
    finite, positive = np.all(flags, axis=0).tolist()
    monotone = bool(np.isfinite(times).all() and np.all(np.diff(times) > 0))
    reached_end = bool(np.isclose(times[-1], args.duration, rtol=1e-5, atol=0))
    valid = finite and positive and monotone and reached_end
    shell = {"status": "invalid_simulation"}
    if valid:
        shell = (shell_formation(times_kyr, hot_mass, radii, face_delta, dx, box)
                 if cooling else {"status": "adiabatic"})
    diagnostics = {
        "physical_scaling": medium["physical_scaling"], "box_size": medium["box_size"],
        "num_cells": [cells] * 3, "z_index": cells // 2, "cfl": args.cfl,
        "solver_mode": "finite_difference", "fd_riemann": args.fd_riemann,
        "cooling": cooling, "cooling_model": medium.get("cooling_model"), "cooling_method": method,
        "cooling_floor_temperature_k": medium.get("cooling_floor_temperature_k"),
        "cooling_clamp_to_floor": bool(cooling_params.clamp_to_floor),
        "cooling_max_cooling_fraction": float(cooling_params.max_cooling_fraction),
        "cooling_variant": cooling_variants.describe(cooling_params),
        "injected_energy_erg": energy * scaling.energy_unit_erg,
        "explosion_radius_code": args.explosion_radius, "smoothing_cells": args.smoothing_cells,
        "hot_gas_temperature_k": HOT_GAS_TEMPERATURE_K,
        "boundary_pressure_tolerance": BOUNDARY_PRESSURE_TOLERANCE,
        "box_boundary_disturbed": bool(np.any(face_delta > BOUNDARY_PRESSURE_TOLERANCE)),
        "valid": valid, "shell_formation": shell,
        "validity_diagnostics": {"finite_states": finite, "positive_density_pressure": positive,
                                 "strictly_monotone_time_points": monotone, "reached_end_time": reached_end},
    }
    if not valid and not args.save_invalid:
        raise RuntimeError(f"Ungültiger Lauf: {diagnostics['validity_diagnostics']}")
    fields = {name.removesuffix("_index"): planes[:, index]
              for name, index in medium["state_layout"].items()}
    with args.output.open("xb") as file:
        np.savez_compressed(
            file, **fields, time_points=medium_time + times, local_time_points=times,
            time_kyr=times_kyr, radial_bin_centers_pc=(np.arange(profiles.shape[1]) + 0.5) * dx,
            radial_density=profiles, shock_radius_pc=radii, hot_gas_mass_msun=hot_mass,
            max_relative_boundary_pressure_change=face_delta,
            metadata_json=json.dumps(diagnostics, sort_keys=True),
        )
    if full_state.full_state_dir is not None:
        index = {"fields": {name.removesuffix("_index"): int(i) for name, i in medium["state_layout"].items()},
                 "dtype": "float32",
                 "shape": [len(medium["state_layout"])] + [cells // full_state.full_state_downsample] * 3,
                 "simulation_cells": cells, "downsample": full_state.full_state_downsample,
                 "downsample_method": "konservativ: Mittel von Masse, Impuls, Gesamtenergie je Block (gamma 5/3)",
                 "time_unit_kyr": scaling.time_unit_myr * 1000, "medium_time_code": float(medium_time),
                 "every": full_state.full_state_every, "num_records": len(records),
                 "states": [{**entry, "time_kyr": entry["time_code"] * scaling.time_unit_myr * 1000}
                            for entry in saved_states],
                 "cooling_variant": cooling_variants.describe(cooling_params)}
        (full_state.full_state_dir / "index.json").write_text(json.dumps(index, indent=1) + "\n")
        print(f"{len(saved_states)} vollständige Zustände in {full_state.full_state_dir}", flush=True)
    print(f"Gespeichert: {args.output}. Schalenbildung: {shell}")


if __name__ == "__main__":
    main()
