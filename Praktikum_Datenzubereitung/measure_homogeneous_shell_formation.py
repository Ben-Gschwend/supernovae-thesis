"""Use the original Phase 2 solver with lightweight 3D shock diagnostics."""

from __future__ import annotations

import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from astronomix._modules._cooling._cooling import get_effective_molecular_weights

from Praktikum_Datenzubereitung import supernovae_turbolenz as original


HOT_GAS_TEMPERATURE_K = 2.0e4
SOLAR_MASS_G = 1.988409870698051e33
BOUNDARY_PRESSURE_TOLERANCE = 0.01

# Optionale Floor-Behandlung der Kühlung (Test 14.12.2026). Ohne Umgebungsvariablen bleibt der
# astronomix-Standard (clamp_to_floor=False: Update verwerfen, wenn es unter den Floor fiele).
#   ASTRO_COOLING_CLAMP_TO_FLOOR=1     → auf den Floor klemmen
#   ASTRO_COOLING_MAX_FRACTION=0.3     → höchstens 30 % Temperaturabfall pro Schritt
COOLING_OVERRIDE = {
    key: value for key, value in (
        ("clamp_to_floor", os.environ.get("ASTRO_COOLING_CLAMP_TO_FLOOR")),
        ("max_cooling_fraction", os.environ.get("ASTRO_COOLING_MAX_FRACTION")),
    ) if value not in (None, "")
}
COOLING_OVERRIDE = {
    key: (value.strip().lower() in ("1", "true", "yes") if key == "clamp_to_floor" else float(value))
    for key, value in COOLING_OVERRIDE.items()
}
if COOLING_OVERRIDE:
    _build_cooling = original.build_schure2009_cie_cooling

    def _build_cooling_with_override(*args, **kwargs):
        config, params = _build_cooling(*args, **kwargs)
        return config, params._replace(**COOLING_OVERRIDE)

    original.build_schure2009_cie_cooling = _build_cooling_with_override


def _record_snapshots(cells, hot_pressure_ratio):
    coords = np.arange(cells, dtype=float) + 0.5 - cells / 2
    r_squared = coords[:, None, None]**2 + coords[None, :, None]**2 + coords[None, None, :]**2
    bins = np.sqrt(r_squared).astype(np.int32).ravel()
    bin_count = cells // 2
    cell_counts = np.bincount(bins)[:bin_count]
    device_bins = jnp.asarray(bins)
    records = []

    def store(time, plane, sums, hot_mass, face_delta, valid):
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
        jax.debug.callback(store, time, state[..., cells // 2], sums, hot_mass, face_delta, valid,
                           ordered=True)

    return record, records, cell_counts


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
    args = original._parse_args()
    primitive, medium = original._load_medium(args.input)
    config, params, variables, state, medium_time, energy, cooling, _, cooling_params, method = (
        original._build_phase_two(primitive, medium, args)
    )
    if COOLING_OVERRIDE:
        print(f"Kühlparameter überschrieben: {COOLING_OVERRIDE} → "
              f"clamp_to_floor={cooling_params.clamp_to_floor}, "
              f"max_cooling_fraction={cooling_params.max_cooling_fraction}", flush=True)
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
    recorder, records, cell_counts = _record_snapshots(cells, threshold)
    config = config._replace(return_snapshots=False, activate_snapshot_callback=True)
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
    print(f"Gespeichert: {args.output}. Schalenbildung: {shell}")


if __name__ == "__main__":
    main()
