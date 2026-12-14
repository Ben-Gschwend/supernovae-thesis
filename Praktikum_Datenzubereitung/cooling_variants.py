"""Optionale Varianten der Kühlung für den Originalcode des Mach-Sweeps (Stand 14.12.2026).

Gesteuert über Umgebungsvariablen; ohne sie bleibt der astronomix-Standard („Revert“:
``clamp_to_floor=False`` – ein Kühlupdate, das unter den Floor fiele, wird ganz verworfen).

  ASTRO_COOLING_CLAMP_TO_FLOOR=1  → auf den Floor klemmen statt verwerfen
  ASTRO_COOLING_MAX_FRACTION=0.3  → „Kappe“: höchstens 30 % Temperaturabfall pro Schritt
  ASTRO_TEMPERATURE_FLOOR=1       → „Boden“: zu Beginn jedes Schritts P ≥ P(ρ, T_floor) setzen,
                                    also Gas unter 10⁴ K (z. B. durch Expansion) wieder anheben

Der Boden nutzt den Einhängepunkt ``SimulationConfig.per_step_update`` und dieselbe
Floor-Temperatur und Molekulargewichte wie die Kühlung (``CoolingParams``). Er wirkt am
Schrittanfang; Zellen, die im letzten Schritt unter den Floor fallen, bleiben im gespeicherten
Endzustand stehen (geringe Restmenge).

Wird von ``measure_homogeneous_shell_formation.py`` und ``medium_cooling_variant.py`` importiert
(Aufruf per Dateipfad, Modul liegt im selben Verzeichnis).
"""

from __future__ import annotations

import os

import jax.numpy as jnp
from astronomix._modules._cooling._cooling import get_pressure_from_temperature


def _flag(name: str) -> bool | None:
    value = os.environ.get(name, "")
    return None if value == "" else value.strip().lower() in ("1", "true", "yes")


COOLING_OVERRIDE: dict = {}
if _flag("ASTRO_COOLING_CLAMP_TO_FLOOR") is not None:
    COOLING_OVERRIDE["clamp_to_floor"] = _flag("ASTRO_COOLING_CLAMP_TO_FLOOR")
if os.environ.get("ASTRO_COOLING_MAX_FRACTION", "") != "":
    COOLING_OVERRIDE["max_cooling_fraction"] = float(os.environ["ASTRO_COOLING_MAX_FRACTION"])
TEMPERATURE_FLOOR = bool(_flag("ASTRO_TEMPERATURE_FLOOR"))


def patch_cooling_builder(module) -> None:
    """Ersetzt ``module.build_schure2009_cie_cooling`` so, dass COOLING_OVERRIDE gesetzt wird."""
    if not COOLING_OVERRIDE:
        return
    build = module.build_schure2009_cie_cooling

    def build_with_override(*args, **kwargs):
        config, params = build(*args, **kwargs)
        return config, params._replace(**COOLING_OVERRIDE)

    module.build_schure2009_cie_cooling = build_with_override


def hard_temperature_floor(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
    """Per-Step-Update: Druck mindestens auf den Wert bei der Floor-Temperatur der Kühlung anheben."""
    cooling = params.cooling_params
    rho = primitive_state[registered_variables.density_index]
    pressure = primitive_state[registered_variables.pressure_index]
    minimum = get_pressure_from_temperature(
        rho, cooling.floor_temperature, cooling.hydrogen_mass_fraction, cooling.metal_mass_fraction
    )
    return primitive_state.at[registered_variables.pressure_index].set(jnp.maximum(pressure, minimum))


def apply_floor(config):
    """Gibt die Konfiguration mit hartem Boden zurück, falls ASTRO_TEMPERATURE_FLOOR gesetzt ist."""
    if not TEMPERATURE_FLOOR:
        return config
    if config.per_step_update is not None:
        raise RuntimeError("per_step_update ist bereits belegt – Boden nicht kombinierbar.")
    return config._replace(per_step_update=hard_temperature_floor)


def describe(cooling_params=None) -> dict:
    info = {"override_env": dict(COOLING_OVERRIDE), "hard_temperature_floor": TEMPERATURE_FLOOR}
    if cooling_params is not None:
        info.update(clamp_to_floor=bool(cooling_params.clamp_to_floor),
                    max_cooling_fraction=float(cooling_params.max_cooling_fraction),
                    floor_temperature_code=float(cooling_params.floor_temperature))
    return info
