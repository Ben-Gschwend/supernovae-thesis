"""Startet das Original-Mediumskript des Mach-Sweeps mit geänderter Floor-Behandlung der Kühlung.

Aufruf mit dem Originalcode im PYTHONPATH (Overlay vor astronomix-fd-riemann), Argumente wie bei
``anfangsmedium.py`` des Overlays. Die Kühlparameter werden wie in
``measure_homogeneous_shell_formation.py`` über Umgebungsvariablen gesetzt:
``ASTRO_COOLING_CLAMP_TO_FLOOR=1``, ``ASTRO_COOLING_MAX_FRACTION=0.3`` und ``ASTRO_TEMPERATURE_FLOOR=1``
(siehe ``cooling_variants.py``). Ohne sie läuft der astronomix-Standard (Revert). Die gewählten Werte stehen in ``<output>.cooling_override.json``
(das Overlay-Skript selbst wird nicht verändert).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from Praktikum_Datenzubereitung import anfangsmedium as original  # Overlay-Version

import cooling_variants  # liegt im selben Verzeichnis (Aufruf per Dateipfad)

cooling_variants.patch_cooling_builder(original)
_time_integration = original.time_integration


def _time_integration_with_floor(initial_state, config, *args, **kwargs):
    print(f"Kühlvariante: {cooling_variants.describe(args[0].cooling_params if args else None)}", flush=True)
    return _time_integration(initial_state, cooling_variants.apply_floor(config), *args, **kwargs)


original.time_integration = _time_integration_with_floor

if __name__ == "__main__":
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    original.main()
    sidecar = output.with_suffix(".cooling_override.json")
    sidecar.write_text(json.dumps({"cooling_variant": cooling_variants.describe(), "argv": sys.argv,
                                   "overlay_module": original.__file__}, indent=2) + "\n")
