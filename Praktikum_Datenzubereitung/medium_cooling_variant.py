"""Startet das Original-Mediumskript des Mach-Sweeps mit geänderter Floor-Behandlung der Kühlung.

Aufruf mit dem Originalcode im PYTHONPATH (Overlay vor astronomix-fd-riemann), Argumente wie bei
``anfangsmedium.py`` des Overlays. Die Kühlparameter werden wie in
``measure_homogeneous_shell_formation.py`` über Umgebungsvariablen gesetzt:
``ASTRO_COOLING_CLAMP_TO_FLOOR=1`` und ``ASTRO_COOLING_MAX_FRACTION=0.3``. Ohne sie läuft der
astronomix-Standard (Revert). Die gewählten Werte stehen in ``<output>.cooling_override.json``
(das Overlay-Skript selbst wird nicht verändert).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from Praktikum_Datenzubereitung import anfangsmedium as original  # Overlay-Version

OVERRIDE = {}
if os.environ.get("ASTRO_COOLING_CLAMP_TO_FLOOR", "") != "":
    OVERRIDE["clamp_to_floor"] = os.environ["ASTRO_COOLING_CLAMP_TO_FLOOR"].strip().lower() in ("1", "true", "yes")
if os.environ.get("ASTRO_COOLING_MAX_FRACTION", "") != "":
    OVERRIDE["max_cooling_fraction"] = float(os.environ["ASTRO_COOLING_MAX_FRACTION"])

_build = original.build_schure2009_cie_cooling


def _build_with_override(*args, **kwargs):
    config, params = _build(*args, **kwargs)
    params = params._replace(**OVERRIDE)
    print(f"Kühlparameter: clamp_to_floor={params.clamp_to_floor}, "
          f"max_cooling_fraction={params.max_cooling_fraction}", flush=True)
    return config, params


original.build_schure2009_cie_cooling = _build_with_override

if __name__ == "__main__":
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    original.main()
    sidecar = output.with_suffix(".cooling_override.json")
    sidecar.write_text(json.dumps({"override": OVERRIDE, "argv": sys.argv,
                                   "overlay_module": original.__file__}, indent=2) + "\n")
