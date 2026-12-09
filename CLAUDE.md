@AGENTS.md

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Die Projektregeln (Deutsch als Arbeitssprache, GPU-/Startfreigaben,
Protokollpflicht, kein Commit/Push ohne Auftrag) stehen in `AGENTS.md` und
gelten vollständig. Hier nur ergänzende technische Orientierung.

## Einstiegsreihenfolge

1. `KONTEXT_FUER_NEUEN_CHAT.md` – kompakter aktueller Stand und laufende Batches.
2. `Praktikum_Datenzubereitung/README.md` – Laufpfade und Startkommandos.
3. `ARBEITSPROTOKOLL.md` – vollständige Chronologie (nur anhängen).
4. Das `manifest.json` des jeweiligen Batchverzeichnisses – maßgeblich für
   Laufstatus, Parameter und Ergebnisse.

## Umgebung und Ausführung

- Interpreter: `/export/home/bgschwen/micromamba/envs/pde/bin/python`
  (Pinning in `Praktikum_Datenzubereitung/requirements_pde_gpu.txt`:
  `astronomix==0.6.6`, `jax[cuda12]`, `autocvd`, `plotly`).
- Neuere Skripte sind Paketmodule mit relativen Importen und werden aus dem
  Projekt-Hauptverzeichnis per `-m` gestartet:
  `python -u -m Praktikum_Datenzubereitung.<modul> ...`.
  Ausnahme: das alte `Supernovae_2D.py` wird direkt aus
  `Praktikum_Datenzubereitung/` gestartet.
- CPU erzwingen: `JAX_PLATFORMS=cpu`; GPU-Läufe: `JAX_PLATFORMS=cuda,cpu`,
  GPU-Auswahl immer über `autocvd` (wartet auf eine freie GPU, reserviert sie
  aber nicht).
- Gefahrlos prüfbar: `--dry-run` bei `run_training_dataset` und
  `calibrate_mach_forcing`; `run_homogeneous_supernova_sweep prepare` /
  `prepare-scaled` erzeugen nur Eingaben und Manifest, erst `run` rechnet.
- Es gibt keine Testsuite, keinen Linter und keinen Build-Schritt.
  Verifikation erfolgt über Dry-Runs, Manifestprüfung und
  Plausibilitätsauswertungen.

## Architektur (`Praktikum_Datenzubereitung/`)

Zweiphasiges Experiment, jede Phase als eigenständiger CLI-Prozess, der
`.npz` mit `primitive_state` plus JSON-Metadaten schreibt:

- **Phase 1 – Medium:** `anfangsmedium.py` erzeugt aus homogenem Gas mit
  turbulenter Forcierung (TurbGen/OU) und optionalem Cooling ein
  turbulentes Anfangsmedium.
- **Phase 2 – Supernova:** `supernovae_turbolenz.py` lädt das Medium,
  rekonstruiert Skalierung und Cooling aus dessen Metadaten und bringt die
  Explosionsenergie als Tanh-geglättetes thermisches Profil ein.
- **Gemeinsame Physik:** `physikalische_einheiten.py` (`PhysicalScaling`:
  Umrechnung pc/kyr/cm⁻³ ↔ Codeeinheiten) und `physikalische_cooling.py`
  (Schure-2009-CIE-Cooling-Tabelle).
- **Runner/Orchestrierung:** `run_training_dataset.py` (serielle
  Medium+Supernova-Paare aus `training_dataset_config.example.json`, liefert
  auch `_supernova_is_usable`/`_write_manifest`), `calibrate_mach_forcing.py`
  (nur Medien, Machzahl-Messung), `run_turbgen_cfl_repeats.py`,
  `run_supernovae_on_calibration_media.py`,
  `run_homogeneous_supernova_sweep.py` (Subcommands `prepare`,
  `prepare-scaled`, `run`; parallel, eine GPU pro Fall).
- **Originalcode-Pfad:** `run_homogeneous_supernova_sweep.py` ruft nicht die
  aktuelle Arbeitskopie auf, sondern den gesicherten Mach-Sweep-Stand unter
  `.venv/mach-sweep-original/` (Overlay-Skript + lokal ergänzter
  Astronomix-Baum `astronomix-fd-riemann`) und speichert Quell-Hashes im
  Manifest. Änderungen an `supernovae_turbolenz.py` wirken daher nicht auf
  diesen Sweep. Diagnosen (Schockradius, Heißgasmasse) kommen aus
  `measure_homogeneous_shell_formation.py`.
- **Auswertung/Plots:** `plot_*.py`, `Supernova_plot*.py`,
  `compare_sedov_profiles.py` mit analytischer Referenz aus
  `sedov_analytic.py`.
- **Historische Einzelskripte:** `Supernovae_1D/2D/3D.py`,
  `Supernovae_3D_turbulent.py`, `supernovae_v2.py` – frühe Sedov-Tests.

## Ausgaben und Konventionen

- Jeder Batch liegt in einem eigenen datierten Verzeichnis
  (`<name>_YYYYMMDD[_retryN|_2p5x]/`) mit `manifest.json`, Eingaben, Logs
  und Ergebnissen. Neue Läufe bekommen ein neues Verzeichnis; vorhandene
  Ausgaben werden nicht überschrieben (Skripte hängen `_1`, `_2`, … an).
- Ergebnisdateien (`.npz`, `.gif`, `.log`, `.png`, `.csv`, `.html`, `.mp4`)
  und `mach_calibration*/` sind per `.gitignore` ausgeschlossen. Eine
  einzelne 128³-Snapshot-NPZ kann ~1 GB groß sein.
- `backups/` enthält verschlüsselte Sicherungen lokaler Dateien; `/config/`
  ist lokaler Anwendungszustand – beides nicht anfassen.
