# Projektübergabe Astro-Ai-Lab

**Stand 09.12.2026.** Diese Datei ist eine kompakte Übergabe für einen neuen Chat. Für die vollständige Chronologie `ARBEITSPROTOKOLL.md`, für dauerhafte Arbeitsregeln `AGENTS.md` und für Laufhinweise `Praktikum_Datenzubereitung/README.md` lesen.

**Gemeinsame Nutzung durch Codex und Claude:** Diese Dateien sowie die
Batchmanifeste sind die gemeinsame Projektquelle. Nach jeder wesentlichen
Änderung, Prüfung, Auswertung, Entscheidung oder Statusänderung ist das
`ARBEITSPROTOKOLL.md` chronologisch zu ergänzen. Diese Übergabe ist bei
Änderungen des aktuellen Stands, der nächsten Schritte oder offener
Entscheidungen ebenfalls aktuell zu halten. Bestehende Änderungen anderer
Assistenten bleiben erhalten; keine Geheimnisse dokumentieren. Fakten,
Annahmen, Vorschläge und offene Punkte klar unterscheiden.

## Projektziel

Mit `astronomix` 3D-Supernovae in turbulenten interstellaren Medien simulieren und später konsistente Anfangs-/Endzustandspaare für ein U-Net erzeugen. Die Simulationen sollen numerisch gültig, physikalisch interpretierbar und transparent mit den späteren Modellvorhersagen vergleichbar sein.

## Aktueller Simulationsstand

### Sieben homogene Läufe mit dichteabhängigen Boxen

- Dichten 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³. Je ein Lauf mit implizitem Schure-2009-CIE-Cooling, 10⁵¹ erg, 128³ Zellen und Original-FD-Riemann bei CFL 0,1. Die Boxseitenlänge beträgt `4 R_sf`, die Endzeit `1,25 t_sf`. Die erste Runde nutzt Literaturabschätzungen.
- Die nominalen Tanh-Einbringungsradien betragen 3,000 / 3,000 / 2,825 / 1,437 / 1,074 / 0,546 / 0,408 pc. Der Diagnosepfad ermittelt den Schockradius aus radial gemittelter 3D-Dichte und die Schalenbildungszeit aus dem Maximum der Heißgasmasse oberhalb von 20.000 K.
- Am 09.12.2026 um 11:45 Uhr MEZ wurden alle sieben Fälle mit Nutzerfreigabe parallel auf `compgpu1` gestartet. `autocvd` wies ihnen in Dichtefolge die GPUs 3 bis 9 zu. Die Zellij-Sitzung heißt `codex-chat`, das Pane `terminal_3` (`sedov-7-scaled`). Maßgeblich für den aktuellen Fortschritt und die Ergebnisse ist das [Batchmanifest](Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/manifest.json).

- **Stand 09.12.2026, ca. 16:40 MEZ:** Erster Batch (1,25 `t_sf`) laut Manifest vollständig (7/7). 2,5-`t_sf`-Batch `..._2p5x`: 6/7 fertig; 0,1 cm⁻³ wurde um 16:30 MEZ bei 93 % extern beendet (ohne Ergebnis, Manifest `aborted`) und wird auf Nutzerentscheidung nicht neu gestartet.
- **Stand 09.12.2026, 17:15 MEZ:** `..._2p5x_inj4cells` (0,1 und 0,5 cm⁻³) abgeschlossen und gültig. Einheitlicher 4-Zellen-Datensatz für 2,5 `t_sf` = `..._2p5x` (1–100) + `..._2p5x_inj4cells` (0,1; 0,5). Punkte-Fit-GIF: `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells.gif` (Skript `fit_shock_radii.py`). Späte Steigung einheitlich ≈ 0,26; kein Stallradius bis 2,5 `t_sf`.
- **Gemessene Schalenbildung (4-Zellen-Datensatz, 2,5 `t_sf`):** `R_sf ≈ 18,4 pc · n^−0,437`, `t_sf ≈ 26,0 kyr · n^−0,598` (Plot `…_2p5x_inj4cells/shell_formation_vs_density.png` zeigt seit 09.12. den Sedov–Taylor-Radius bei `t_sf`: 18,3 pc · n^−0,439; gemessener Radius weicht ≤ 2,3 % ab). Exponenten wie KO15 numerisch (−0,43 / −0,59), Vorfaktoren ≈ 0,83 / 0,65 davon.
- **256³-Gitterstudie (09.12.2026, wartend):** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid256/nh*/` (je Dichte eigenes Manifest). Runner mit `run --wait-for-gpu` warten per `autocvd` auf eine völlig freie GPU: 0,1→compgpu7, 0,5→compgpu8, 1→compgpu9, 5→compgpu10, 10→compgpu11 (H100), 50→compgpu12 (H200), 100→compgpu14. **Nicht erneut starten**; Status im jeweiligen Manifest und `.claim` (Host/GPU des übernehmenden Knotens). **Abgeschlossen 22:33 MEZ, alle 7 gültig.** Ergebnis vorläufig: t_sf konvergiert bei 0,5–5 cm⁻³ (128→256 ≤ 7 %), nicht bei 10–100 cm⁻³ (12–18 %); 0,1 schwankt ±3 %. Tabelle im Arbeitsprotokoll 09.12.2026. Endauswertung erledigt (`plot_grid_convergence.py`, Ausgaben in `Praktikum_Datenzubereitung/grid_convergence_20261209/`): R(t) konvergiert für alle Dichten gegen Sedov-Taylor (R/R_ST 1,04 → 1,02 → 1,01), R_sf auf ≤ 6 % → 128³ genügt für die Boxwahl; t_sf konvergiert bei n_H ≳ 10 cm⁻³ auch mit 256³ nicht (grobes Gitter kühlt früher). Offene Entscheidung: Welche Genauigkeit für t_sf nötig ist; offener Prüfpunkt: Kühlkonvention vs. KO15-Faktor 0,65. Wartemechanismus: `run --wait-for-gpu`, nur der erste Knoten übernimmt (`.claim`). 256³ passt nicht auf TITAN Xp (OOM-Test), braucht auf A100 ≈ 8,3 GB.
- **Geplante Auswertung nach Abschluss von 256³ (Nutzerentscheidung 09.12.2026):** Konvergenz von t_sf und R_sf über 64³/128³/256³ sowie zusätzlich die relative Abweichung von R(t) gegenüber Sedov-Taylor für t < t_sf je Auflösung (erwartet: Konvergenz gegen kleinen Rest aus Cooling-Verlust und endlicher Einbringung). Sedov-Taylor ist kein Grenzwert für t_sf (kein Cooling). Erst nach 256³ durchführen.
- **Kernergebnis Gitterstudie (vom Nutzer als wichtig markiert, 10.12.2026):** Mit steigender Auflösung nähern sich die Simulationen der Sedov–Taylor-Lösung an: R/R_ST in der Sedov-Phase (0,5–1 t_sf) 1,043 → 1,022 → 1,010 für 64³ → 128³ → 256³ (Halbierung pro Verdopplung, dichteunabhängig); Dichtefits gemessen/Sedov–Taylor fallen bei 256³ zusammen (18,6 pc · n^−0,428). Plots: `Praktikum_Datenzubereitung/grid_convergence_20261209/`.
- **t_sf-Konvergenzanalyse (10.12.2026, `analyze_tsf_convergence.py`):** Mit Parabel-t_sf konvergiert 0,1 cm⁻³ (±0,5 %), 0,5–1 cm⁻³ mit p ≈ 1–2 (256³ auf 1–3 %), 5 cm⁻³ p ≈ 1 (≈ 7 %), 10–100 cm⁻³ nicht im asymptotischen Bereich (Fehler ≥ 15–20 %). Hypothese: höhere Schocktemperatur bei t_sf (bis 3,9·10⁶ K) → numerische Überkühlung gewichtiger. Offener Vorschlag: 384³ für 10/50/100 cm⁻³ auf A100 (Freigabe nötig).
- **Kompakte Nutzernotizen:** `NOTIZEN.md` im Hauptverzeichnis (vom Nutzer gewünscht, 10.12.2026); neue Notizen dort nummeriert anhängen.
- **Knotenregel:** `compgpu13` ist bis 11.12.2026 reserviert – dort nichts starten. Belegte GPUs (mit Prozessen) nie nutzen.
- **Gitterstudie (ab 09.12.2026):** 64³-Batch `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid64` (7 Dichten, 1,5 `t_sf`, Einbringung/Glättung in pc wie 128³ = 2/1 Zellen, 72 Snapshots) abgeschlossen (18:56 MEZ, ≈ 3 min). Ergebnis: t_sf bei 64³ 3–18 % früher als bei 128³, Radien meist zellgenau gleich → 128³ gegenüber 64³ nicht konvergiert; 256³ nötig. 128³ = bestehende Läufe `..._2p5x` + `..._2p5x_inj4cells`. 256³: Speichertest auf TITAN Xp offen (Schätzung ≈ 13–14 GB > 12 GB); auf A100/H100/H200 sicher machbar, aber dort derzeit keine freien GPUs. 512³ auf einer GPU nicht machbar.
- **Langer Batch 10 `t_sf` – ABGEBROCHEN 09.12.2026 18:52 MEZ auf Nutzerwunsch (Stallradius vorerst nicht benötigt; Manifest `aborted`). Frühere Angaben:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x`, 7 Dichten, `L = 4 R_sf`, 128³, 4/2 Zellen, Schure implizit, CFL 0,1, 480 Snapshots (vom Nutzer bestätigt, gleicher Snapshot-Abstand wie 2,5 `t_sf`), `--allow-boundary-contact`. Erwartet laut gemessener später Steigung kein Randkontakt (Endradius ≈ 86 % der Boxhälfte), adiabatisch wäre Kontakt ab ≈ 5,4 `t_sf`. Laufzeit geschätzt 3–9 h je Fall, ≈ 9–10 h parallel. Start nur nach GPU-Freigabe; Befehl in der README. Auswertung mit `fit_shock_radii --cut-at-boundary-contact`.
- **Neue Einbringungsregel (Nutzerentscheidung 09.12.2026):** Radius 4 Zellen = `R_sf/8`, Glättung 2 Zellen = `R_sf/16`, ohne 3-pc-Obergrenze (`prepare-scaled --injection-cells/--smoothing-cells`). Die bisherigen Batches weichen davon nur bei 0,1 und 0,5 cm⁻³ ab (1,6 bzw. 3,2 Zellen). Wiederholung dieser beiden Dichten mit 2,5 `t_sf` läuft seit 09.12.2026, 15:48 MEZ, mit Nutzerfreigabe in `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/` (0,1 → GPU 8, 0,5 → GPU 9, per `autocvd`, losgelöst per `setsid nohup`). Status im Manifest prüfen, nicht erneut starten.

### Turbulentes Medium und Machzahl-Sweep

- 20 Kombinationen: Dichte `0,1; 1; 10; 100 cm⁻³` × TurbGen-Antriebsgeschwindigkeit `dv = 1; 1,5; 2; 2,5; 3`.
- 3D-kartesisch, `128³` Zellen, Boxgröße `100 pc`, periodische Ränder, `γ=5/3`, Seed 42, Referenztemperatur `10⁴ K`.
- Solenoidale TurbGen-Forcierung, `k_min=2`, `k_max=6`, `k_driving=0,6`; FD-Riemann-Solver; Schure-2009-CIE-Cooling mit Temperaturboden `10⁴ K`.
- Hauptsweep mit CFL=1. Die drei ungültigen Mediumläufe bei Dichte `100 cm⁻³` und `dv=2; 2,5; 3` wurden mit CFL=0,1 wiederholt und waren gültig.
- `dv` ist die eingestellte Antriebsgeschwindigkeit in Codeeinheiten, keine Machzahl. Eine Codeeinheit entspricht bei dieser Referenzskalierung etwa `11,63 km/s`.
- Tabelle: räumlich gemittelte lokale Machzahl am Endzeitpunkt `t=2`. Sterne markieren die drei CFL=0,1-Wiederholungen.

| Dichte (cm⁻³) | dv=1 | dv=1,5 | dv=2 | dv=2,5 | dv=3 |
|---:|---:|---:|---:|---:|---:|
| 0,1 | 0,75 | 1,20 | 1,70 | 2,40 | 2,97 |
| 1 | 0,70 | 1,08 | 1,57 | 2,19 | 2,74 |
| 10 | 0,59 | 0,96 | 1,20 | 1,47 | 1,91 |
| 100 | 0,71 | 0,48 | 1,17* | 1,76* | 2,21* |

### Supernova-Phase

- Jeweils der gespeicherte Endzustand des turbulenten Mediums ist der Anfangszustand der Supernova-Phase.
- Einzel-Supernova mit `10⁵¹ erg`, Einbringungsradius `0,03` Codeeinheiten (bei 100-pc-Box etwa `3 pc`), Glättung über 2 Zellen, Dauer `Δt=0,1`.
- Während der Supernova-Phase ist die Forcierung ausgeschaltet; die Turbulenz stammt aus dem zuvor angetriebenen Medium.
- FD-Riemann-Solver, Schure-2009-CIE-Cooling implizit integriert, Astronomix-Standard-Positivitätsschutz/Redistribution.
- Hauptläufe mit CFL=1; ungültige Fälle wurden mit CFL=0,1 erfolgreich wiederholt. Insgesamt sind 20 gültige Mach-Sweep-Supernova-Fälle mit Projekt-GIFs dokumentiert.
- Die Supernova-NPZ-Ausgabe speichert derzeit zentrale z-Schnitte, keine vollständigen 3D-Endzustände. Diese müssen vor einem Trainingsdatensatz ergänzt werden. U-Net-Training ist noch nicht dokumentiert.

## Historischer homogener Schockradius-Dichtevergleich vom 08.12.2026

- Der Vorlauf verglich die Schockradius-Zeit-Kurven bei 0,1, 1, 10 und 100 cm⁻³, jeweils adiabatisch und mit implizitem Schure-2009-CIE-Cooling. Der Lauf mit Cooling dient dem radiativen Vergleich, der adiabatische Lauf der Sedov–Taylor-Referenz. Für die Folgebox wurde inzwischen `L = 4 R_sf` festgelegt.
- Für diese acht Läufe hat der Nutzer den **Originalcode des 20er-Mach-Sweeps** gewählt. Das Overlay mit `supernovae_turbolenz.py` und die damalige Astronomix-Installation wurden am 08.12.2026 von `compgpu14` nach `.venv/mach-sweep-original/` kopiert. Das Verzeichnis ist Git-ignoriert.
- Eingabe war jeweils homogenes, ruhendes Gas bei 10⁴ K, mit `rho_code=p_code=1` und fallspezifischer physikalischer Skalierung. Aus dem Mach-Sweep übernommen wurden 128³ Zellen in 100 pc, periodische Ränder, `γ=5/3`, FD-Riemann und der thermische Tanh-Eintrag von 10⁵¹ erg mit 3 pc nominalem Radius und zwei Glättungszellen. Der Batch verwendete 50 kyr, 120 Ausgaben und CFL 0,1. Die acht Fälle liefen auf je einer von `autocvd` ausgewählten GPU. Anfangsdateien und Laufstatus stehen unter `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/`.
- Die Sorge, dass der Eintrag bei dünner Dichte nur eine Zelle träfe, wurde anhand des Originalcodes geprüft. Das Tanh-Profil wird über alle Zellen normiert; bei gerader Zellzahl liegt das Zentrum zwischen acht Zellen. Auf den geplanten Boxen 100 / 178,3 / 237,8 pc liegen 208 / 32 / 8 Zellmittelpunkte innerhalb des nominalen 3-pc-Radius. Der größte Einzelzellanteil an der Gesamtenergie ist etwa 0,24 / 0,59 / 0,76 %, und 90 % der Energie liegen innerhalb 5,23 / 8,21 / 10,63 pc. Das Profil wird also nicht in eine Zelle konzentriert. Bei `smoothing-cells=2` wächst jedoch seine physikalische Breite mit Δx. Ein Auflösungsvergleich muss nominalen Radius und Glättungsbreite in pc konstant halten oder diese Änderung ausdrücklich als Einflussgröße behandeln. Diese Geometrieprüfung sagt nichts über Solverkonvergenz aus.
- Das alte GIF `sedov_1d128_3d128_comparison.gif` verglich die radiale 1D-Simulation, die kartesische 3D-Simulation und die analytische Lösung in Codeeinheiten. Es verwendete Anfangsdichte 1, Druck 10⁻⁴, Energie 1 und 60 Zeitpunkte bis `t=0,1`. Der analytische Verlauf liegt in `sedov_analytic_profiles.npz`.
- Die älteren Pilotdateien `supernovae_v2.py` und `supernovae_thermische_referenz.py` dienen dem Vergleich verschiedener Energie- beziehungsweise Impulseinbringungsmethoden. Für den homogenen Batch gilt der oben genannte Originalcode. Die CPU-Konfigurationsprüfung bestätigt die Initialisierung. Numerische Schockradien und ein Plot setzen fertige Läufe voraus.
- Der erste Parallelstart auf `compgpu1` brach am JAX-Fortschrittscallback ab. Der Runner nutzt beim Wiederholungslauf wieder die historische Backend-Auswahl `JAX_PLATFORMS=cuda,cpu`. Der Wiederholungslauf wurde in Zellij gestartet, Sitzung `codex-chat`, Pane `terminal_2` (`sedov-8-cooling-retry1`). GPU-Zuordnung und Abschlussstatus stehen im [Batchmanifest](Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/manifest.json).

## Cooling und Reproduktion des Mach-Sweeps

Die historischen Mediumläufe verwendeten implizites Schure-CIE-Cooling aus dem gesicherten Overlay. Das eingecheckte `anfangsmedium.py` verlangt bei Schure-CIE explizites Cooling. Für den homogenen Vergleich werden ruhende Anfangszustände direkt als NPZ erzeugt. Die Phase-2-Routine liest die Cooling-Option aus deren Metadaten.

## Aktuelle PDF

`Praktikum_Datenzubereitung/supernova_simulations_setup_2026-11-25.pdf` enthält das Setup und die obenstehende 20er-Machzahlmatrix. Die Zahlen in den Tabellenzellen sind End-Machzahlen; die `dv`-Spaltenüberschriften sind die TurbGen-Antriebsgeschwindigkeiten. Der PDF-Generator ist `make_supernova_setup_summary_pdf.py`.

## Regeln für die Weiterarbeit

- Keine Simulation, GPU-Auswertung, Inferenz oder Trainingsläufe durch den Assistant starten. Der Nutzer startet solche Läufe selbst und gibt nötigenfalls GPU und Freigabe an.
- Vorhandene Daten, Checkpoints, Logs, Manifeste und Plots nicht löschen oder überschreiben. Bestehende Nutzeränderungen erhalten.
- Vor jeder Code- oder Experimentänderung relevante README, Protokoll und betroffenen Code lesen. Wesentliche Schritte chronologisch an `ARBEITSPROTOKOLL.md` anhängen.
- Keine Commits, Pushes, Veröffentlichungen oder externen Nachrichten ohne ausdrücklichen Auftrag.

## Codex-Zugang über ChatGPT Desktop (2026-12-09)

- Für den ChatGPT-Desktopzugriff auf dieses entfernte Projekt ist die offizielle SSH-Verbindung vorgesehen: Desktop-App `Settings > Connections > SSH`, Host `compgpu1.iwr.uni-heidelberg.de`, Nutzer `pq`, danach `/export/home/bgschwen/supernovae-thesis` als Projektordner öffnen. Voraussetzung ist, dass SSH vom Desktop zum Server funktioniert und `codex` im Login-Shell-PATH liegt.
- Die separate Zellij-Sitzung `codex-desktop-chat` läuft im Projektverzeichnis, Codex CLI 0.175.0 in Pane `terminal_1`. Die Desktop-App muss SSH-Verbindung und Projektöffnung noch durchführen; ob die bestehende CLI-Konversation in der App auftaucht, ist offen. Sie kann stattdessen einen eigenen Chat am selben Remote-Projekt öffnen.
- `codex remote-control start` wurde wegen Sandbox-Schreibschutz auf `~/.codex/app-server-daemon/daemon.lock` nicht gestartet; dieser experimentelle Pairing-Pfad ist nicht der dokumentierte SSH-Projektweg.
- Auf ausdrücklichen Nutzerwunsch wurde am 14.12.2026 `codex remote-control start` außerhalb der Sandbox versucht. Es meldete einen bereits laufenden, nicht durch Codex verwalteten App-Server. `codex remote-control pair --json` erreichte den Pairing-Endpunkt, erhielt aber HTTP 403 „Multi-factor authentication required“; kein Pairing-Code ausgegeben. Nach MFA-Anmeldung erneut versuchen. Details stehen im Arbeitsprotokoll vom 14.12.2026.
- Details/Quelle im Arbeitsprotokoll-Eintrag vom 09.12.2026 „Codex-Chat in separater Zellij-Sitzung für ChatGPT Desktop vorbereitet“.

## Zentrale Dateien

- `AGENTS.md` – verbindliche Projekt- und Sicherheitsregeln.
- `ARBEITSPROTOKOLL.md` – vollständiges chronologisches Arbeitsprotokoll mit dem aktuellen Stand der Simulationen.
- `Praktikum_Datenzubereitung/README.md` – Lauf- und Datenaufbereitungshinweise.
- `Praktikum_Datenzubereitung/supernova_simulations_setup_2026-11-25.pdf` – kompakte Setup- und Machzahlübersicht.
- Batchmanifeste unter `Praktikum_Datenzubereitung/mach_turbgen_*` und `Praktikum_Datenzubereitung/supernova_*` enthalten Laufstatus und Messwerte.

## Vorgemerkte Ideen (nicht beauftragt)

- Sedov–Taylor-Referenz mit Cooling: Phasenmodell (Cioffi et al. 1988, PDS t^(2/7), MCS t^(1/4)), Dünnschalen-ODE oder 1D-Kugelsimulation mit derselben Kühltabelle. Details im Arbeitsprotokoll vom 09.12.2026.
- Ursache der konstanten Abweichung t_sf ≈ 0,65 · t_sf(KO15, Gl. 22) prüfen (Temperaturkonvention μ≈0,6 gegen KO15 1,27; Kühltabelle; Auflösung).


## Offener Kühlungsbefund (14.12.2026) – vor neuen Läufen beachten

- astronomix-Standard `CoolingParams.clamp_to_floor=False`: Eine Zelle, deren Kühlupdate unter den Floor (10⁴ K) fiele, wird in diesem Schritt **gar nicht** gekühlt. Bei starker Kühlung (n_H·L ≳ 1000 pc cm⁻³) bleibt warmes Gas dadurch künstlich warm; der auf t_end gekürzte letzte Schritt kühlt plötzlich (Machzahl-Sprung im gespeicherten Endzustand der 10-/100-cm⁻³-Media des 20er-Sweeps). Nachweis: Log/Energiezeitreihe `nh10p0_dv1p5` und CPU-Einzelzelltest `Praktikum_Datenzubereitung/mach_mapping_20261214/cooling_revert_test.py`. Einfluss auf die Gitterstudie (t_sf) offen. Details im Arbeitsprotokoll vom 14.12.2026.
- dv→Machzahl-Zuordnung: `Praktikum_Datenzubereitung/analyze_mach_calibration.py`, Ausgaben `mach_mapping_20261214/` (für 50/100 cm⁻³ vorläufig).
- **Ergebnis Floor-Test (14.12.2026, `Praktikum_Datenzubereitung/cooling_floor_test_20261214/`):** Klemmen (`clamp_to_floor=True`, `max_cooling_fraction=0.3`) ändert Sedov/t_sf bei 100 cm⁻³ (64³, 128³) praktisch nicht – Gitterstudie bleibt gültig. Im Medium (10 cm⁻³, 100 pc) dagegen Machzahl 0,75 → 1,22 und doppelte Dichteschwankung; mit Klemmen liegt ≈ 90 % des Gases unter 10⁴ K (keine Heizung). Floor-Behandlung und ggf. Heizung vor den Trainingsdaten festlegen. Umschalten per Umgebungsvariablen `ASTRO_COOLING_CLAMP_TO_FLOOR`, `ASTRO_COOLING_MAX_FRACTION` (`measure_homogeneous_shell_formation.py`, `medium_cooling_variant.py`).
- **Entscheidung Professor (14.12.2026, über den Nutzer):** Trainingsdaten ab n_H ≥ 10 cm⁻³ mit 256³ simulieren und auf 128³ heruntersampeln (gegen numerisches Overcooling); unter 10 cm⁻³ voraussichtlich 128³. 256³ braucht A100/H100/H200 (TITAN Xp OOM). Umsetzungsdetails und offene Punkte im Arbeitsprotokoll vom 14.12.2026.
- **Speicherort (Nutzerentscheidung 19.12.2026):** Neue große Ausgaben (Test-/Trainingsläufe) unter `/export/data/bgschwen/supernovae-thesis/`; Repository nur Manifeste/Logs/kleine Auswertungen. `/export/data/bgschwen/pdemu` (projektfremd) nicht anfassen.
