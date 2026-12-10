# Supernovae-Thesis

Dieses Repository enthält die Simulations- und Datenaufbereitungsarbeiten für
die Supernovae-Praktikums- und Bachelorarbeitsprojekte.

## Struktur

- `Praktikum_Datenzubereitung/`: Simulationsskripte, Auswertung und
  Datenaufbereitung
- `compare_sedov_profiles.py`, `plot_3d_slices.py`, `sedov_analytic.py`:
  Vergleich und Analyse
- `ARBEITSPROTOKOLL.md`: chronologische wissenschaftliche Dokumentation

Virtuelle Umgebungen, Python-Caches und große Simulationsergebnisse werden
nicht in Git gespeichert. Die erzeugten `.npz`-, `.gif`-, `.log`-, `.png`-,
`.csv`-, `.mp4`- und `.html`-Dateien bleiben lokal beziehungsweise in einem
separaten Datenbereich.

Das verwendete Python-Environment liegt außerhalb des Repositories. Der
aktuelle CPU-Interpreter ist in `AGENTS.md` dokumentiert.

## Serielle Trainingsdatenläufe

`run_training_dataset.py` liest standardmäßig die Experimentliste aus einer
JSON-Konfiguration. Energie- und Dichtesweeps können beim Start die dortige
`runs`-Liste ersetzen. Beispiel für 3 Supernovaenergien und eine
Wasserstoffdichte von 0.1 bis einschließlich 100 cm⁻³ in 5er-Schritten:

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
-m Praktikum_Datenzubereitung.run_training_dataset \
--config Praktikum_Datenzubereitung/training_dataset_config.example.json \
--sweep-energy-e51 0.5 1 2 \
--sweep-nh-range 0.1 100 5 \
--dry-run
```

Der Dichtesweep enthält `0.1, 5.1, 10.1, ..., 95.1, 100`; der letzte
Abstand ist daher 4.9 cm⁻³. Zusammen mit den drei Energien entstehen 63
serielle Experimente. `--dry-run` zeigt die Befehle, startet aber keine
Simulationen. Vor dem echten Start `--dry-run` entfernen und die
`CUDA_VISIBLE_DEVICES`-Variable auf eine freie GPU setzen. Der aktuelle
Runner erzeugt pro Energie-Dichte-Paar ein eigenes Medium und anschließend
die zugehörige Supernova.

### Machzahl-Kalibrierung

`calibrate_mach_forcing.py` führt ausschließlich Mediumläufe aus und misst
den finalen Zustand. Zusätzlich speichert es die vollständigen Zustände für
alle Snapshot-Zeitpunkte in der NPZ-Datei. Diese Datei reicht für spätere
Plots: `plot_anfangsmedium.py` kann daraus ein Medium-GIF erzeugen und
`plot_mean_velocity.py` bei manuellem Aufruf einen Velocity-Zeitplot samt
Zeitreihen-CSV. Der Kalibrierungsrunner selbst erzeugt keine PNG-Plots und
keine einzelnen Velocity-CSV-Dateien. Er speichert weiterhin eine gemeinsame
Machzahl-CSV mit den Endwerten und das JSON-Manifest. Der Pilot kann über
`--forcing-amplitudes` und
`--densities` angepasst werden. Der Runner schreibt außerdem die finalen
Machzahl-Messwerte in einen gemeinsamen CSV-Bericht und den Laufstatus in ein
JSON-Manifest. Vorhandene Ausgaben werden nicht überschrieben. Bei 128³
Zellen und 32 Snapshots kann eine einzelne NPZ-Datei ungefähr 1,2 GB groß
werden; zwölf Läufe benötigen daher grob 14 GB für die Snapshot-Dateien.

Für eine reine Befehlsvorschau kann das Skript mit `--dry-run` ohne GPU
ausgeführt werden. Bei echten Läufen ruft es `autocvd` auf, wählt genau eine
GPU ohne laufenden Compute-Prozess und wartet standardmäßig unbegrenzt, wenn
keine verfügbar ist. Die Prüfung erfolgt alle 30 Sekunden. `autocvd` setzt
`CUDA_VISIBLE_DEVICES` im Kalibrierungsprozess; die seriellen Mediumläufe
erben diese Auswahl. Die Standardkonfiguration stammt aus
`training_dataset_config.example.json`, damit die numerischen Einstellungen
mit dem geplanten Trainingsdatensatz übereinstimmen. `--continue-on-error`
führt die restlichen Kombinationen auch dann aus, wenn ein Mediumlauf
scheitert; ungültige Rohdaten werden separat markiert und nicht in die
Machzahl-CSV übernommen.

Startbefehl für den Pilotlauf:

```bash
cd /export/home/bgschwen/supernovae-thesis
JAX_PLATFORMS=cuda,cpu \
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
-m Praktikum_Datenzubereitung.calibrate_mach_forcing \
--config Praktikum_Datenzubereitung/training_dataset_config.example.json \
--forcing-amplitudes 3 6 9 \
--densities 0.1 1 100 \
--continue-on-error
```

Beispiel für den erweiterten Snapshot-Lauf mit vier Dichten und drei
Forcing-Amplituden (12 serielle Läufe):

```bash
cd /export/home/bgschwen/supernovae-thesis
JAX_PLATFORMS=cuda,cpu \
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
-m Praktikum_Datenzubereitung.calibrate_mach_forcing \
--config Praktikum_Datenzubereitung/training_dataset_config.example.json \
--forcing-amplitudes 3 9 15 \
--densities 0.1 1 10 100 \
--output-dir Praktikum_Datenzubereitung/mach_calibration_snapshots \
--continue-on-error
```

`autocvd` benötigt `nvidia-smi`. Die erkannte freie GPU wird ausgewählt, aber
`autocvd` reserviert sie nicht über einen Scheduler; gleichzeitig gestartete
Jobs könnten daher in einem sehr kurzen Zeitfenster dieselbe GPU auswählen.

## Homogener Dichtevergleich mit dem Originalcode des Mach-Sweeps

Ziel ist eine geeignete physikalische Zellbreite Δx in pc pro Zelle je
Wasserstoffdichte. Der Schockradius in pc gegen die Zeit seit der Explosion
in kyr liefert die Längenskalen. Vier homogene, ruhende Medien mit Wasserstoffdichten von
0,1, 1, 10 und 100 cm⁻³ ergeben jeweils einen adiabatischen und einen
radiativen Lauf. Im radiativen Fall wird die Schure-2009-CIE-Kühlkurve
implizit integriert, mit einem Temperaturboden von 10⁴ K.

- Die Originalkopie liegt unter `../.venv/mach-sweep-original/`. Das
  Unterverzeichnis `fd_riemann_rerun_overlay` enthält den historischen
  Moduleinstieg `Praktikum_Datenzubereitung.supernovae_turbolenz`.
  `astronomix-fd-riemann` enthält die damalige Astronomix-Installation
  einschließlich ihrer lokalen Ergänzung für das ältere OU-Turbulenzmodell.
  Beim Start setzt der Runner das Overlay als Arbeitsverzeichnis und diese
  Installation auf `PYTHONPATH`. Beide Verzeichnisse wurden vom ursprünglichen
  Laufhost `compgpu14` gesichert und sind über `.venv` Git-ignoriert.
- Wie im Mach-Sweep sind das Gitter kartesisch mit 128³ Zellen, die Box
  100 pc groß, die Ränder periodisch und `γ=5/3`. Der Solver ist
  `FD_RIEMANN_IDEAL_GAS`. Forcierung und Magnetfelder sind aus.
  Die thermische Explosion im Boxzentrum hat 10⁵¹ erg. Ihr Tanh-Profil
  hat einen nominalen Einbringungsradius von 3 pc und eine Glättungsbreite
  von zwei Zellbreiten (1,5625 pc).
- Jedes Paar verwendet dieselben Anfangsfelder bei 10⁴ K. In Codeeinheiten
  sind Dichte und Druck jeweils 1, alle drei Geschwindigkeitskomponenten null.
  Die physikalische Skalierung verwendet eine mittlere Teilchenmasse von
  0,61 und eine Masse von 1,4 pro Wasserstoffkern, jeweils in Einheiten der
  Wasserstoffmasse. Der Druck skaliert linear mit der Wasserstoffdichte.

| Wasserstoffdichte (cm⁻³) | Massendichte (g/cm³) | Umgebungsdruck (dyn/cm²) |
|---:|---:|---:|
| 0,1 | 2,343 × 10⁻²⁵ | 3,169 × 10⁻¹³ |
| 1 | 2,343 × 10⁻²⁴ | 3,169 × 10⁻¹² |
| 10 | 2,343 × 10⁻²³ | 3,169 × 10⁻¹¹ |
| 100 | 2,343 × 10⁻²² | 3,169 × 10⁻¹⁰ |

Der Vergleich verwendet 50 kyr (rund 0,005947 Codezeiteinheiten), 120
Ausgabezeitpunkte und einheitlich CFL 0,1. Bei 0,1 cm⁻³ beträgt der
analytische Radius bei 50 kyr rund 37,76 pc. Die erste Boxfläche liegt
50 pc vom Explosionszentrum entfernt. Das analytische Radiusgesetz
`R ∝ (E/ρ₀)^(1/5) · t^(2/5)` beschreibt die starke adiabatische
Referenz. Frühe Zeitpunkte nahe dem Einbringungsradius und spätere
Abweichungen der radiativen Fälle sind bei der Interpretation zu prüfen.

Der Wiederholungslauf liegt unter `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/`.
Er enthält pro Fall eine Eingabe-NPZ mit `primitive_state` und
`metadata_json`, nach dem Start ein Log und nach einem erfolgreichen
Lauf eine Supernova-NPZ mit zentralen z-Schnitten. Das Manifest enthält
die Eingaben, die Quellprüfsummen, den Laufstatus und die tatsächlich
verwendete GPU. Die CPU-Konfigurationsprüfung hat für alle acht Eingaben
die Solverwahl, die Cooling-Einstellung und den Energieeintrag bestätigt.

Für einen neuen Batch den folgenden Befehl aus der Projektwurzel mit
einem frischen Ausgabeordner ausführen.

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -m \
  Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep prepare \
  Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_folgeversuch
```

Nach der Nutzerfreigabe für den Laufhost und die GPUs startet `run` jeden
vorbereiteten Fall auf einer eigenen freien GPU. `autocvd` prüft die
momentane Belegung. Das Manifest dokumentiert diese Zuordnung.
Der Runner setzt `JAX_PLATFORMS=cuda,cpu`, damit der GPU-Integrationslauf
den Fortschritt über den CPU-Callback ausgeben kann. Der erste Versuch
mit alleiniger CUDA-Auswahl ist im Ordner ohne `_retry1` dokumentiert.

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u -m \
  Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run \
  Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1
```

Zum früheren 128er-Vergleich gehören `supernova_1d_profiles_128cells.npz`,
`supernova_3d_radial_profiles_128cells.npz` und `sedov_analytic_profiles.npz`.
Die analytische Datei enthält `shock_radius` und `time_points` für die
frühere Referenz in Codeeinheiten. Für die neuen Läufe wird der numerische
Schockradius aus den gespeicherten Zuständen bestimmt.

### Zellbreite und Boxgröße für die Auflösungsstudie

Für den radiativen Fall wird die Zellbreite an der Größe der Supernova bei
Schalenbildung bemessen. Für homogene Medien mit 10⁵¹ erg liefert Gleichung
(8) von Kim und Ostriker die Abschätzung
`R_sf ≈ 22,6 pc × (n_H / cm⁻³)^−0,42`. Die Tabelle verwendet
`R_sf/10` als vorläufige Referenz für feinere Gitter. Die Werte sind
Literaturabschätzungen. Die gewünschte Fehlergrenze für den Schockradius
und die tatsächliche Konvergenz im Projekt sind noch offen.
[Kim und Ostriker (2015), Gl. (8) und Abschnitt IV.2](https://arxiv.org/html/1410.1537)

| n_H (cm⁻³) | Geschätztes R_sf (pc) | Zellen pro R_sf im 100-pc-Gitter | R_sf/10 (pc pro Zelle) |
|---:|---:|---:|---:|
| 0,1 | 59,4 | 76,1 | 5,94 |
| 1 | 22,6 | 28,9 | 2,26 |
| 10 | 8,59 | 11,0 | 0,86 |
| 100 | 3,27 | 4,18 | 0,33 |

Im laufenden Batch beträgt Δx für alle Fälle 100 pc / 128 ≈ 0,78 pc. Bei
100 cm⁻³ liegt auch der nominale thermische Einbringungsradius von 3 pc
nahe am geschätzten Schalenbildungsradius. Für die Folgestudie wird die
Größe des Einbringungsprofils mitgeprüft. Der Literaturvergleich verwendet
als Richtwert einen Anfangsradius unter R_sf/3. Für einen reinen
Gittervergleich soll das Einbringungsprofil in physikalischen Einheiten
zwischen den Auflösungen vergleichbar bleiben.
[Kim und Ostriker (2015), Abschnitt IV.2](https://arxiv.org/html/1410.1537)

Die Boxseitenlänge muss bei einer zentralen Explosion größer als zweimal
der maximale Schockradius im Auswertungsfenster sein, mit Abstand zur
Boxfläche. Aus der Boxgröße und der Zielzellbreite folgt die nötige
Zellzahl pro Achse. Bei 0,1 cm⁻³ liegt die geschätzte Schalenbildung bei
rund 156 kyr und knapp 59,5 pc. Der aktuelle 50-kyr-Batch in der
100-pc-Box kann für diese Dichte die frühe Ausbreitung vergleichen.
[Kim und Ostriker (2015), Tabelle 1](https://arxiv.org/html/1410.1537)

Für die Entscheidung über Δx werden die Schockradien bei mehreren
Gitterweiten innerhalb jeder Dichte und Cooling-Variante mit derselben
Definition der Schockfront gemessen. Die adiabatischen Läufe können mit der
analytischen Sedov–Taylor-Kurve und die radiativen Läufe mit der feinsten
verfügbaren numerischen Referenz verglichen werden.

Für die Folgesimulationen ist die **Boxseitenlänge als Vielfaches des
Schalenbildungsradius** vorgesehen. Mit 3 oder 4 als offenem Faktor `k`
gilt `L = k × R_sf` und `Δx = L/N_cells`. Hier ist `N_cells` die
Zellzahl pro Achse. Bei 128³ Zellen liegt die Boxfläche bei `1,5 × R_sf`
für `k=3` beziehungsweise bei `2 × R_sf` für `k=4`. Läufe über die
Schalenbildung hinaus brauchen entsprechend Platz bis zum geplanten
Endradius. Mit den Literaturabschätzungen ergeben sich folgende
Planungswerte für 128 Zellen pro Achse.

| n_H (cm⁻³) | L bei k=3 (pc) | Δx bei k=3 (pc) | L bei k=4 (pc) | Δx bei k=4 (pc) |
|---:|---:|---:|---:|---:|
| 0,1 | 178,3 | 1,393 | 237,8 | 1,858 |
| 1 | 67,8 | 0,530 | 90,4 | 0,706 |
| 10 | 25,8 | 0,201 | 34,4 | 0,268 |
| 100 | 9,8 | 0,077 | 13,1 | 0,102 |

Der Messwert ist der Außenradius der Stoßfront beim radiativen Übergang,
`R_sf = R_Schock(t_sf)`. Als numerische Definition für `t_sf` kommt
das Maximum der Masse des heißen Gases mit `T > 2 × 10⁴ K` im Lauf mit
Cooling infrage. Die bisherigen Ergebnisdateien enthalten zentrale
z-Schnitte. Sie erlauben eine näherungsweise radiale Bestimmung der
Stoßfront und unter Kugelsymmetrie eine Abschätzung der Heißgasmasse.
Für die direkte Anwendung der Literaturdefinition wird eine 3D-Summe
der Heißgasmasse pro Ausgabezeitpunkt benötigt.
[Kim und Ostriker (2015), Abschnitte III und IV.1](https://arxiv.org/html/1410.1537)

Bei 0,1 cm⁻³ ist dafür ein längerer Messlauf in einer größeren Box nötig.
Bei 100 cm⁻³ ist der gemessene Radius mit einer feineren Auflösung und
einem kleineren thermischen Einbringungsprofil zu prüfen. Die Tabelle
wird nach diesen Messungen mit den numerischen Radien aktualisiert.

### Thermischer Eintrag auf den geplanten Gittern

Das historische Tanh-Profil verteilt die Wärme über den nominalen
Einbringungsradius hinaus. Bei gerader Zellzahl liegt das Boxzentrum
zwischen den acht nächsten Zellen. Die folgenden Werte ergeben sich aus
der normierten Summe des Tanh-Profils über alle Zellmittelpunkte bei
128 Zellen pro Achse, festem nominalem Radius von 3 pc und der bisherigen
Glättungsbreite von zwei Zellbreiten. Die größeren Boxen sind
Planungswerte für 0,1 cm⁻³.

| Boxseitenlänge (pc) | Δx (pc) | Zellmittelpunkte innerhalb 3 pc | Anteil der Energie innerhalb 3 pc | Radius mit 90 % der Energie (pc) |
|---:|---:|---:|---:|---:|
| 100,0 | 0,781 | 208 | 38,0 % | 5,23 |
| 178,3 | 1,393 | 32 | 15,8 % | 8,21 |
| 237,8 | 1,858 | 8 | 6,1 % | 10,63 |

Beim Wechsel der Boxgröße wird ein physikalisch fester Radius von 3 pc
mit `--explosion-radius = 3 pc / L` eingestellt. Soll bei einer
Gitterstudie auch die physikalische Breite konstant bleiben, ergibt sich
`--smoothing-cells` aus der gewünschten Breite in pc geteilt durch Δx.
Die Verteilung des anfänglichen Energieeintrags und der daraus folgende
numerische Anlauf der Stoßfront sind bei der Interpretation zu prüfen.

Der nominale Radius allein beschreibt die tatsächliche Einspeiseregion nicht:
Der Originalcode bildet die Zellgewichte mit einem radialen Tanh-Profil,
`w(r) = 0,5 [1 − tanh((r − r_init)/δ)]`, und normiert sie so, dass die
Summe der Zellbeiträge die vorgegebene Gesamtenergie ergibt. Bei `δ = 2 Δx`
reicht die Verteilung deutlich über `r_init` hinaus. Für ein zentriertes
Gitter mit gerader Zellzahl liegt das Explosionszentrum zwischen acht
Zellmittelpunkten; selbst wenn nur wenige Mittelpunkte innerhalb des
nominalen Radius liegen, wird die Energie also weiterhin auf viele Zellen
verteilt. Bei den oben aufgeführten drei Gittern erhalten die jeweils am
stärksten gewichteten Einzelzellen etwa 0,24 %, 0,59 % und 0,76 % der
Gesamtenergie. Das Profil ist deshalb nicht als Energieeintrag in genau eine
Zelle zu interpretieren.

Die Glättung von zwei Zellbreiten ist auf den größeren Boxen physikalisch
breiter: Δx = 0,781 / 1,393 / 1,858 pc und damit δ = 1,563 / 2,786 /
3,715 pc. 90 % der Energie liegen innerhalb von Radien 5,23 / 8,21 /
10,63 pc. Somit ändern sich beim unveränderten Parameter `smoothing-cells=2`
gleichzeitig die physikalische Breite des Profils und seine Abtastung durch
das Gitter. Für einen reinen Auflösungsvergleich sind sowohl `r_init` als
auch `δ` in pc konstant zu halten; andernfalls sind Profiländerungen als
Kombination aus Gitter- und Einbringungsänderung zu behandeln. Die
Endradien und ihre Konvergenz sind aus den Simulationen zu bestimmen. Die
obigen Prozentwerte stammen ausschließlich aus der statischen Auswertung
des Anfangsprofils und belegen keine Solverkonvergenz oder Fehlergröße.

### Dichteabhängige Boxen für die Schalenbildung

Der Folgebatch verwendet für jede Wasserstoffdichte eine Boxseitenlänge
`L = 4 R_sf` und damit `Δx = 4 R_sf / N_cells`. Die erste Boxfläche
liegt bei `2 R_sf` vom Explosionszentrum entfernt. Für die erste Runde
stammen `R_sf` und `t_sf` aus Kim & Ostriker (2015), Gl. (7–8).
Die Dauer beträgt für neu vorbereitete skalierte Batches standardmäßig
`2,5 t_sf`. Der am 09.12.2026 gestartete erste Batch behält seine
protokollierte Dauer von `1,25 t_sf`; laufende oder abgeschlossene Fälle
werden dadurch nicht verändert. Der Runner rechnet die gewählte
physikalische Zeit mit der Zeiteinheit der jeweiligen Box in Codezeit um.
Die Vorbereitung prüft, dass
der analytische adiabatische Endradius mindestens eine Zellbreite
Abstand zur Boxfläche hat. [Kim & Ostriker (2015)](https://arxiv.org/html/1410.1537)

Der Batch `sedov_scaled_shell_formation_20261209` enthält
sieben Schure-CIE-Läufe für 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³,
jeweils mit 128 Zellen pro Achse, CFL 0,1 und 10⁵¹ erg. Der nominale
Einbringungsradius ist als Arbeitsannahme `min(3 pc, R_sf,analytisch/8)`
und die Tanh-Glättungsbreite `min(1,5625 pc, R_sf,analytisch/16)`.
Damit bleiben die physischen Einbringungsparameter bei Variation von
`N_cells` für dieselbe Dichte fest.

Mit ausdrücklicher Nutzerfreigabe wurde dieser Batch am 09.12.2026
um 11:45 Uhr MEZ auf `compgpu1` gestartet. Die konfigurierten nominalen
Einbringungsradien in aufsteigender Dichtefolge betragen
3,000 / 3,000 / 2,825 / 1,437 / 1,074 / 0,546 / 0,408 pc.
`autocvd` hat den Fällen die GPUs 3 bis 9 zugeteilt.
Die Terminalausgabe liegt in der Zellij-Sitzung `codex-chat`, Pane
`terminal_3` (`sedov-7-scaled`). Laufstatus, Zeiten und Einzellogs
gehören zum [Batchmanifest](sedov_scaled_shell_formation_20261209/manifest.json).

Im Projekt-Hauptverzeichnis lassen sich vorbereitete Fälle manuell starten.
Die Zahl der gleichzeitigen Läufe kann auf die verfügbaren GPUs begrenzt
werden. Jeder parallele Lauf benötigt eine eigene GPU.

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209
```

Zu jedem Snapshot speichert der Diagnosepfad zentrale z-Schnitte,
die radiale Dichte im 3D-Gitter, die Heißgasmasse oberhalb von
20.000 K und einen Druckindikator an den Boxflächen. Der Schockradius
wird am äußeren Dichteabfall des komprimierten Gases bestimmt. Der
Zeitpunkt der Schalenbildung ist der gespeicherte Zeitpunkt mit
maximaler Heißgasmasse. Ein am Zeitfensterrand liegendes Maximum,
eine fehlende Front oder ein bereits beeinflusster Boxrand werden im
Manifest als solche gekennzeichnet.

Für eine feinere Rechnung bei fester Box und dichteabhängiger Zellbreite
werden derselbe Referenzstand und eine andere `--cells`-Zahl verwendet.
Ein Folgebatch mit `--reference-manifest` dimensioniert die Boxen aus
gemessenen Radien und verwendet die gemessenen Zeiten für das Zeitfenster.
Das Referenzmanifest muss dafür eine gültige Messung für jede ausgewählte
Dichte enthalten. Beispiel für eine Wiederholung einer einzelnen Dichte:

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep prepare-scaled \
  Praktikum_Datenzubereitung/sedov_scaled_nh100_256 \
  --densities 100 --cells 256 \
  --reference-manifest Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/manifest.json
```

Wer die Konvergenz auf einer bereits festgelegten Box prüfen möchte,
nutzt für alle Gitter dieselbe Referenz. `--with-adiabatic` bereitet
zusätzliche adiabatische Kontrollen vor. Nach Abschluss liest
`plot_homogeneous_shock_radii --data-dir <Batchordner>` die 3D-Radien
und markiert gemessene Schalenbildungszeitpunkte.

Der Folgebatch mit `2,5 t_sf` wird getrennt vorbereitet. Damit bleibt der
erste Laufstand samt Ergebnissen erhalten. Die analytische adiabatische
Sedov–Taylor-Referenzfront läge bei diesem Zeitfenster rechnerisch bei etwa
72 % des Abstands zur Boxfläche; die Vorbereitung prüft zusätzlich den
Mindestabstand von einer Zellbreite.

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep prepare-scaled \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x \
  --end-time-factor 2.5
```

**Gitterstudie 64³ / 128³ / 256³ (09.12.2026).** Einbringung und Glättung
bleiben in pc konstant (64³: 2/1, 128³: 4/2, 256³: 8/4 Zellen), Endzeit
1,5 `t_sf`, Snapshot-Abstand `t_sf/48`. 256³ braucht mehr als 12 GB und läuft
nur auf A100/H100/H200. Auf geteilten Knoten wartet der Runner mit
`--wait-for-gpu` unbegrenzt, bis `autocvd` eine GPU ohne jeden Prozess
findet. Je Dichte ein eigener Ordner, damit nicht mehrere Knoten dasselbe
Manifest schreiben. Start auf einem entfernten Knoten (Beispiel):

```bash
B=Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid256
ssh -n compgpu9 "cd /export/home/bgschwen/supernovae-thesis && setsid -f \
  /export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run $B/nh1 \
  --wait-for-gpu > $B/nh1/batch_runner.log 2>&1 < /dev/null"
```

`compgpu13` ist bis 11.12.2026 reserviert.

**Ergebnis der Gitterstudie (09./10.12.2026).** Auswertung mit
`python -m Praktikum_Datenzubereitung.plot_grid_convergence`, Ausgaben in
`grid_convergence_20261209/`. **Mit steigender Auflösung nähern sich die
Simulationen der Sedov–Taylor-Lösung an:** R/R_ST gemittelt über 0,5–1 t_sf
beträgt 1,043 / 1,022 / 1,010 bei 64³ / 128³ / 256³ (Halbierung pro
Gitterverdopplung, für alle Dichten gleich), und die Dichtefits von gemessenem
und Sedov–Taylor-Radius fallen bei 256³ zusammen. Der Schalenbildungsradius ist
damit bei 128³ auf wenige Prozent konvergiert; die Schalenbildungszeit dagegen
ändert sich bei n_H ≳ 10 cm⁻³ auch von 128³ auf 256³ noch um 12–18 %.

**Schalenbildung gegen die Dichte (09.12.2026).**
`plot_shell_formation_vs_density` trägt den gemessenen Schalenbildungsradius
(durchgezogener Fit) und den adiabatischen Sedov–Taylor-Radius zum selben
Zeitpunkt, `R_ST(t_sf)` (gestrichelter Fit), gegen n_H auf (links log-log,
rechts linear). Ergebnis für den
einheitlichen 4-Zellen-Datensatz: `R_ST(t_sf) ≈ 18,3 pc · n^−0,439`; der
gemessene Schockradius bei `t_sf` weicht davon um höchstens 2,3 % ab.

```bash
JAX_PLATFORMS=cpu /export/home/bgschwen/micromamba/envs/pde/bin/python \
  -m Praktikum_Datenzubereitung.plot_shell_formation_vs_density \
  --data-dir Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x \
             Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells
```

**Langer Batch bis 10 t_sf (09.12.2026, mit Nutzerfreigabe gestartet; GPUs 3–9 auf `compgpu1`; nicht erneut starten).**
Bei 10 `t_sf` läge der adiabatische Sedov–Taylor-Radius über der Boxfläche;
`prepare-scaled` bricht deshalb ohne `--allow-boundary-contact` ab. Mit der
Option gibt es je Dichte nur eine Warnung mit Sedov–Taylor-Endradius und
einer Schätzung aus der gemessenen späten Steigung (≈ 0,26, ab dem Endstand
des 2,5-`t_sf`-Datensatzes; Quelle `--late-fit-parameters`). Laut dieser
Schätzung bleibt die Front bis 10 `t_sf` bei ≈ 86 % der Boxhälfte.
Randkontakt macht einen Lauf nicht ungültig; die NPZ-Daten werden immer
gespeichert, nur die Schalenbildungsmessung wird bei Kontakt vor dem
Heißgasmaximum verworfen.

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep prepare-scaled \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x \
  --end-time-factor 10 --allow-boundary-contact --num-snapshots 480
```

Start erst nach GPU-Freigabe, losgelöst vom Terminal; `autocvd` wählt die
GPUs (bei weniger als 7 freien GPUs `--max-parallel` verkleinern, dann
laufen die Fälle in Wellen):

```bash
cd /export/home/bgschwen/supernovae-thesis
D=Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x
setsid nohup /export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run "$D" \
  > "$D/batch_runner.log" 2>&1 < /dev/null &
```

Auswertung mit Schnitt am ersten Randkontakt (Δp/p an der Boxfläche > 1 %):

```bash
JAX_PLATFORMS=cpu /export/home/bgschwen/micromamba/envs/pde/bin/python \
  -m Praktikum_Datenzubereitung.fit_shock_radii \
  --data-dir Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x \
  --cut-at-boundary-contact
```

**Punkte mit Fit (09.12.2026).** `fit_shock_radii` zeigt die Schockradien
nur als Punkte je Snapshot und passt je Dichte ein geglättet gebrochenes
Potenzgesetz an (frühe/späte Steigung, Knickzeit `t_b`). Es liest nur
vorhandene NPZ-Dateien (CPU), überspringt nicht abgeschlossene Fälle und
schreibt GIF, PNG und eine JSON-Datei mit den Fitparametern in den
Batchordner. Die gespeicherten Radien sind ganzzahlige Vielfache von Δx;
die Stufen in den Daten sind daher Messrundung, nicht Physik.

```bash
JAX_PLATFORMS=cpu /export/home/bgschwen/micromamba/envs/pde/bin/python \
  -m Praktikum_Datenzubereitung.fit_shock_radii \
  --data-dir Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x
```

Neben GIF, PNG und JSON wird das letzte Bild als Vektor-PDF gespeichert;
mit `--final-pdf-only` entsteht nur dieses PDF.

Mehrere Ordner sind möglich; ein später genannter ersetzt Fälle gleicher
Dichte. Einheitlicher 4-Zellen-Datensatz für 2,5 `t_sf`:

```bash
JAX_PLATFORMS=cpu /export/home/bgschwen/micromamba/envs/pde/bin/python \
  -m Praktikum_Datenzubereitung.fit_shock_radii \
  --data-dir Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x \
             Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells \
  --output Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells.gif
```

**Einbringung in Zellen (Nutzerentscheidung 09.12.2026).** `prepare-scaled`
setzt den nominalen Einbringungsradius und die Tanh-Glättung jetzt in Zellen
und ohne pc-Obergrenze: Standard `--injection-cells 4` und
`--smoothing-cells 2`. Bei `L = 4 R_sf` und 128 Zellen gilt
`Δx = R_sf/32`, also 4 Zellen = `R_sf/8` und 2 Zellen = `R_sf/16` für jede
Dichte. Die beiden Batches vom 09.12.2026 (`..._20261209` und `..._2p5x`)
nutzten noch `min(3 pc, R_sf/8)` bzw. `min(1,5625 pc, R_sf/16)`. Dadurch
lagen 0,1 und 0,5 cm⁻³ nur bei 1,6 bzw. 3,2 Zellen Radius und 0,84 bzw.
1,65 Zellen Glättung; ab 1 cm⁻³ sind alte und neue Regel identisch.
Achtung bei Gitterstudien: Mit anderem `--cells` ändert die Zellregel die
physikalische Profilgröße. Für konstante pc die Zellzahlen proportional
anpassen (z. B. 256 Zellen: `--injection-cells 8 --smoothing-cells 4`).

Wiederholung der beiden betroffenen Dichten mit `2,5 t_sf`, vorbereitet in
`sedov_scaled_shell_formation_20261209_2p5x_inj4cells`. Mit Nutzerfreigabe
am 09.12.2026 um 15:48 MEZ gestartet (GPU 8 und 9 per `autocvd`); Status im
Manifest prüfen und nicht erneut starten. Vorbereitung:

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep prepare-scaled \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells \
  --densities 0.1 0.5 --end-time-factor 2.5
```

Start nur mit GPU-Freigabe. Lange Läufe besser losgelöst von Terminal bzw.
Zellij-Pane starten (z. B. `setsid nohup … > <Batchordner>/batch_runner.log 2>&1 &`),
da der alte 0,1-cm⁻³-Lauf des `..._2p5x`-Batches beim Beenden seines Panes
bei 93 % ohne Ergebnis abbrach:

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells
```

Nach Prüfung des vorbereiteten Manifests kann der Nutzer die Läufe manuell
starten. Codex startet Simulationen nur nach ausdrücklicher Freigabe:

```bash
/export/home/bgschwen/micromamba/envs/pde/bin/python -u \
  -m Praktikum_Datenzubereitung.run_homogeneous_supernova_sweep run \
  Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x
```

**Laufstatus:** Mit ausdrücklicher Freigabe des Nutzers wurde dieser
2,5-`t_sf`-Batch am 09.12.2026 um 13:37 Uhr MEZ mit sieben parallelen Jobs
gestartet. `autocvd` hat die GPUs 3 bis 9 zugeteilt. Manifest und Einzellogs
liegen im Batchverzeichnis `sedov_scaled_shell_formation_20261209_2p5x/`.
