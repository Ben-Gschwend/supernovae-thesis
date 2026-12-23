# Arbeitsprotokoll – Astro-Ai-Lab


Dieses Protokoll dokumentiert den wesentlichen Arbeitsverlauf des Praktikums und der darauf aufbauenden Bachelorarbeit. Einträge werden chronologisch ergänzt und nicht überschrieben.

## 2026-10-23 – Protokoll eingerichtet

- **Ziel:** Dauerhafte Projektanweisungen und ein fortlaufendes Arbeitsprotokoll für zukünftige Codex-Chats einrichten.
- **Entscheidung:** `AGENTS.md` enthält die Arbeitsregeln; dieses Dokument enthält den chronologischen Verlauf, Entscheidungen, Ergebnisse und offene Punkte.
- **GPU-Regel:** GPU-verwendende Trainings-, Simulations-, Inferenz- und Auswertungsläufe dürfen nur nach vorheriger Nutzerfreigabe gestartet werden.
- **Status:** Die Projektanweisung wurde angelegt. Die fachlichen Details der Supernova-Simulationen, Datensätze und Erfolgskriterien sind noch nicht vollständig festgelegt.
- **Nächster Schritt:** Projektstruktur, vorhandene Daten und Anforderungen gemeinsam prüfen und die offenen Entscheidungen mit der Forschungsgruppe sammeln.

## 2026-10-23 – CPU-JAX als Ausgangspunkt

- **Entscheidung:** Die ersten Simulationen laufen zunächst mit CPU-JAX. Falls die Laufzeit zu hoch ist, wird eine CUDA-fähige JAX-/jaxlib-Version geprüft. GPU-Nutzung oder GPU-bezogene Installation erfolgt erst nach Angabe und Freigabe einer freien Universität-GPU durch den Nutzer.

## 2026-10-23 – Offener Vergleich 100 × 100 gegenüber 101 × 101

- **Forschungsfrage:** Im späteren Emulatortraining prüfen, ob eine gerade Gitterauflösung von `100 × 100` gegenüber `101 × 101` einen relevanten Unterschied macht.
- **Zu vergleichen:** Genauigkeit, Symmetrie der zentralen Explosion, Laufzeit und Speicherbedarf.
- **Kontrollbedingungen:** Gleiche physikalische Parameter, gleiche Gebietsgröße, gleiche Modell- und Trainingsbedingungen.
- **Wichtiger Hinweis:** Bei `101 × 101` liegt das Zentrum auf einer Zellmitte, bei `100 × 100` zwischen vier Zellen. Der Vergleich trennt daher Auflösungseffekt und Zentrierungseffekt nicht automatisch.
- **Status:** Noch nicht durchgeführt.

## 2026-10-23 – Vorbereitung der Snapshot-Animation

- **Ziel:** Eine separate Datei zur Darstellung der zeitlichen Entwicklung der 2D-Simulation als Animation bereitstellen.
- **Datei:** `Praktikum_Datenzubereitung/Supernova_plot.py`
- **Umsetzung:** Die Funktion `animate_snapshots(...)` verarbeitet astronomix-Snapshots und kann Druck oder Dichte als GIF beziehungsweise MP4 animieren.
- **Voraussetzung:** In der Simulation müssen `return_snapshots=True`, `num_snapshots` sowie `SnapshotSettings(return_states=True)` aktiviert werden.
- **Wichtig:** Die neue Datei startet selbst keine Simulation und wurde nicht ausgeführt.

## 2026-10-26 – Diagnose eines wiederholten Animationslaufs

- **Ausgangslage:** Beim erneuten Ausführen von `Praktikum_Datenzubereitung/Supernovae.py` reagierte VS Code nicht mehr sichtbar und es wurde kein weiteres GIF beobachtet.
- **Geprüfte Dateien:** `Praktikum_Datenzubereitung/Supernovae.py` und `Praktikum_Datenzubereitung/Supernova_plot.py`.
- **Relevante Parameter:** CPU-JAX-Ausgangskonfiguration mit `num_cells=100`, `num_snapshots=60`, `t_end=0.2`; Ausgabe `supernova_pressure.gif`.
- **Feststellung:** Das Skript startet bei jedem Aufruf zunächst die vollständige Simulation. Erst danach erzeugt `movie.save(...)` das GIF. `plt.show()` wird erst nach dem Speichern aufgerufen und kann anschließend blockierend auf das Schließen des Matplotlib-Fensters warten.
- **Vorhandenes Ergebnis:** `Praktikum_Datenzubereitung/supernova_pressure.gif` ist vorhanden und gültig; geprüft wurden 60 Frames bei 600×500 Pixeln und ungefähr 1,1 MB Dateigröße.
- **Prozessprüfung:** Zum Prüfzeitpunkt lief kein zugehöriger Python-/Simulationsprozess mehr.
- **Interpretation:** Der Hänger bzw. Abbruch beim zweiten Versuch ist nicht abschließend lokalisiert. Wahrscheinliche Stellen sind die erneute CPU-Simulation oder die synchrone GIF-Erzeugung; ein bloß offenes Plotfenster erklärt insbesondere nicht das Ausbleiben einer neuen Datei, da `plt.show()` erst nach `movie.save(...)` ausgeführt wird.
- **Offene Prüfung:** Beim nächsten Versuch sollte anhand der letzten Konsolenausgabe unterschieden werden, ob der Lauf noch in `time_integration(...)` oder bereits in `movie.save(...)` steckt. Ein optionales `show=False` beziehungsweise explizites Schließen der Figure kann danach als kleine Codeverbesserung geprüft werden.

## 2026-10-26 – Vorhandene GIF-Dateien vor Überschreiben schützen

- **Ziel:** Ein erneuter Animationslauf soll das bereits erzeugte GIF nicht überschreiben.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernova_plot.py`.
- **Umsetzung:** `output_path` wird nun als Basisname behandelt. Falls der Pfad bereits existiert, wird automatisch der nächste freie Name mit fortlaufender Nummer gewählt, beispielsweise `supernova_pressure_1.gif`, danach `supernova_pressure_2.gif`.
- **Zusatz:** Der tatsächlich verwendete Ausgabepfad wird vor dem Speichern in der Konsole ausgegeben.
- **Erwartetes Verhalten:** Bestehende GIF- beziehungsweise MP4-Dateien bleiben erhalten; jeder erfolgreiche neue Lauf erzeugt eine neue Datei.
- **Prüfung:** Der Code wurde statisch geprüft; ein vollständiger Simulations- oder Animationslauf wurde nicht gestartet.

## 2026-10-26 – Fehlendes JAX im aktiven Environment

- **Ausgangslage:** Der Start von `python -u Supernovae.py` im aktivierten Environment `pde` auf `compgpu3` schlug mit `ModuleNotFoundError: No module named 'jax'` fehl.
- **Prüfung:** Der verwendete Interpreter ist `/export/home/bgschwen/micromamba/envs/pde/bin/python`. In den vorhandenen Environments `pde` und `base` wurden keine Installationen von `jax`, `jaxlib` oder `astronomix` gefunden. Eine Projektdatei mit reproduzierbaren Abhängigkeiten ist nicht vorhanden.
- **Interpretation:** Der Fehler tritt vor dem eigentlichen Simulationslauf auf und hat nichts mit dem GIF-Dateinamen zu tun. Für die dokumentierte CPU-Ausgangskonfiguration müssen die fehlenden Pakete im Environment `pde` installiert werden.
- **GPU-Abgrenzung:** Es wurde keine GPU-Version installiert und kein Simulationslauf gestartet. Die offizielle JAX-Dokumentation nennt für CPU-Linux die normale JAX-Installation; eine CUDA-Variante bleibt ausdrücklich offen und benötigt vorherige Nutzerfreigabe.
- **Offen:** Die genaue Bezugsquelle beziehungsweise Version von `astronomix` ist im Projekt nicht dokumentiert und muss vor der Installation geklärt oder aus der bisherigen Projektumgebung rekonstruiert werden.

## 2026-10-26 – Abhängigkeiten erfolgreich geprüft

- **Prüfung:** Im Environment `pde` wurden `jax`, `astronomix`, `numpy`, `matplotlib` und `PIL` erfolgreich importiert.
- **JAX-Gerät:** `CpuDevice(id=0)`.
- **Hinweis:** JAX meldete, dass keine CUDA-fähige `jaxlib`-Installation vorhanden ist, und verwendet daher CPU. Es wurde kein GPU-Lauf gestartet.
- **Ergebnis:** Die Python-Umgebung ist grundsätzlich bereit, `Supernovae.py` auszuführen.

## 2026-10-26 – Dauerhafte Dokumentation des Animationsstands in AGENTS.md

- **Ziel:** Nach einem möglichen VS-Code- oder Chat-Abbruch soll der bisherige technische Stand ohne erneute Erklärung nachvollziehbar sein.
- **Geänderte Datei:** `AGENTS.md`.
- **Dokumentiert:** Startverzeichnis und Startbefehl, Environment `pde`, erfolgreich geprüfte Pakete, CPU-JAX-Verhalten, aktuelle Simulationsparameter, automatische GIF-Namensvergabe, bisherige Hänger-Diagnose und Verhalten von `plt.show()`.
- **Prüfung:** Es wurde keine Simulation gestartet und keine GPU verwendet.

## 2026-10-26 – Diagnose des erneuten Stillstands bei 0 %

- **Ausgangslage:** Beim Start von `Praktikum_Datenzubereitung/Supernovae.py` blieb die Fortschrittsanzeige in VS Code erneut bei `0 %`, und der Eindruck entstand, dass `jaxlib` für GPU-Ausführung fehle.
- **Geprüfte Dateien:** `Praktikum_Datenzubereitung/Supernovae.py`, `Praktikum_Datenzubereitung/Supernova_plot.py` sowie die lokal installierte `astronomix`-Implementierung.
- **Geprüfte Umgebung:** `/export/home/bgschwen/micromamba/envs/pde/bin/python`, Python `3.12.13`; `jax==0.12.0.1`, `jaxlib==0.12.0.1`, `astronomix==0.6.6`.
- **Feststellung:** `jaxlib` ist installiert, aber in der CPU-Variante aktiv. `jax.devices()` liefert ausschließlich `CpuDevice(id=0)`; es wurde kein GPU-Lauf gestartet.
- **Interpretation:** Die Fortschrittsanzeige von `astronomix` wird über `jax.debug.callback` aus der kompilierten Zeitschleife aktualisiert. Während der ersten JAX-Kompilierung kann sie daher unverändert bei `0 %` stehen. Zusätzlich wird der Fortschritt nur mit einer Nachkommastelle angezeigt, sodass kleine anfängliche Zeitschritte als `0.0 %` erscheinen können. Ein tatsächlicher Absturz ist damit noch nicht bewiesen.
- **Offen:** Für eine belastbare Ursachenanalyse fehlen die vollständige letzte Konsolenausgabe und die Laufzeit bis zum Abbruch beziehungsweise manuellen Beenden. Eine CUDA-fähige JAX-/jaxlib-Konfiguration darf erst nach Angabe und Freigabe einer geeigneten GPU geprüft oder installiert werden.

## 2026-10-26 – GPU-Lauf mit deaktiviertem CPU-Backend abgebrochen

- **Ausgangslage:** GPU 2 auf `compgpu3` wurde freigegeben. Die CUDA-12-Erweiterung für JAX wurde im Environment `pde` installiert und ein kurzer JAX-GPU-Test war erfolgreich.
- **Verwendeter Start:** `CUDA_VISIBLE_DEVICES=2 JAX_PLATFORMS=cuda /export/home/bgschwen/micromamba/envs/pde/bin/python -u Supernovae.py`.
- **Ergebnis:** Der Lauf brach in `jax.block_until_ready` mit `jax.errors.JaxRuntimeError` ab. `jax.debug.callback` konnte kein lokales CPU-Gerät für den Callback finden.
- **Ursache:** `JAX_PLATFORMS=cuda` schränkt JAX ausschließlich auf CUDA ein. Die `astronomix`-Fortschrittsanzeige verwendet jedoch einen CPU-seitigen `jax.debug.callback`.
- **Korrektur:** Für den nächsten manuellen Lauf muss CPU zusätzlich zugelassen werden, beispielsweise mit `JAX_PLATFORMS=cuda,cpu`, während `CUDA_VISIBLE_DEVICES=2` die physikalische GPU auswählt.
- **Hinweis:** Die Ausgabe `OPTIMAL_BACKEND: using the NATIVE_JAX backend (no compute capability >= 8.0 GPU found)` ist bei der TITAN Xp eine Backend-Auswahlmeldung und nicht die Ursache dieses Abbruchs. Es wurde kein GIF durch diesen fehlgeschlagenen Lauf erzeugt; vorhandene GIF-Dateien wurden nicht verändert.

## 2026-10-26 – Diagnose fehlender Zeitschritte bei Explosionradius 0.3

- **Ausgangslage:** Das neu erzeugte `supernova_pressure_1.gif` zeigt im Titel nur `t = 0` und enthält drei statt der konfigurierten 60 GIF-Frames.
- **Prüfung:** `supernova_pressure.gif` enthält 60 Frames mit unterschiedlichen Bildinhalten; `supernova_pressure_1.gif` enthält drei unterschiedliche Frames. Die aktuelle Konfiguration setzt `num_snapshots=60` und `explosion_radius=0.3`.
- **Codebefund 1:** In `Supernovae.py` wird außerhalb des Explosionsradius `rho=0.0`, aber gleichzeitig `p=0.1` gesetzt. Die Finite-Volume-CFL-Schätzung verwendet `sqrt(gamma*p/rho)` für die Schallgeschwindigkeit. Die Null-Dichte erzeugt damit eine singuläre beziehungsweise nicht endliche Schallgeschwindigkeit und kann einen ungültigen Zeitschritt (`0`/`NaN`) verursachen.
- **Codebefund 2:** In `Supernova_plot.py` läuft `FuncAnimation` mit `blit=True`; `update()` gibt nur das Bild, nicht aber den über `ax.set_title(...)` gesetzten Titel zurück. Der angezeigte Titel kann deshalb bei `t=0` stehen bleiben, selbst wenn sich das Feld ändert.
- **Interpretation:** Das beobachtete Verhalten ist wahrscheinlich eine Kombination aus numerisch problematischem Vakuumzustand und einer unabhängigen Einschränkung der Titelanimation. Eine positive Umgebungsdichte ist als physikalischer Parameter noch offen und muss vor einer endgültigen wissenschaftlichen Auswertung festgelegt werden.
- **Nächste Schritte:** Zuerst einen positiven, dokumentierten Umgebungsdichtewert testen und die Titelanimation mit `blit=False` oder einem zurückgegebenen Titel-Artist korrigieren. Danach Snapshot-Form, Zeitpunkte und `num_iterations` direkt vor der GIF-Erzeugung ausgeben und den GPU-Lauf erneut prüfen.

## 2026-10-26 – Prüfung des geänderten Anfangszustands

- **Aktueller Code:** `explosion_radius=0.3`, Dichte innen `1.0`, außen `0.1`; Druck innen `1.0`, außen `0.0`.
- **Bewertung:** Die positive Außendichte verhindert die vorherige Division durch null in der Schallgeschwindigkeit. Der Außendruck `0.0` ist jedoch eine neue Modellannahme und beschreibt ein druckloses Außenmedium; für einen numerisch weniger scharfen Test ist ein positiver, dokumentierter Umgebungsdruck wie `0.1` zu erwägen.
- **Offener Codepunkt:** `Supernova_plot.py` verwendet weiterhin `blit=True` und gibt im `update()`-Callback nur `image` zurück. Der Titel kann deshalb weiterhin bei `t=0` bleiben. Eine minimale Korrektur ist `blit=False` oder die Rückgabe eines animierten Titel-Artists.
- **Prüfung:** Nur statische Codeanalyse; kein neuer Simulations- oder GPU-Lauf.

## 2026-10-26 – Vorbereitung der 3D-Erweiterung

- **Ziel:** Die bisherige kartesische hydrodynamische 2D-Simulation schrittweise auf 3D erweitern.
- **Codeprüfung:** Die lokal installierte `astronomix`-Version unterstützt `dimensionality=3` für kartesische Finite-Volume-Hydrodynamik. `Supernovae.py` ist aktuell noch auf `dimensionality=2`, zwei Geschwindigkeitskomponenten und einen 2D-Zustand festgelegt. `Supernova_plot.py` prüft ausdrücklich auf 2D-Snapshots und kann 3D-Felder noch nicht direkt darstellen.
- **Vorgesehene technische Änderungen:** dreidimensionales Gitter, dreidimensionaler Mittelpunkt und Radius, zusätzliche `velocity_z`-Komponente sowie eine 3D-Snapshot-Auswertung. Für die erste Visualisierung soll ein zentraler 2D-Schnitt durch das 3D-Druckfeld verwendet werden.
- **Ressourcenannahme:** Ein erster Pilotlauf soll mit deutlich kleinerem Gitter, beispielsweise `32^3` oder `48^3`, und wenigen Snapshots beginnen. `100^3` Zellen mit 60 vollständigen Zustands-Snapshots wären bereits speicherintensiv; eine verbindliche Zielauflösung ist noch offen.
- **Wissenschaftliche Prüfungen:** Vor einer größeren 3D-Datenerzeugung sollen Kugelsymmetrie, radiale Profile, Energie/Masse und Auflösungsabhängigkeit geprüft werden. Es wurde kein 3D-Lauf gestartet.

## 2026-10-26 – Prüfung des aktuellen 3D-Codezwischenstands

- **Aktueller Stand:** `Supernovae.py` verwendet bereits `dimensionality=3`, definiert `uz` und übergibt `velocity_z`. Dichte und Druck besitzen positive Außenwerte.
- **Fehlende Korrektur:** Der Mittelpunkt ist noch zweidimensional (`[box_size/2, box_size/2]`). Für 3D muss eine dritte Koordinate ergänzt werden.
- **Fehlende Korrektur:** `Supernova_plot.py` schneidet weiterhin nur 2D-Snapshot-Arrays aus und weist 3D-Felder zurück. Für die erste Darstellung muss beispielsweise eine zentrale `z`-Ebene aus dem 3D-Druckfeld extrahiert werden.
- **Bestehender Darstellungsfehler:** `blit=True` und die Rückgabe ausschließlich von `image` können weiterhin verhindern, dass der Zeit-Titel aktualisiert wird. `blit=False` ist für die erste 3D-Schnittanimation die robuste Wahl.
- **Ressourcenhinweis:** `num_cells=100` bedeutet im 3D-Fall `100^3` Zellen und sollte zunächst durch einen kleineren Pilotwert wie `32` oder `48` ersetzt werden. Es wurde kein 3D-Lauf gestartet.

## 2026-10-26 – Neue getrennte 3D-Datei geprüft

- **Neue Datei:** `Supernovae_3D.py` im Projektwurzelverzeichnis; die 2D-Version liegt separat als `Praktikum_Datenzubereitung/Supernovae_2D.py` vor.
- **Bereits korrekt:** `dimensionality=3`, dreidimensionaler Mittelpunkt, `uz` und `velocity_z`, positive Außenwerte für Dichte und Druck.
- **Noch erforderlich:** Der Import `from Supernova_plot import ...` passt beim Start aus dem Projektwurzelverzeichnis nicht zum Speicherort der Plotdatei. Der Importpfad oder der Speicherort muss angepasst werden.
- **Noch erforderlich:** `Supernova_plot.py` erwartet weiterhin 2D-Snapshots. Für 3D muss vor `imshow` eine zentrale 2D-Schnittfläche extrahiert werden; zusätzlich sollte `blit=False` für den dynamischen Titel verwendet werden.
- **Ressourcenbefund:** `num_cells=100` bleibt für den ersten 3D-Lauf sehr groß. `supernovae_run.log` ist durch wiederholte `0.0%`-Fortschrittsausgaben bereits etwa 54 MB groß. Zum Prüfzeitpunkt lief kein zugehöriger Simulationsprozess.

## 2026-10-26 – Supernova_plot.py für 2D und 3D erweitert

- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernova_plot.py`.
- **Umsetzung:** Die Plotfunktion erkennt nun nach Auswahl des Feldes 2D- und 3D-Snapshots. Bei 3D wird automatisch die zentrale z-Schnittfläche ausgewählt und als 2D-Animation dargestellt.
- **Zusatz:** Die Anzahl der Zeitpunkte wird gegen die Anzahl der Feld-Snapshots geprüft. `blit=False` stellt sicher, dass der Zeit-Titel in jedem Frame aktualisiert wird.
- **Prüfung:** Die Datei wurde per `ast.parse` syntaktisch geprüft. Es wurde keine Simulation gestartet und keine GPU verwendet.

## 2026-10-26 – Startkontrolle des getrennten 3D-Skripts

- **Geprüfte Dateien:** `Supernovae_3D.py` und `Praktikum_Datenzubereitung/Supernova_plot.py`.
- **Startpfad:** Der Import in `Supernovae_3D.py` verweist jetzt auf `Praktikum_Datenzubereitung.Supernova_plot` und ist beim Start aus dem Projektwurzelverzeichnis auflösbar.
- **Statische Prüfung:** Beide Dateien sind syntaktisch gültig; der Plot-Import wurde mit `MPLBACKEND=Agg` erfolgreich getestet. Es wurde keine Simulation und keine GPU-Rechenoperation gestartet.
- **Verbleibender Ressourcenpunkt:** Das 3D-Skript verwendet weiterhin `num_cells=100` und `num_snapshots=60`. Der Codepfad ist damit vorbereitet, aber für einen ersten kontrollierten 3D-Lauf ist ein kleineres Gitter wie `32` oder `48` weiterhin empfohlen.
- **Prozessstatus:** Zum Prüfzeitpunkt lief kein Simulationsprozess. Die vorhandene große Logdatei wurde nicht gelöscht oder überschrieben.

## 2026-10-26 – Konzept für interaktive 3D-Visualisierung

- **Anforderung:** Im 3D-Feld sollen nur Zellen mit Druck oberhalb des anfänglichen Außendrucks sichtbar sein; zusätzlich soll eine zentrale z-Schnittfläche angezeigt und die Ansicht interaktiv gedreht werden können.
- **Umgebungsprüfung:** Matplotlib `3.11.1` und `mpl_toolkits.mplot3d` sind verfügbar. Plotly ist im Environment `pde` nicht installiert.
- **Vorgesehene Umsetzung:** Schwellenwertmaske `pressure > p_background` als transparente 3D-Punkt-/Voxel-Darstellung, zentrale z-Schnittfläche als farbige Fläche und interaktive Rotation über ein Matplotlib-3D-Fenster. Für `100^3` Zellen soll keine vollständige Voxelwolke verwendet werden; Schwellenwertfilter und gegebenenfalls Downsampling sind erforderlich.
- **Ausgabegrenze:** Ein GIF kann nicht per Maus gedreht werden. Die interaktive Drehung benötigt ein GUI-Fenster; `MPLBACKEND=Agg` ist dafür nicht geeignet.
- **Status:** Nur Konzeptprüfung; keine Datei geändert und kein Simulationslauf gestartet.

## 2026-10-26 – Interaktive 3D-Darstellung implementiert

- **Neue Datei:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py`.
- **Umsetzung:** Druckzellen oberhalb von `background_pressure + pressure_margin` werden als transparente 3D-Punkte dargestellt. Zusätzlich wird die zentrale z-Schnittfläche als farbige Fläche angezeigt. Die Ansicht ist über ein interaktives Matplotlib-3D-Fenster drehbar; `cell_stride` reduziert die Darstellungskosten.
- **Anpassung:** `Supernovae_3D.py` verwendet nun die neue interaktive 3D-Funktion statt der 2D-GIF-Funktion.
- **Parameter im 3D-Skript:** `background_pressure=0.1`, `cell_stride=2`, `interval=100`.
- **Prüfungen:** Syntaxprüfung aller beteiligten Dateien und CPU-Test mit künstlichen 3D-Snapshot-Daten erfolgreich. Der erste Test fand die nicht mehr verfügbare API `cm.get_cmap` in Matplotlib 3.11; diese wurde auf `matplotlib.colormaps["viridis"]` korrigiert. Es wurde keine echte Simulation und keine GPU verwendet.
- **Bedienhinweis:** Für Mausrotation darf der Lauf nicht mit `MPLBACKEND=Agg` gestartet werden; das interaktive Matplotlib-Fenster muss einen GUI-Backend verwenden.

## 2026-10-26 – Boxgrößenfehler nach erfolgreicher 3D-Simulation korrigiert

- **Ausgangslage:** Die 3D-Simulation erreichte `100 %`, anschließend brach die Darstellung mit einem Broadcasting-Fehler bei `config.box_size` ab.
- **Ursache:** `finalize_config` liefert im 3D-Fall einen Vektor mit drei Kantenlängen; die Plotfunktion behandelte `box_size` noch als Skalar.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` akzeptiert nun sowohl einen Skalar als auch einen Vektor `(box_x, box_y, box_z)` und setzt Achsengrenzen sowie Seitenverhältnis komponentenweise.
- **Prüfung:** Ein künstlicher CPU-Test mit 3D-Snapshots und einem dreielementigen Boxgrößenvektor war erfolgreich. Die echte Simulation wurde nach dem Fehler nicht erneut gestartet.

## 2026-10-26 – Keine interaktive 3D-Anzeige auf compgpu3

- **Lauf:** Die 3D-Simulation erreichte `100 %`; anschließend wurde nur eine Matplotlib-Warnung ausgegeben.
- **Diagnose:** Das Environment verwendet den nicht-interaktiven Backend `agg`; `DISPLAY` und `WAYLAND_DISPLAY` sind nicht gesetzt. Daher gibt es auf der aktuellen SSH-/Compute-Umgebung kein GUI-Fenster, in dem die Matplotlib-3D-Animation gerendert und gedreht werden kann.
- **Interpretation:** Die Warnung `Animation was deleted without rendering anything` betrifft die fehlende Darstellung, nicht die numerische Simulation. Für Mausrotation wird entweder eine Anzeigeverbindung mit GUI-Backend oder eine browserbasierte HTML-Ausgabe benötigt.
- **Offen:** Plotly ist im Environment nicht installiert. Eine HTML-Alternative oder die Einrichtung von X11/GUI-Weiterleitung ist noch zu entscheiden.

## 2026-10-26 – Browserbasierte interaktive 3D-Ausgabe umgesetzt

- **Entscheidung:** Wegen des fehlenden GUI-/X11-Displays auf `compgpu3` wird die interaktive 3D-Darstellung als HTML-Datei erzeugt.
- **Installation:** `plotly==7.1.0` und `narwhals==2.27.1` wurden im Environment `pde` installiert. Dabei wurde keine GPU verwendet.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` um `save_interactive_3d_html(...)` erweitert; `Supernovae_3D.py` verwendet diese Funktion.
- **Funktion:** Die HTML-Datei enthält transparente Drucküberschreitungen, eine zentrale z-Schnittfläche, Mausrotation, Zoom, Zeitschieber sowie Start-/Pause-Steuerung.
- **Prüfung:** Syntax- und HTML-Erzeugungstest mit künstlichen 3D-Snapshots erfolgreich; Testdatei `/tmp/supernova_3d_plot_test.html` wurde erzeugt. Keine echte Simulation gestartet.
- **Zusatz:** Vorhandene HTML-Dateien werden nun wie die GIF-Dateien geschützt und bei Wiederholung automatisch nummeriert. Abschließende Syntax- und Plotly-Importprüfung erfolgreich.

## 2026-10-26 – Druckskalierung und Volumendarstellung angepasst

- **Anforderung:** Die 3D-Darstellung soll keine Mittelpunkt-Punkte zeigen. Hintergrundzellen mit dem Außendruck sollen transparent sein; mit wachsendem Druck sollen Farbe und Deckkraft zunehmen.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und `Supernovae_3D.py`.
- **Umsetzung:** Die HTML-Darstellung verwendet nun einen Plotly-`Volume`-Trace statt `Scatter3d`. Der Hintergrunddruck ist die transparente Untergrenze. Der anfängliche Druck innerhalb des Explosionsradius wird als Referenz übergeben; falls später höhere Druckwerte auftreten, wird der höchste tatsächlich vorkommende Wert zur neuen oberen Farbgrenze. Werte werden nicht am anfänglichen Innendruck abgeschnitten.
- **Zusatz:** Die zentrale z-Schnittfläche bleibt erhalten. Die Farbskalierung wird global über alle Snapshots bestimmt, damit die Farben während der Animation vergleichbar bleiben.
- **Prüfung:** HTML-Erzeugung mit künstlichen Snapshots mit Druckwerten `0.2`, `1.0` und `2.0` erfolgreich. Keine echte Simulation gestartet.

## 2026-10-26 – Logarithmische Druckskalierung ergänzt

- **Anforderung:** Druckwerte knapp oberhalb des Außendrucks `0.1` sollen trotz großer Dynamik sichtbar bleiben.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py`.
- **Umsetzung:** Die Drucknormierung für Volumen und z-Schnitt verwendet nun `log10(p)`. Der Außendruck bleibt die transparente Untergrenze; der höchste tatsächlich auftretende Druck bleibt die obere Farbgrenze. Die Farbskala zeigt logarithmische Druckstufen.
- **Prüfung:** Syntaxprüfung und HTML-Test mit künstlichen Drücken `0.11`, `1.0` und `2.0` erfolgreich. Keine echte Simulation gestartet.

## 2026-10-26 – Kontrastverstärkung der logarithmischen Farbskala getestet

- **Anforderung:** Druckwerte knapp oberhalb von `0.1` sollen noch deutlicher sichtbar sein.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und `Supernovae_3D.py`.
- **Umsetzung:** Nach der logarithmischen Normierung wird zusätzlich eine Potenztransformation mit `contrast_exponent=0.3` verwendet. Werte nahe der Hintergrundgrenze werden dadurch stärker auseinandergezogen; der exakte Hintergrunddruck bleibt bei null Sichtbarkeit.
- **Prüfung:** HTML-Erzeugung mit künstlichen Drücken `0.11`, `1.0` und `2.0` erfolgreich. Keine echte Simulation gestartet.

## 2026-10-26 – Kontrastparameter auf 0.5 geändert

- **Änderung:** In `Supernovae_3D.py` wurde `contrast_exponent` von `0.3` auf `0.5` gesetzt.
- **Bedeutung:** Die Kontrastverstärkung niedriger Drucküberschreitungen ist damit schwächer als bei `0.3`, aber weiterhin logarithmisch verstärkt.
- **Prüfung:** Parameteränderung statisch kontrolliert; keine Simulation gestartet.

## 2026-10-26 – Kontrastparameter auf 0.1 geändert

- **Änderung:** In `Supernovae_3D.py` wurde `contrast_exponent` von `0.5` auf `0.1` gesetzt.
- **Bedeutung:** Niedrige Drucküberschreitungen werden stärker hervorgehoben als bei den vorher getesteten Werten.
- **Prüfung:** Parameteränderung statisch kontrolliert; keine Simulation gestartet.

## 2026-10-26 – Prüfung der geplanten radialen 1D-Simulation

- **Datei:** `Supernovae_1D.py` wurde gefunden, ist derzeit jedoch leer.
- **Erforderlicher Modellwechsel:** Für eine radiale 1D-Simulation muss `geometry=SPHERICAL` zusammen mit `dimensionality=1` verwendet werden. `astronomix` setzt dafür unter anderem HLL, MUSCL sowie reflektierende innere und offene äußere Randbedingungen automatisch beziehungsweise gezielt.
- **Anfangszustand:** Der Radius kommt direkt aus `helper_data.geometric_centers`; ein 2D-/3D-Mittelpunkt entfällt. Es wird nur `velocity_x` übergeben. Die bisherige normierte Anfangsbedingung mit positiver Außen-Dichte und positivem Außen-Druck kann als vorläufige Annahme übernommen werden.
- **Darstellung:** Die vorhandenen Plotdateien erwarten 2D- beziehungsweise 3D-Felder. Für 1D wird eine eigene Linienanimation von Druck oder Dichte über dem Radius benötigt.
- **Status:** Noch kein 1D-Code erstellt und keine Simulation gestartet. Die äußere Radiusgröße, Auflösung und physikalischen Anfangswerte sind als Modellentscheidungen zu dokumentieren.

## 2026-10-26 – Prüfung des aktuellen Supernovae_1D.py

- **Aktueller Stand:** Das Skript enthält nun einen 1D-Entwurf, verwendet aber noch `geometry=CARTESIAN`, einen unnötigen Mittelpunkt-/Normierungsansatz, eine zusätzliche y-Geschwindigkeit und den 2D-Plotter.
- **Syntaxfehler:** `gas_pressure=p,p` erzeugt ein Tupel und muss `gas_pressure=p` lauten.
- **Erforderliche Modellkorrektur:** Für radiale 1D-Symmetrie muss `geometry=SPHERICAL` importiert und verwendet werden. Der Radius ist direkt `helper_data.geometric_centers`; ein `center` und `jnp.linalg.norm(..., axis=-1)` sind nicht erforderlich.
- **Erforderliche Zustandskorrektur:** In 1D nur `velocity_x=ux` an `construct_primitive_state` übergeben; `uy` entfällt.
- **Darstellung:** `Supernova_plot.py` erwartet 2D-Felder und ist für die 1D-Snapshots ungeeignet. Es wird ein eigener radialer Linienplot benötigt.
- **Prüfung:** Nur statische Codeanalyse; keine Simulation gestartet.

## 2026-10-26 – Aktuellen 1D-Code mit gewünschter HTML-Darstellung abgeglichen

- **Aktueller Befund:** `Supernovae_1D.py` verwendet `SPHEICAL` statt `SPHERICAL`, übergibt `velocity` statt `velocity_x` und importiert weiterhin den 2D-Plotter über `from Supernova_plot import ...`.
- **Darstellungsbefund:** Radiale 1D-Snapshots haben die Form `(Snapshots, Zellen)`. Die vorhandene interaktive 3D-HTML-Funktion erwartet dagegen `(Snapshots, Nx, Ny, Nz)` und kann daher nicht direkt mit der 1D-Simulation verwendet werden.
- **Erforderliche Entscheidung:** Für die physikalisch direkte 1D-Auswertung wird ein interaktiver radialer Plot benötigt. Eine 3D-Ansicht ist nur als abgeleitete Visualisierung möglich, indem das radiale Profil `p(r)` in ein kugelsymmetrisches 3D-Feld projiziert wird.
- **Prüfung:** Nur statische Codeanalyse; keine Simulation gestartet.

## 2026-10-26 – Pip-Installationen für Serverwechsel dokumentiert

- **Neue Datei:** `requirements_pde_gpu.txt` im Projektwurzelverzeichnis.
- **In diesem Chat ausgeführte Installationen:**
  - `python -m pip install --upgrade "jax[cuda12]"`; dadurch wurden die CUDA-12-JAX-Erweiterungen und NVIDIA-CUDA-Pythonpakete installiert, unter anderem `jax-cuda12-plugin==0.12.0.1`, `jax-cuda12-pjrt==0.12.0.1`, cuBLAS, cuDNN, cuFFT, cuSolver, cuSPARSE, NCCL und die CUDA-Runtime in den dort dokumentierten Versionen.
  - `python -m pip install --upgrade plotly`; installiert wurden `plotly==7.1.0` und `narwhals==2.27.1`.
- **Bereits vorhanden und nur verifiziert, nicht in diesem Installationsschritt installiert:** `jax==0.12.0.1`, `jaxlib==0.12.0.1`, `astronomix==0.6.6`, `numpy==2.5.2`, `matplotlib==3.11.1` und `Pillow==12.3.0`.
- **GPU-Hinweis:** Für die NVIDIA TITAN Xp muss die CUDA-12-Variante verwendet werden; die CUDA-13-JAX-Variante ist für diese GPU-Architektur nicht geeignet.

## 2026-10-26 – Interaktiven 1D-Plot erstellt

- **Ziel:** Die radiale 1D-Simulation soll nach ihrer manuellen Ausführung ähnlich bedienbar wie die interaktive 3D-Darstellung ausgewertet werden.
- **Neue Datei:** `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Umsetzung:** `save_interactive_1d_html(...)` erzeugt eine eingebettete Plotly-HTML-Datei mit dem Feldverlauf über dem Radius, Zeit-Slider sowie Start-/Pause-Schaltflächen. Unterstützt werden Druck und Dichte.
- **Anpassungen:** `Supernovae_1D.py` verwendet `SPHERICAL`, übergibt die 1D-Geschwindigkeit als `velocity_x` und ruft den neuen 1D-Plotter mit `radius=r` auf.
- **Prüfungen:** Beide Python-Dateien wurden syntaktisch geprüft. Die HTML-Erzeugung wurde mit künstlichen 1D-Snapshots getestet und erfolgreich mit zwei Frames durchgeführt.
- **Zusatzprüfung:** Der Aufbau eines kleinen 1D-Primitive-Zustands wurde erfolgreich getestet (`shape=(3, 8)`, radiale Koordinaten `shape=(8,)`). Der Test wurde anschließend mit `JAX_PLATFORMS=cpu` wiederholt, um jede GPU-Nutzung auszuschließen; eine Simulation oder ein Integrationslauf fand nicht statt.
- **Nicht durchgeführt:** Die eigentliche 1D-Simulation wurde nicht gestartet und keine GPU verwendet.
- **Einordnung:** Der Plot ist eine direkte radiale 1D-Darstellung. Eine drehbare 3D-Kugel wäre nur eine nachträgliche Projektion des radialen Profils und ist nicht Bestandteil dieser Datei.

## 2026-10-26 – Startkontrolle der radialen 1D-Simulation

- **Geprüft:** `Supernovae_1D.py` sowie `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Befund:** Die 1D-Konfiguration verwendet `SPHERICAL` und `dimensionality=1`; der Zustand wird mit `velocity_x` aufgebaut; der Plot-Import ist aus dem Projektwurzelverzeichnis auflösbar.
- **Ausgabe:** Nach der Simulation wird `supernova_1d.html` mit der radialen Druckanimation erzeugt.
- **Prüfung:** Beide Dateien wurden syntaktisch erfolgreich geprüft. Kein Simulationslauf wurde gestartet.

## 2026-10-26 – GIF-Ausgabe für die radiale 1D-Darstellung ergänzt

- **Anforderung:** Die 1D-Ergebnisse sollen direkt in VS Code geöffnet werden können, ohne eine interaktive HTML-Datei im Browser zu benötigen.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_1D.py` und `Supernovae_1D.py`.
- **Umsetzung:** Neue Funktion `save_1d_gif(...)` mit radialem Feldverlauf, Zeit-Titel und automatisch geschütztem Ausgabename. Der normale 1D-Lauf erzeugt nun `supernova_1d.gif`; die bestehende HTML-Funktion bleibt verfügbar.
- **Prüfung:** Syntaktische Prüfung und GIF-Test mit künstlichen Daten erfolgreich; der Test enthielt zwei Frames. Keine echte Simulation und keine GPU verwendet.

## 2026-10-26 – 3D-HTML-Ausgabe für Safari verkleinert

- **Ausgangslage:** Die 3D-HTML-Datei mit `100^3` Simulationszellen und 60 gespeicherten Zeitpunkten konnte in Safari möglicherweise wegen ihrer Größe nicht geladen werden.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernovae_3D.py`.
- **Änderungen:** `num_snapshots` wurde von `60` auf `20` reduziert. `num_cells=100` bleibt unverändert. Für die Darstellung wurde `cell_stride` von `2` auf `4` gesetzt; dadurch wird nur die Visualisierung ausgedünnt, nicht die numerische Simulation.
- **Prüfung:** Syntaxprüfung erfolgreich. Kein 3D-Simulationslauf gestartet.

## 2026-10-29 – Paperanalyse zum 3D-Sedov-Test

- **Ziel:** Den von der Betreuung vorgeschlagenen 3D-Sedov-Test aus `Praktikum_Datenzubereitung/Astronomix_Paper.pdf` fachlich verstehen und mit dem aktuellen 3D-Code abgleichen.
- **Paperbefund:** Der Test beschreibt eine adiabatische, hydrodynamische Sedov-Taylor-Druckwelle. Eine thermische Energie `E_expl=1` wird in eine kleine kugelförmige Region eines ansonsten homogenen Mediums mit `rho=1` und `p_amb=10^-4` eingebracht; die Anfangsgeschwindigkeit ist null.
- **Anfangsdruck:** Das Paper verwendet die geglättete Kugelfunktion `p(r)=p_amb+Delta_p*w(r)` mit `w(r)=1/2*[1-tanh((r-r_expl)/delta)]`. `Delta_p` wird zellvolumenbezogen so bestimmt, dass die überschüssige thermische Energie exakt `E_expl` ergibt. Explosionsradius und Glättungsbreite sind im betrachteten Paperabschnitt nicht numerisch festgelegt und bleiben daher offen.
- **Auswertung:** Bei `t=0.1` werden radiale Profile von Dichte, Geschwindigkeitsbetrag und Druck mit der analytischen selbstähnlichen Sedov-Taylor-Lösung verglichen. Die Paperabbildung verwendet `256^3` Zellen, radiale Bins und zeigt zusätzlich die individuellen Zellwerte.
- **Abgrenzung zum aktuellen Code:** `Praktikum_Datenzubereitung/Supernovae_3D.py` verwendet derzeit `100^3` Zellen, `rho=1` innen und `0.1` außen sowie `p=1` innen und `0.1` außen. Die Energie wird nicht auf `E_expl=1` normiert; damit ist der aktuelle Lauf noch keine Paper-Reproduktion.
- **Prüfung:** PDF lokal ausgelesen und Sedov-Gleichungen sowie Abbildungsbeschriftung visuell kontrolliert. Aktueller 3D-Code statisch gelesen. Keine Simulation, keine Inferenz und keine GPU verwendet.
- **Offene Entscheidungen:** genaue Geometrie und Randbedingungen des Paper-Setups, `r_expl`, `delta`, Solvervariante für die erste Reproduktion sowie Umgang mit der hohen Kosten von `256^3` Zellen müssen vor der Implementierung festgelegt oder aus der Referenzimplementierung rekonstruiert werden.

## 2026-10-29 – Vorbereitung eines höher aufgelösten 1D-Laufs

- **Ziel:** Die Form der radialen Druckwelle bei höherer 1D-Auflösung qualitativ untersuchen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernovae_1D.py`.
- **Änderungen:** `num_cells` wurde für den geplanten Vergleich von `100` auf `400` erhöht; die GIF-Ausgabe wurde auf `Praktikum_Datenzubereitung/supernova_1d_400cells.gif` umgestellt, damit das bisherige Ergebnis nicht überschrieben wird.
- **Physikalische Parameter:** Die bisherigen Anfangsbedingungen bleiben für diesen ersten Auflösungstest unverändert. Damit ist der Lauf noch keine Reproduktion des Paper-Sedov-Tests.
- **Startversuch:** Ein direkter Dateistart scheiterte vor der Simulation an `ModuleNotFoundError` für den Paketimport. Der anschließend vorbereitete Modulstart wurde vom Nutzer abgebrochen. Es wurde kein erfolgreicher Simulationslauf und keine GPU-Nutzung durchgeführt; ein Prozess läuft nicht weiter.
- **Vorgesehener Nutzerstart:** Aus dem Projektwurzelverzeichnis mit `JAX_PLATFORMS=cpu` als Python-Modul starten. Für einen direkten Vergleich mit Figure 4 wäre zusätzlich `t_end=0.1` statt `0.2` zu setzen.

## 2026-10-29 – Logarithmische Druckachse für die 1D-Darstellung

- **Ziel:** Die Druckdarstellung des 1D-Ergebnisses an die logarithmische Druckachse der Sedov-Abbildung im Paper anpassen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Umsetzung:** Für Druck wird sowohl im GIF-Plot als auch in der interaktiven HTML-Darstellung eine logarithmische y-Achse verwendet. Die Dichtedarstellung bleibt linear. Für den GIF-Plot werden nichtpositive Druckwerte mit einer Fehlermeldung abgewiesen.
- **Prüfung:** Nur Codeänderung; kein Simulationslauf und keine GPU verwendet.

## 2026-10-29 – Anpassungsplan für eine Reproduktion von Figure 4

- **Ziel:** Festlegen, welche Änderungen für den 3D-Sedov-Test aus Figure 4 des Astronomix-Papers erforderlich sind.
- **Ergebnis:** Die 1D-Simulation kann als Vorprüfung eines sphärischen Sedov-Profils dienen, reproduziert aber nicht die 3D-Gitterartefakte und die Darstellung von Figure 4. Für die Paper-Abbildung ist ein separater 3D-Cartesian-Lauf erforderlich.
- **Erforderliche Paperbedingungen:** `dimensionality=3`, `mhd=False`, uniformes `rho=1`, `p_amb=10^-4`, Nullgeschwindigkeit, `gamma=5/3`, `E_expl=1`, Druckprofil mit geglätteter Funktion `w(r)` und `Delta_p`-Normierung, Auswertung bei `t=0.1` und `256^3` Zellen.
- **Solver:** Für die erste Variante soll der Finite-Volume-Solver mit HLL und Minmod explizit gesetzt werden. HLLC und AM-HLLC wären getrennte Vergleichsläufe.
- **Auswertung:** Die bestehende 3D-HTML-Volumen-/Schnittdarstellung entspricht nicht Figure 4. Zusätzlich werden radiale Zellwerte, radiale Bins und Profile von Dichte, Geschwindigkeitsbetrag und Druck benötigt.
- **Offene Punkte:** `r_expl`, `delta`, genaue Box-/Randbedingungen sowie die analytische Sedov-Taylor-Referenz sind im betrachteten Paperabschnitt nicht numerisch beziehungsweise nicht als nutzbare Implementierung angegeben. Die lokal installierte `astronomix`-Datei `reference_solutions/sedov_solver.py` ist nur ein Platzhalter.
- **Prüfung:** Paper, aktueller 1D-/3D-Code und lokale astronomix-Testdateien gelesen. Kein Simulationslauf und keine GPU verwendet.

## 2026-10-29 – Abschlussprüfung des 1D-Sedov-Anfangszustands

- **Geprüfte Datei:** `Praktikum_Datenzubereitung/Supernovae_1D.py`.
- **Aktueller Stand:** `num_cells=512`, `t_end=0.1`, homogene Dichte `rho=1`, `p_amb=10^-4`, `E_expl=1`, geglättete Funktion `w(r)`, `delta=2 dr` und Zellvolumen-Normierung über `cell_volumes` sind im Code vorhanden.
- **Ausgabe:** Das Druck-GIF wird unter `Praktikum_Datenzubereitung/supernova_1d_512cells.gif` geschrieben.
- **Ergebnis:** Der Nutzer kann den Lauf nun CPU-only selbst starten. Es wurde durch Codex kein Simulationslauf gestartet und keine GPU verwendet.

## 2026-10-29 – Gemeinsame 1D-Profile für Dichte, Geschwindigkeit und Druck

- **Ziel:** Zusätzlich zum bisherigen Druck-GIF eine Darstellung der radialen Dichte und des Geschwindigkeitsbetrags analog zu Figure 4 vorbereiten.
- **Geänderte Datei:** Ausschließlich `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Umsetzung:** Neue Funktion `save_1d_profiles_gif(...)` mit drei nebeneinanderliegenden Profilen für `rho`, `|v|` und `p` gegen den Radius. Die Druckachse ist logarithmisch, Dichte und Geschwindigkeit sind linear skaliert. Die Geschwindigkeit wird als Betrag der 1D-Komponente dargestellt.
- **Bewusste Abgrenzung:** `Supernovae_1D.py` wurde nicht verändert. Der Nutzer ergänzt Import und Funktionsaufruf selbst, damit der Simulationsablauf nachvollziehbar bleibt.
- **Prüfung:** Syntaxprüfung erfolgreich. Künstlicher Test mit zwei kleinen Snapshots erfolgreich; Testausgabe `/tmp/sedov_profiles_test.gif`. Keine Simulation und keine GPU verwendet.

## 2026-10-29 – Startprüfung vor dem 1D-Profillauf

- **Geprüfte Dateien:** `Praktikum_Datenzubereitung/Supernovae_1D.py` und `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Befund:** Beide Dateien sind syntaktisch gültig. `Supernovae_1D.py` importiert `save_1d_profiles_gif`, ruft die Funktion aber derzeit noch nicht auf; ein Start würde daher nur das bisherige Druck-GIF erzeugen.
- **Parameterhinweis:** Aktuell sind `num_cells=64` eingestellt, während der Druck-Ausgabename noch `512cells` enthält. Das ist kein Laufzeitfehler, aber die Benennung ist irreführend und sollte vom Nutzer angepasst werden.
- **Ergebnis:** Nach Ergänzung des Profilaufrufs kann der Nutzer den CPU-only-Lauf selbst starten. Codex hat keinen Simulationslauf gestartet und keine GPU verwendet.

## 2026-10-29 – Dynamische y-Achsen der 1D-Profilanimation

- **Ziel:** Kleine momentane Geschwindigkeits-, Dichte- und Druckwerte sollen in der gemeinsamen Profilanimation weiterhin gut sichtbar bleiben.
- **Geänderte Datei:** Ausschließlich `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Umsetzung:** Die drei y-Achsen werden in jedem Animationsframe neu gesetzt. Der aktuelle Maximalwert erhält standardmäßig fünf Prozent Abstand zum oberen Rand (`headroom=1.05`). Für Dichte und Geschwindigkeit beginnt die Achse bei null; für den logarithmischen Druck werden positive momentane Minimal- und Maximalwerte verwendet.
- **Prüfung:** Syntaxprüfung und künstlicher Test mit zwei Profilframes erfolgreich (`/tmp/sedov_profiles_dynamic_test.gif`). Keine Simulation und keine GPU verwendet.

## 2026-10-29 – Größerer oberer Rand für den Druckplot

- **Ziel:** Verhindern, dass das momentane Druckmaximum in der logarithmischen Achse optisch direkt am oberen Plotrand liegt.
- **Geänderte Datei:** Ausschließlich `Praktikum_Datenzubereitung/Supernova_plot_1D.py`.
- **Umsetzung:** Der dynamische obere Rand des Druckplots wurde unabhängig von Dichte und Geschwindigkeit auf `pressure_headroom=1.15` erhöht, also etwa 15 Prozent oberhalb des momentanen Druckmaximums gesetzt. Der bisherige Rand für Dichte und Geschwindigkeit bleibt bei `headroom=1.05`.
- **Prüfung:** Syntaxprüfung erfolgreich. Kein Simulationslauf und keine GPU verwendet.

## 2026-10-29 – Sedov-Anfangsbedingungen in Supernovae_3D.py übernommen

- **Ziel:** Die 3D-Simulation auf dieselben Sedov-Anfangsbedingungen wie den aktuellen 1D-Test umstellen.
- **Geänderte Datei:** Ausschließlich `Praktikum_Datenzubereitung/Supernovae_3D.py`.
- **Umsetzung:** Homogene Dichte `rho=1`, Umgebungsdruck `p_amb=10^-4`, Nullgeschwindigkeit, Explosionsenergie `E_expl=1`, geglättetes `w(r)` mit `r_expl=0.1` und `delta=2 dr`, sowie Energie-Normierung über das konstante kartesische Zellvolumen. Die Endzeit wurde auf `t_end=0.1` gesetzt. Die Ausgabe heißt nun `supernova_3d_sedov.html`.
- **Auflösung:** Die aktuell im Code vorhandene Pilotauflösung `64^3` wurde beibehalten. Die Paperauflösung `256^3` ist nicht gestartet.
- **Prüfung:** Syntaxprüfung erfolgreich. Kein 3D-Simulationslauf und keine GPU verwendet.

## 2026-10-29 – 3D-Ausgabe auf radiale Profile umgestellt

- **Ziel:** Für den 3D-Sedov-Lauf ausschließlich radiale Profile von Dichte, Geschwindigkeitsbetrag und Druck erzeugen; die räumliche HTML-Darstellung wird für diese Aufgabe nicht benötigt.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und `Praktikum_Datenzubereitung/Supernovae_3D.py`.
- **Umsetzung:** Neue Funktion `save_3d_radial_profiles_gif(...)`. Die kartesischen 3D-Zellen werden nach Abstand zum Boxzentrum radial gebinnt; pro Bin werden Mittelwerte von `rho`, `|v|` und `p` berechnet. Es werden drei nebeneinanderliegende Profile erzeugt, mit dynamischen y-Achsen sowie logarithmischer Druckachse. `Supernovae_3D.py` ruft nun diese GIF-Ausgabe statt der HTML-Volumendarstellung auf.
- **Ausgabe:** `Praktikum_Datenzubereitung/supernova_3d_radial_profiles_64cells.gif`.
- **Prüfung:** Syntaxprüfung und künstlicher 3D-Profiltest erfolgreich (`/tmp/sedov_3d_profiles_test.gif`). Keine Simulation und keine GPU verwendet.

## 2026-10-29 – Vergleich gemeinsamer 1D-/3D-Sedov-Profile vorbereitet

- **Ziel:** Dichte, Geschwindigkeitsbetrag und Druck der 1D- und 3D-Simulation bei demselben Zeitpunkt gemeinsam in drei Panels vergleichen.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_1D.py`, `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und neu `compare_sedov_profiles.py`.
- **Umsetzung:** Die bestehenden 1D- und 3D-Profil-GIF-Funktionen speichern zusätzlich komprimierte numerische Profildaten als `.npz`. Das Vergleichsskript wählt den jeweils nächstliegenden Zeitpunkt, interpoliert die 1D-Werte auf die gültigen 3D-Radien und erzeugt drei gemeinsame Panels. 1D wird rot, 3D blau dargestellt; der Druck erhält eine logarithmische y-Achse.
- **Ausgabe:** Standardmäßig `Praktikum_Datenzubereitung/sedov_1d_3d_comparison_t010.png`. Bei bereits vorhandenen nummerierten Datendateien wird die zuletzt erzeugte passende Datei verwendet.
- **Prüfung:** Syntaxprüfung und künstlicher End-to-End-Vergleichstest erfolgreich (`/tmp/compare_result.png`). Keine Simulation und keine GPU verwendet.
- **Nächster Schritt:** Beide Simulationen müssen nach dieser Änderung erneut vom Nutzer ausgeführt werden, damit die `.npz`-Profildateien entstehen. Danach kann das Vergleichsskript gestartet werden.

## 2026-10-29 – Animierter gemeinsamer 1D-/3D-Profilvergleich

- **Anforderung:** Der 1D-/3D-Vergleich soll nicht nur den letzten Zustand als PNG, sondern die zeitliche Entwicklung als gemeinsames GIF zeigen.
- **Geänderte Datei:** `compare_sedov_profiles.py`.
- **Umsetzung:** Das Skript erzeugt nun ein animiertes GIF mit drei Panels. In jedem Frame werden die zeitlich nächstliegenden 1D- und 3D-Profile auf gemeinsame Radien gebracht, 1D rot und 3D blau gezeichnet. Die y-Achsen werden gemeinsam aus beiden Kurven skaliert; der Druck bleibt logarithmisch.
- **Standardausgabe:** `Praktikum_Datenzubereitung/sedov_1d_3d_comparison.gif`.
- **Prüfung:** Syntaxprüfung und künstlicher animierter Vergleichstest erfolgreich (`/tmp/compare_animation.gif`). Keine Simulation und keine GPU verwendet.

## 2026-10-29 – Radiusachse im animierten 1D-/3D-Vergleich korrigiert

- **Befund:** Die gespeicherten Radien waren korrekt (`1D` ungefähr `0…1`, `3D` ungefähr `0…0.85`). In der GIF-Animation blieb jedoch die automatische Matplotlib-Startgrenze der zunächst leeren Linien bei ungefähr `-0.05…0.05` bestehen.
- **Geänderte Datei:** `compare_sedov_profiles.py`.
- **Korrektur:** Die x-Achse wird nun in jedem Frame explizit von `0` bis zum maximalen gemeinsamen Radius gesetzt.
- **Prüfung:** Vergleichs-GIF aus den vorhandenen Profildaten neu erzeugt und visuell kontrolliert (`/tmp/actual_compare_fixed.gif`). Keine Simulation und keine GPU verwendet.

## 2026-10-29 – 3D-Scatterpunkte entlang der zentralen x-Achse

- **Anforderung:** Für den 1D-/3D-Vergleich sollen keine radialen 3D-Mittelwerte, sondern einzelne 3D-Zellen auf einer zentralen Achse verwendet werden.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und `compare_sedov_profiles.py`.
- **Umsetzung:** Die 3D-Profilfunktion speichert zusätzlich die Zellen der x-Achse durch das Explosionszentrum (`y` und `z` jeweils möglichst nahe `0.5`). Der Vergleich verwendet diese Werte als blaue Scatterpunkte gegen `r=|x-0.5|`; die 1D-Werte bleiben rote Linien. Die drei Panels für Dichte, Geschwindigkeit und Druck bleiben erhalten.
- **Wichtig:** Die vorhandenen 3D-`.npz`-Dateien enthalten diese Achsendaten noch nicht. Der 3D-Lauf muss nach dieser Änderung erneut durch den Nutzer ausgeführt werden; danach kann das neue Vergleichs-GIF erzeugt werden.
- **Prüfung:** Syntaxprüfung und künstlicher Achsen-Scattertest erfolgreich (`/tmp/axis_compare.gif`). Keine Simulation und keine GPU verwendet.

## 2026-10-29 – Vollständige 3D-Zellpunktwolke im Vergleich

- **Befund:** Eine einzelne zentrale x-Achse erzeugt pro Radius nur einzelne Werte und kann deshalb keine sichtbare Streuung wie in Figure 4 zeigen.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernova_plot_3D.py` und `compare_sedov_profiles.py`.
- **Umsetzung:** Die 3D-Profilfunktion speichert nun zusätzlich Radius, Dichte, Geschwindigkeitsbetrag und Druck jeder einzelnen 3D-Zelle für alle Snapshots. Das Vergleichs-GIF verwendet diese vollständige Zellmenge als graue Scatterpunktwolke; die 1D-Profile bleiben rote Linien. Die drei Panels und die logarithmische Druckachse bleiben erhalten.
- **Ressourcenhinweis:** Wegen der Datenmenge ist die aktuelle `64^3`-Auflösung für diesen animierten Vergleich vorgesehen. Eine `256^3`-Punktwolke über viele Snapshots wäre deutlich speicher- und zeitaufwendiger.
- **Prüfung:** Syntaxprüfung und künstlicher vollständiger Zell-Scattertest erfolgreich (`/tmp/cells_compare.gif`). Keine Simulation und keine GPU verwendet.
- **Nächster Schritt:** Der 3D-Lauf muss nach dieser Änderung erneut durch den Nutzer ausgeführt werden, damit die vollständigen Zellwerte in der `.npz`-Datei gespeichert werden.

## 2026-10-29 – 3D-Mittelwertlinie im Zell-Scattervergleich beibehalten

- **Anforderung:** Zusätzlich zur grauen Punktwolke aller 3D-Zellen soll weiterhin die gemittelte blaue 3D-Kurve sichtbar bleiben.
- **Geänderte Datei:** `compare_sedov_profiles.py`.
- **Umsetzung:** Der animierte Vergleich zeichnet nun gleichzeitig die rote 1D-Kurve, den blauen radialen 3D-Mittelwert und die grauen Einzelzellwerte. Die y-Achsenskalierung berücksichtigt alle drei Darstellungen.
- **Prüfung:** Syntaxprüfung, synthetischer GIF-Test und visuelle Kontrolle erfolgreich (`/tmp/cells_compare_blue.gif`). Kein Simulationslauf und keine GPU verwendet.
- **Nächster Schritt:** Nach einem neuen 3D-Lauf kann der Nutzer das Vergleichs-GIF mit den erzeugten `.npz`-Dateien starten.

## 2026-10-29 – Importpfad beim Start von Supernovae_3D korrigiert

- **Befund:** Der Start aus `Praktikum_Datenzubereitung` mit `python -u Supernovae_3D.py` schlug beim Import `Praktikum_Datenzubereitung.Supernova_plot_3D` mit `ModuleNotFoundError` fehl.
- **Ursache:** Beim direkten Start aus dem Unterverzeichnis liegt der Projektordner nicht im Python-Suchpfad als Paket-Elternverzeichnis.
- **Lösung:** `Supernovae_3D.py` wird aus dem Projekt-Hauptverzeichnis mit `python -m Praktikum_Datenzubereitung.Supernovae_3D` gestartet. Der abgebrochene Versuch erreichte die Simulation nicht; keine GPU und kein Simulationslauf wurden ausgeführt.

## 2026-10-29 – CUDA-JAX für den 3D-Lauf geprüft

- **Freigabe:** Der Nutzer hat die aktuell unbenutzten GPUs auf `compgpu3` für den 3D-Lauf freigegeben.
- **Prüfung:** Im Environment `pde` wurden `jax==0.12.0.1` und `jaxlib==0.12.0.1` erkannt; JAX meldet neun `CudaDevice`-Geräte. Es wurde dabei keine Simulation gestartet.
- **Empfehlung:** Für den 64³-Pilotlauf wird nur `GPU 0` sichtbar gemacht. Das vermeidet eine unnötige Belegung aller GPUs; die übrigen Geräte bleiben frei.

## 2026-10-29 – Analytische Sedov-Taylor-Lösung vor dem Plotvergleich erklärt

- **Ziel:** Vor einer Implementierung klären, was die analytische Referenzlösung des Sedov-Problems beschreibt.
- **Bezug zum aktuellen Code:** `Supernovae_1D.py` verwendet `SPHERICAL` und ist damit ein eindimensionales Kugelsymmetrie-Modell; `Supernovae_3D.py` verwendet ein kartesisches 3D-Gitter, dessen Zellwerte radial ausgewertet werden.
- **Inhalt:** Die Sedov-Taylor-Lösung beschreibt eine starke, selbstähnliche Kugelwelle aus einer idealisierten Punktenergie in homogenem Medium. Die Schockfront folgt `R(t) ∝ (E t²/rho_0)^(1/5)` für drei Raumdimensionen. Die vollständigen Dichte-, Geschwindigkeits- und Druckprofile sind selbstähnliche Funktionen von `r/R(t)`.
- **Einschränkungen:** Die numerischen Anfangsbedingungen besitzen eine endliche geglättete Explosionskugel und einen kleinen Hintergrunddruck. Deshalb ist insbesondere der frühe numerische Zustand nicht exakt identisch mit der idealisierten analytischen Lösung.
- **Status:** Nur Erklärung und Dokumentation; keine Codeänderung und kein Simulationslauf.

## 2026-10-29 – Datei für analytische Sedov-Taylor-Referenzprofile erstellt

- **Ziel:** Eine separate analytische Referenz erzeugen, die später als grüne Kurve in den 1D-/3D-Vergleich aufgenommen werden kann.
- **Neue Datei:** `sedov_analytic.py`.
- **Umsetzung:** Für `gamma=5/3` werden die geschlossenen parametrischen Sedov-Profile für Dichte, radiale Geschwindigkeit und Druck ausgewertet. Die Energie-Normierung liefert `beta` numerisch aus dem Energieintegral. Die Datei erzeugt eine komprimierte `.npz`-Datei mit Zeitpunkten, Radien, Profilen, Schockradien und Schockgeschwindigkeiten.
- **Normierung:** Standardwerte sind `E_expl=1`, `rho_0=1`, `p_amb=1e-4`, `t_end=0.1`; wegen der Singularität der idealen Punkt-Explosion beginnt die analytische Zeitserie standardmäßig bei `t_start=1e-4` statt bei exakt `t=0`.
- **Prüfung:** Syntaxprüfung und lokale Profilprüfung erfolgreich. Die berechnete Sedov-Konstante beträgt `beta=1.151143`, der Schockradius bei `t=0.1` beträgt ungefähr `0.4583`. Kein hydrodynamischer Simulationslauf und keine GPU verwendet.
- **Nächster Schritt:** Die erzeugte analytische `.npz`-Datei in `compare_sedov_profiles.py` als grüne Linie einbinden.

## 2026-10-29 – Analytische Sedov-Kurve in das Vergleichs-GIF eingebunden

- **Ziel:** Die analytische Referenz als grüne Kurve gemeinsam mit den numerischen 1D-/3D-Ergebnissen darstellen.
- **Geänderte Datei:** `compare_sedov_profiles.py`.
- **Umsetzung:** Das Zell-Scatter-GIF lädt nun standardmäßig `Praktikum_Datenzubereitung/sedov_analytic_profiles.npz` und zeichnet in jedem Panel zusätzlich `Sedov analytisch` als grün gestrichelte Linie. Die Zeitpunkte werden jeweils dem nächstliegenden analytischen Zeitpunkt zugeordnet. Die Achsenskalierung berücksichtigt rote 1D-Linie, blaue 3D-Mittelwertlinie, grüne analytische Linie und graue 3D-Zellwolke.
- **Sonderfall:** Im numerischen Anfangsframe bei exakt `t=0` bleibt die analytische Linie leer, weil die ideale Punkt-Explosion dort singulär ist. Ab positiven Zeiten wird sie gezeichnet.
- **Prüfung:** Syntaxprüfung, synthetischer GIF-Test und visuelle Kontrolle eines positiven Zeitframes erfolgreich (`/tmp/cells_compare_analytic_fixed.gif`, `/tmp/cells_compare_analytic_frame1.png`). Keine Simulation und keine GPU verwendet.

## 2026-10-30 – Schreibweise Supernova vereinheitlicht

- **Ziel:** Die bisher uneinheitliche beziehungsweise fehlerhafte Schreibweise `Supanova`/`supanova` im Projekt auf `Supernova`/`supernova` korrigieren.
- **Umbenannte Quellcode-Dateien:** `Supernova_plot.py`, `Supernova_plot_1D.py`, `Supernova_plot_3D.py` und `Supernovae_2D.py`.
- **Umbenannte Ergebnisdateien:** Vorhandene GIF-, HTML-, NPZ- und Logdateien mit `supanova` im Dateinamen wurden entsprechend umbenannt. Inhalte der Ergebnisdateien, insbesondere der großen Logdatei, wurden nicht verändert.
- **Aktualisierte Referenzen:** Imports, Standardausgabepfade, `AGENTS.md` und die bisherigen Protokollverweise verwenden nun die Schreibweise `Supernova` beziehungsweise `Supernovae`.
- **Prüfungen:** Keine alte Schreibweise mehr in Python-, Markdown- oder Textdateien gefunden. Die acht Python-Dateien wurden mit `ast.parse` syntaktisch geprüft. Keine Simulation und keine GPU verwendet.

## 2026-10-30 – Laufstart und Wiederaufnahme nach VS-Code-Abbruch dokumentiert

- **Anlass:** Für den geplanten 256er-Sedov-Vergleich besteht die Sorge, dass VS Code während des langen 3D-Laufs scheinbar stehen bleibt und ein neuer Chat erforderlich wird.
- **Aktueller Codezustand:** 1D und 3D verwenden `num_cells=256`, beide verwenden `num_snapshots=60`, `t_end=0.1`, `C_cfl=0.4`, `gamma=5/3` und `E_expl=1.0`. Die 3D-Ausgabe verwendet `num_bins=128`.
- **Startstrategie:** Die Läufe werden aus dem Projekt-Hauptverzeichnis nacheinander mit `JAX_PLATFORMS=cpu` und dem Micromamba-Interpreter `/export/home/bgschwen/micromamba/envs/pde/bin/python` gestartet. Zuerst 1D, danach 3D; kein paralleler Start.
- **Ausgaben:** Erwartet werden `supernova_1d_profiles_256cells.gif/.npz` und `supernova_3d_radial_profiles_256cells.gif/.npz`. Danach kann `compare_sedov_profiles.py` mit diesen Dateien und `sedov_analytic_profiles.npz` ausgeführt werden.
- **Wiederaufnahme:** Nach einem Abbruch soll ein neuer Chat zuerst den Prozessstatus, die letzte Konsolenausgabe und die vorhandenen 256er-Dateien prüfen. Es darf keine zweite Simulation gestartet werden, solange ein vorheriger Prozess noch läuft. Die exakten CPU-Kommandos und der Vergleichsbefehl sind zusätzlich dauerhaft in `AGENTS.md` hinterlegt.
- **Durchführung:** In diesem Dokumentationsschritt wurde keine Simulation gestartet und keine GPU verwendet.

## 2026-10-30 – Statuskontrolle des laufenden 256³-3D-Laufs

- **Lauf:** `JAX_PLATFORMS=cpu ... -m Praktikum_Datenzubereitung.Supernovae_3D` mit `num_cells=256` und `num_snapshots=60`.
- **Beobachtung:** Die Fortschrittsanzeige stand nach den ersten Minuten weiterhin bei `0.00 %`, der Prozess lief jedoch aktiv mit ungefähr `986 %` CPU-Auslastung. Der beobachtete Prozess hatte eine Laufzeit von etwa 2:39 Minuten und belegte ungefähr 32 GB RAM.
- **Ressourcenprüfung:** Der Rechner verfügte zum Prüfzeitpunkt über etwa 503 GiB Arbeitsspeicher insgesamt und etwa 382 GiB verfügbaren Speicher. Es wurde keine GPU verwendet.
- **Interpretation:** Der Stand spricht für aktive Initialisierung beziehungsweise JAX-Kompilierung und nicht für einen nachgewiesenen Stillstand. Der Lauf soll nicht parallel ein zweites Mal gestartet werden; bei weiteren Kontrollen sind Prozessstatus, CPU-Auslastung, Speicher und die letzte Konsolenausgabe zu prüfen.

## 2026-10-30 – 256³-CPU-Lauf auf Nutzerwunsch abgebrochen

- **Abbruch:** Der laufende CPU-Prozess `Supernovae_3D` mit PID `273525` wurde auf ausdrücklichen Nutzerwunsch beendet.
- **Grund:** Der Nutzer möchte den 256³-Lauf anschließend auf einer GPU ausführen.
- **Kontrolle:** Eine anschließende Prozessprüfung ergab keinen laufenden Prozess mit dieser PID.
- **GPU-Status:** Noch kein GPU-Lauf gestartet. Die konkrete GPU muss vor dem Start vom Nutzer festgelegt und freigegeben werden.

## 2026-10-30 – Nutzer startet Läufe künftig selbst

- **Entscheidung:** Codex soll künftig keine Simulations-, Trainings- oder Auswertungsläufe selbst starten, sondern nur Konfigurationen prüfen und die passenden Kommandos bereitstellen.
- **GPU-Prüfung:** Auf `compgpu2` wurde nach Nutzerangabe GPU 2 ausschließlich durch einen kurzen JAX-Gerätetest geprüft. Mit `CUDA_VISIBLE_DEVICES=2` und `JAX_PLATFORMS=cuda,cpu` wurde `CudaDevice(id=0)` erkannt.
- **Wichtig:** Es wurde kein 1D- oder 3D-Simulationslauf gestartet. GPU 2 und GPU 3 waren zum Prüfzeitpunkt nahezu frei.

## 2026-10-30 – Herleitung der analytischen Sedov-Taylor-Referenz erklärt

- **Anlass:** Die Herkunft der in `sedov_analytic.py` verwendeten Formeln war unklar.
- **Erklärung:** Die Lösung basiert auf den sphärischen Euler-Gleichungen, der starken Rankine-Hugoniot-Sprungbedingung, der selbstähnlichen Variablen `xi=r/R(t)` und der parametrischen Sedov-Lösung für `gamma=5/3` aus den Gleichungen (7.28)–(7.30) der angegebenen Vorlesungsnotizen von Gordon I. Ogilvie.
- **Zuordnung:** Der Schockradius `R=beta*(E*t**2/rho_0)**(1/5)` folgt aus Dimensionsanalyse; `shock_speed=2*R/(5*t)` folgt durch Ableiten. Die Konstante `beta` wird durch das Gesamtenergieintegral numerisch normiert.
- **Wichtige Einschränkung:** Die Referenzlösung beschreibt eine ideale Punkt-Explosion mit vernachlässigbarem Umgebungsdruck. Die numerische Simulation besitzt dagegen eine endliche geglättete Explosionsregion, einen kleinen Hintergrunddruck und ein kartesisches Gitter.
- **Ergebnis:** Die Bedeutung der dimensionslosen Profile, des Parameters `v` und der Rückskalierung auf Dichte, Geschwindigkeit und Druck wurde fachlich erläutert. Keine Codeänderung und kein Simulationslauf.

## 2026-10-30 – Animierte 3D-Schnittflächen aus gespeicherten Sedov-Daten

- **Ziel:** Für die 3D-Sedov-Simulation drei zeitabhängige räumliche Schnittflächen von Dichte `rho`, Geschwindigkeitsbetrag `|v|` und Druck `p` in der zentralen x-y-Ebene darzustellen.
- **Neue Datei:** `plot_3d_slices.py`.
- **Umsetzung:** Der Plotter liest die bereits von `save_3d_radial_profiles_gif(...)` gespeicherten Felder `cell_density`, `cell_velocity`, `cell_pressure` und `time_points` aus einer `.npz`-Datei. Standardmäßig wird die zentrale Gitterebene `z_index=nz//2` verwendet. Bei der aktuellen Box von `0` bis `1` entspricht dies physikalisch `z≈0.5` beziehungsweise der zentrierten Koordinate `z'=0`.
- **Darstellung:** Drei nebeneinanderliegende x-y-Felder; lineare Farbskalen für Dichte und Geschwindigkeit, logarithmische Farbskala für den positiven Druck. Die Animation wird als GIF gespeichert, bestehende Dateien werden automatisch nummeriert.
- **Parameter:** Standardmäßig `box_size=1.0`, zentrale z-Ebene, `fps=10` und `interval=100` ms. Eine andere Ebene kann über `--z-index` gewählt werden.
- **Prüfung:** Statische Syntaxprüfung von `plot_3d_slices.py` erfolgreich. Kein neuer Simulationslauf und keine GPU-Nutzung durch Codex.
- **Nächster Schritt:** Nach Vorliegen der 128er-Profildatei den Plotter manuell auf dem Server ausführen und das erzeugte GIF visuell prüfen.

## 2026-11-02 – Fortsetzung der Projektarbeit in einer Zellij-Session

- **Dokumentation:** Der Nutzer führt diesen Chat mit Codex innerhalb einer Zellij-Session, um die Arbeit am Supernova-Projekt fortzusetzen.
- **Hinweis:** Der genaue Name beziehungsweise die technische Kennung der Zellij-Session ist nicht dokumentiert.

## 2026-11-02 – Neue Zielsetzung: Supernova in turbulentem Medium

- **Anforderung aus der Betreuung:** Vor der Supernova soll zunächst ein turbulentes Medium erzeugt werden. Die Supernova wird erst nach einer kurzen Vorlaufzeit beziehungsweise nach einer geeigneten turbulenten Crossing-/Wirbelzeit in diesen Zustand eingebracht.
- **Wichtige Abgrenzung:** Die bisherige 128er-Simulation mit homogenem Medium, Nullgeschwindigkeit und kugelsymmetrischer Druckerhöhung ist nur ein idealisierter Sedov-Test. Sie bildet noch nicht die eigentliche Zielsimulation mit eingebauten Strömungen ab.
- **Lokale astronomix-API geprüft:** Die installierte Version enthält `TurbulentForcingConfig` mit `turbulent_forcing`, `ou_forcing` und `vacuum_protection` sowie `TurbulentForcingParams` mit `energy_injection_rate`, `correlation_time`, `forcing_wavenumber` und `forcing_amplitude`.
- **Begriffsklärung:** Ein Parameter mit dem exakten Namen `turbulent_crossing_time` wurde in der installierten Version nicht gefunden. `correlation_time` der Ornstein-Uhlenbeck-Forcierung ist als ungefähr eine Eddy-Turnover-Zeit dokumentiert. Die tatsächliche Crossing-Zeit muss aus charakteristischer Länge und RMS-Geschwindigkeit des erzeugten Mediums bestimmt oder mit der Betreuung festgelegt werden.
- **Geplanter Ablauf:** (1) turbulente Forcierung einschalten und ein homogenes Medium bis zu einer festzulegenden Vorlaufzeit entwickeln, (2) den turbulenten Zustand einschließlich Geschwindigkeit und Druck speichern, (3) die Forcierung deaktivieren oder gemäß Versuchsdefinition fortführen, (4) die Supernova-Energie in diesem Zustand einbringen und (5) die räumlichen Geschwindigkeitsvektoren zusätzlich zu Dichte, Geschwindigkeitsbetrag und Druck auswerten.
- **Offene Entscheidungen:** genaue Definition der Crossing-Zeit, Vorlaufdauer, Forcierungsmethode (weiß oder OU), `forcing_wavenumber`, Forcierungsamplitude beziehungsweise Energieinjektionsrate, Randbedingungen, Speicherung des Zwischenzustands und ob die Turbulenz während der Supernova weiter angetrieben wird.
- **Prüfung:** Nur lokale Quelldateien und vorhandene Ergebnisdaten gelesen; kein Simulationslauf gestartet. Ein unbeschränkter Import von `astronomix` löste einmal JAX-CUDA-Geräteinitialisierung und Backend-/Speicherwarnungen aus, aber keine Simulation oder numerische Auswertung. Weitere Paketinspektionen erfolgen mit `JAX_PLATFORMS=cpu` beziehungsweise ohne Import.

## 2026-11-02 – Skript für das turbulente Anfangsmedium erstellt

- **Ziel:** Einen getrennten ersten Simulationsabschnitt für das turbulente Medium bereitstellen, bevor die Supernova-Energie eingebracht wird.
- **Neue Datei:** `Praktikum_Datenzubereitung/anfangsmedium.py`.
- **Umsetzung:** 3D-kartesisches homogenes Medium, zeitlich korrelierte Ornstein-Uhlenbeck-Forcierung, reproduzierbarer Zufallsseed, konfigurierbare Vorlaufzeit und Forcierungsparameter sowie Speicherung des finalen `primitive_state` als komprimierte `.npz`-Datei.
- **Vorläufige Defaultwerte:** `num_cells=128`, `box_size=1`, `t_end=1`, `rho=1`, `p=1`, `gamma=5/3`, `C_cfl=0.4`, `seed=42`, `correlation_time=1`, `forcing_wavenumber=4`, `forcing_amplitude=1`. Diese Werte sind Pilotparameter und noch nicht als Forschungsreferenz festgelegt.
- **Randbedingungen:** Periodische Randbedingungen sind der vorläufige Standard, da die Forcierung ein geschlossenes turbulentes Medium in einer Box erzeugen soll. Über `--boundary open` kann dies für einen Vergleich geändert werden.
- **Speicherung:** Standardausgabe ist `Praktikum_Datenzubereitung/turbulent_medium_128cells.npz`; gespeichert werden Endzustand, Zeitpunkte, Massen-/Energiediagnosen, Variablenindizes und JSON-Metadaten.
- **Bewusste Abgrenzung:** Das Skript führt keine Supernova aus und erzeugt noch keine zweite Phase mit Energieeintrag. Der gespeicherte Zustand ist für ein späteres Supernova-Skript vorgesehen.
- **Prüfung:** Syntaxprüfung, `git diff --check` und CPU-only-Konfigurations-Dry-Run mit `16^3` Zellen erfolgreich. Der Dry-Run bestätigte `state shape=(5,16,16,16)`, aktivierte OU-Forcierung und periodische Randbedingungen. Keine Zeitschrittintegration, keine Simulation und keine GPU-Nutzung.
- **Offen:** Die Defaultwerte, die genaue turbulente Crossing-/Eddy-Zeit, die Vorlaufdauer und die Frage, ob die Forcierung während der Supernova weiterläuft, müssen mit der Betreuung abgestimmt werden.

## 2026-11-02 – GIF-Darstellung des turbulenten Anfangsmediums ergänzt

- **Ziel:** Die Entstehung des turbulenten Mediums zeitlich als GIF darstellen und die Strömungsrichtungen sichtbar machen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/anfangsmedium.py` unterstützt nun `--save-snapshots`. Bei Aktivierung werden die vollständigen Zwischenzustände zusätzlich zum finalen Zustand gespeichert.
- **Neue Datei:** `Praktikum_Datenzubereitung/plot_anfangsmedium.py` liest diese Snapshots und erzeugt einen zentralen z-Schnitt mit Dichte, Geschwindigkeitsbetrag, logarithmischem Druck sowie Geschwindigkeitsvektoren.
- **Ausgaben:** Das Plot-Skript erzeugt standardmäßig `Praktikum_Datenzubereitung/turbulent_medium_slices_128cells.gif`; vorhandene Dateien werden automatisch nummeriert.
- **Speicherhinweis:** Vollständige 3D-Zwischenzustände sind groß. Die Snapshot-Speicherung ist deshalb optional und nicht der Standard des Medium-Skripts.
- **Prüfung:** Beide Dateien wurden syntaktisch geprüft und mit `git diff --check` kontrolliert. Keine Simulation, keine GIF-Erzeugung aus echten Turbulenzdaten und keine GPU-Nutzung durch Codex.
- **Nächster manueller Ablauf:** Das Medium mit `--save-snapshots` erzeugen und anschließend `plot_anfangsmedium.py` mit dem tatsächlich ausgegebenen NPZ-Pfad starten.

## 2026-11-02 – Erster Medium-Lauf ohne Snapshots abgebrochen

- **Ausgangslage:** Der Nutzer startete `Praktikum_Datenzubereitung.anfangsmedium` auf `compgpu2` mit `JAX_PLATFORMS=cpu`, jedoch ohne `--save-snapshots`.
- **Beobachtung:** Der CPU-Lauf erreichte ungefähr `4.8 %` Fortschritt. Die Meldung zur Auswahl des NATIVE_JAX-Backends war erwartetes CPU-Verhalten.
- **Abbruch:** Auf ausdrücklichen Nutzerwunsch wurde der Prozess mit PID `1544500` zunächst per `SIGINT` und anschließend per `SIGTERM` beendet. Eine abschließende Prozessprüfung ergab keinen laufenden Prozess mehr.
- **Ergebnis:** Der Lauf wurde vor dem regulären Speichern beendet. Da keine Snapshots aktiviert waren, hätte der Lauf ohnehin keinen zeitlichen GIF-Datensatz erzeugt.
- **Nächster Schritt:** Für das GIF den Medium-Lauf erneut mit `--save-snapshots` und einem ausdrücklich benannten Ausgabepfad starten. Keine parallele zweite Simulation ausführen.

## 2026-11-02 – Zeitliche Statistik der mittleren Geschwindigkeit ergänzt

- **Ziel:** Die Geschwindigkeit des gesamten 3D-Mediums über die Zeit quantitativ auswerten.
- **Neue Datei:** `Praktikum_Datenzubereitung/plot_mean_velocity.py`.
- **Auswertung:** Für jeden gespeicherten Snapshot werden der mittlere Geschwindigkeitsbetrag `mean_speed = <|v|>`, die RMS-Geschwindigkeit, die gemittelten Komponenten `<v_x>`, `<v_y>`, `<v_z>` und der Betrag des Nettoflusses `|<v>|` berechnet.
- **Ausgaben:** Eine PNG-Grafik mit zwei Panels sowie eine CSV-Datei mit allen Zeitreihen. Das obere Panel zeigt typische Zellgeschwindigkeit und RMS-Geschwindigkeit; das untere Panel zeigt Nettofluss und gemittelte Komponenten.
- **Wissenschaftliche Begründung:** In einem turbulenten Medium kann `<|v|>` deutlich größer als null sein, während `|<v>|` wegen der gegenseitigen Aufhebung der Wirbel nahe null bleibt. Beide Größen werden deshalb getrennt dargestellt.
- **Prüfung:** Syntaxprüfung und `git diff --check` erfolgreich. Keine Simulation und keine GPU-Nutzung durch Codex.

## 2026-11-02 – Zweite Simulationsphase: Supernova im turbulenten Medium

- **Ziel:** Die Supernova nicht mehr in einem neu erzeugten homogenen Medium, sondern im gespeicherten turbulenten Endzustand bei `t=5` starten.
- **Neue Datei:** `Praktikum_Datenzubereitung/Supernovae_3D_turbulent.py`.
- **Eingabe:** Standardmäßig `turbulent_medium_128cells_t5_kf25_gpu2.npz`; geladen wird dessen finaler `primitive_state` einschließlich Dichte, Druck und aller drei Geschwindigkeitskomponenten.
- **Explosionsbehandlung:** Die vorhandene Turbulenz bleibt erhalten. Zum bestehenden Druck wird im Boxzentrum eine geglättete Druckerhöhung addiert. Die Normierung erfüllt numerisch `Delta E ≈ E_expl` über `Delta p/(gamma-1)` und das Zellvolumen.
- **Phase 2:** Die OU-Forcierung wird standardmäßig deaktiviert, damit die weitere Entwicklung eindeutig der Supernova in einem bereits turbulenten Medium zugeordnet werden kann. Periodische Randbedingungen werden aus den Medium-Metadaten übernommen.
- **Ausgabe:** Radiale Profile von Dichte, Geschwindigkeitsbetrag und Druck werden als GIF und NPZ über `save_3d_radial_profiles_gif(...)` gespeichert.
- **Vorläufige Parameter:** `E_expl=1`, `explosion_radius=0.01`, Glättung `2` Gitterzellen, Simulationsdauer `0.1`, `60` Snapshots. Der kleine Explosionsradius entspricht dem bisherigen idealisierten 128er-Sedov-Test, ist aber noch mit der Betreuung abzustimmen.
- **Prüfung:** Syntaxprüfung, `git diff --check` und CPU-Konfigurations-Dry-Run mit künstlichem `8^3`-Zustand erfolgreich. Die Energie-Normierung ergab `0.99999988`, der Zustand blieb `(5,8,8,8)`, und die Forcierung war in Phase 2 deaktiviert. Keine echte Simulation und keine GPU-Nutzung durch Codex.
- **Offene Entscheidung:** Ob die Turbulenz während der Supernova weiter forciert werden soll. Die aktuelle NPZ-Datei speichert den OU-Zustand nicht; für eine nahtlose Fortsetzung der Forcierung wäre Astronomix-Checkpointing beziehungsweise ein gemeinsamer Lauf erforderlich.

## 2026-11-02 – Gemeinsame Medium-/Supernova-Animation mit Zeitlupe

- **Ziel:** Das turbulente Medium soll bis kurz vor der Explosion wie im bisherigen Slice-GIF dargestellt werden. Ab absoluter Zeit `t=4.5` soll die Animation verlangsamt werden, damit der Übergang bei `t=5` und die Supernova-Ausbreitung besser sichtbar sind.
- **Geänderte beziehungsweise neue Dateien:** `Praktikum_Datenzubereitung/Supernovae_3D_turbulent.py` speichert zusätzlich zentrale z-Schnittdaten der Supernova-Phase. Neu ist `Praktikum_Datenzubereitung/plot_anfangsmedium_supernova.py`.
- **Darstellung:** Dichte, Geschwindigkeitsbetrag, logarithmischer Druck und Geschwindigkeitsvektoren entsprechen der bisherigen Medium-Darstellung. Der letzte Medium-Zustand bei `t=5` und der initiale Zustand der Supernova-Phase werden beide beibehalten, sodass der Drucksprung sichtbar bleibt.
- **Zeitlupe:** Standardmäßig werden alle Frames mit `t >= 4.5` fünfmal wiederholt. Die Zeitpunkte und der Verlangsamungsfaktor sind über `--slow-start` und `--slowdown-factor` änderbar.
- **Normierung:** Die Farbskalen werden ausschließlich aus dem Medium bestimmt, damit dessen Darstellung vor der Explosion unverändert bleibt. Sehr hohe Supernova-Druckwerte können dadurch im Druckpanel an der oberen Farbgrenze liegen; diese Konsequenz ist für die Vergleichbarkeit bewusst akzeptiert.
- **Prüfungen:** Beide Python-Dateien wurden per `ast.parse` syntaktisch geprüft. Es wurde kein Simulations-, GPU- oder GIF-Erzeugungslauf durch Codex gestartet.
- **Nächster Schritt:** `Supernovae_3D_turbulent.py` muss vom Nutzer erneut ausgeführt werden, damit die neue Schnitt-NPZ-Datei entsteht. Danach kann das kombinierte GIF separat erzeugt werden.

## 2026-11-02 – GPU-Speicherfehler beim Supernova-Lauf auf GPU 8

- **Lauf:** Der Nutzer startete `Supernovae_3D_turbulent.py` mit dem 128³-Medium, 60 Supernova-Snapshots und `CUDA_VISIBLE_DEVICES=8`.
- **Ergebnis:** Der Lauf brach bereits bei der GPU-Speicherreservierung mit `CUDA_ERROR_OUT_OF_MEMORY` ab. Angefordert wurden unter anderem etwa 8.92 GiB, 8.03 GiB und 7.23 GiB.
- **Interpretation:** Die Kombination aus 128³-Gitter, 3D-Zustandsfeldern, Zeitintegration und vollständiger Snapshot-Speicherung überschreitet den aktuell verfügbaren GPU-Speicher oder trifft auf eine belegte/fragmentierte GPU. Die Supernova-Simulation wurde nicht abgeschlossen; die neue Schnitt-NPZ-Datei wurde daher nicht erzeugt.
- **Nächster Versuch:** Zuerst GPU-Belegung mit `nvidia-smi -i 8` prüfen. Danach kann die Phase 2 mit deaktivierter JAX-Vorreservierung und weniger, beispielsweise 20, Snapshots erneut versucht werden. Das Eingangsmedium selbst muss dafür nicht neu erzeugt werden.

## 2026-11-02 – Zweiphasen-Skript mit absoluter Supernova-Zeit und Zeitlupenplot erstellt

- **Ziel:** Den vollständigen turbulenten Zustand bei `t=5` übernehmen, darin eine Supernova einsetzen und ihre Entwicklung bis `t=5.1` in der zentralen z-Ebene darstellen.
- **Neue Dateien:** `Praktikum_Datenzubereitung/supernovae_turbolenz.py` und `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Simulation:** `supernovae_turbolenz.py` lädt den vollständigen `primitive_state` mit Dichte, Druck und drei Geschwindigkeitskomponenten. Die OU-Forcierung bleibt in Phase 2 deaktiviert. Eine zusätzliche thermische Energie wird im Zentrum druckbasiert und zellvolumenbezogen normiert eingebracht. Die Integrationsdauer beträgt standardmäßig `Delta t=0.1`; die gespeicherten Zeiten werden absolut als `t=5...5.1` ausgegeben.
- **Darstellung:** `plot_supernovae_turbolenz.py` kombiniert die vollständigen Medium-Snapshots von `t=0...5` mit den Supernova-Schnittdaten von `t=5...5.1`. Dargestellt werden Dichte, Geschwindigkeitsbetrag und Druck einschließlich Geschwindigkeitsvektoren in der zentralen z-Ebene. Der Medium-Zustand vor der Explosion und der Supernova-Zustand direkt nach dem Einsetzen bleiben beide bei `t=5` erhalten.
- **Zeitlupe:** Bis `t=4.98` werden die Frames einmal dargestellt. Ab `t=4.98` werden sie standardmäßig achtmal wiederholt, damit der Übergang und die Supernova-Ausbreitung deutlich langsamer sichtbar sind.
- **Prüfung:** Beide neuen Dateien wurden mit `ast.parse` syntaktisch geprüft. Es wurde kein Simulations-, GPU- oder echter Plotlauf gestartet. Die bestehende `Supernovae_3D_turbulent.py` und vorhandene Ergebnisdateien wurden nicht verändert.
- **Ressourcenentscheidung:** Wegen des dokumentierten GPU-Speicherfehlers bei 128³ und 60 vollständigen Phase-2-Snapshots verwendet das neue Skript standardmäßig `20` Snapshots. Die Zeitlupe wird im Plot durch Frame-Wiederholungen erzeugt; die Snapshot-Anzahl bleibt über `--num-snapshots` veränderbar.
- **Offen:** Die tatsächliche Laufzeit und der Speicherbedarf hängen von Gittergröße, GPU, Snapshot-Anzahl und dem verwendeten turbulenten Medium ab. Vor einem Lauf muss die GPU-Auswahl über `CUDA_VISIBLE_DEVICES` gesetzt werden.

## 2026-11-02 – Zeitlupenfaktor und Übergang bei t=5 angepasst

- **Anlass:** Die erste kombinierte Animation war ab `t=4.98` zu langsam; außerdem wirkte der Übergang bei `t=5` durch zwei unterschiedlich dargestellte Zustände mit gleichem Zeitstempel zu stockend.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Änderungen:** Der standardmäßige Zeitlupenfaktor wurde von `8` auf `4` reduziert. Der letzte Medium-Zustand vor der Explosion wird am doppelten Zeitstempel `t=5` nur einmal gehalten; der Supernova-Zustand nach dem Energieeintrag bleibt erhalten. Es wird keine künstliche Interpolation zwischen physikalischen Zuständen eingeführt.
- **Prüfung:** Die Änderung wurde statisch geprüft; die vorhandene Simulation wird nicht erneut ausgeführt. Für die neue GIF-Datei reicht ein erneuter Plotlauf mit `--slowdown-factor 4`.

## 2026-11-02 – Supernova-Snapshotanzahl an 128er-Slice-GIF angepasst

- **Anlass:** Die Supernova-Animation mit 20 Phase-2-Snapshots wirkte zeitlich zu grob. Die vorhandene Datei `supernova_3d_slices_128cells.gif` wurde lesend geprüft und enthält 60 Frames bei `100 ms` pro Frame.
- **Änderung:** `supernovae_turbolenz.py` verwendet nun standardmäßig `--num-snapshots 60`, damit die Supernova-Phase dieselbe zeitliche Auflösung wie das vorhandene 128er-Slice-GIF erhält.
- **Ressourcenhinweis:** Dadurch werden während der GPU-Integration deutlich mehr vollständige 3D-Zustände gehalten. Der Lauf benötigt deshalb mehr GPU-Speicher als die vorherige 20-Snapshot-Variante.
- **Prüfung:** Die GIF-Datei wurde mit Pillow ohne Änderung gelesen; es wurden 60 Frames festgestellt. Die Python-Datei wurde nach der Änderung syntaktisch geprüft. Kein neuer Simulationslauf wurde durch Codex gestartet.

## 2026-11-02 – Logarithmische Druckdarstellung für die Hintergrundturbulenz ergänzt

- **Anlass:** Nach dem Einsetzen der Supernova dominierte der hohe Explosionsdruck die gemeinsame Farbskala. Dadurch waren die Druckschwankungen des turbulenten Hintergrunds optisch kaum noch erkennbar.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Umsetzung:** Der Druck wird nun logarithmisch mit `LogNorm` dargestellt. Standardmäßig werden `vmin` und `vmax` nur aus den positiven Druckwerten des turbulenten Mediums bestimmt; Supernova-Werte oberhalb dieser Referenz werden am oberen Farbrand gesättigt. Mit `--pressure-scale combined` kann alternativ eine gemeinsame logarithmische Skala über Medium und Supernova gewählt werden.
- **Prüfung:** Statische Syntaxprüfung erfolgreich. Die Supernova-Simulation muss für diese reine Plotänderung nicht erneut ausgeführt werden.

## 2026-11-02 – Logarithmische Dichtedarstellung ergänzt

- **Anlass:** Die gewünschte logarithmische Darstellung bezog sich auf die Dichte `rho` und nicht auf den Druck allein.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Umsetzung:** Die Dichte kann nun mit `--density-scale log-medium` logarithmisch und mit Farbgrenzen aus dem turbulenten Medium dargestellt werden. Alternativ sind `linear` und `log-combined` verfügbar. Der Druck bleibt logarithmisch mit der separaten Option `--pressure-scale`.
- **Prüfung:** Statische Syntaxprüfung; kein Simulationslauf und keine GPU-Nutzung durch Codex. Für die neue Darstellung genügt ein erneuter Plotlauf aus den vorhandenen NPZ-Dateien.

## 2026-11-02 – Kontrastverstärkung der logarithmischen Dichte ergänzt

- **Anlass:** Eine einfache logarithmische Dichteskala machte die Hintergrundturbulenz weiterhin nicht ausreichend sichtbar. Eine doppelte Anwendung von `log` wäre für Dichtewerte nahe oder unter `1` nicht allgemein sinnvoll.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Umsetzung:** Nach der logarithmischen Dichtenormierung wird standardmäßig eine Potenztransformation mit `density_contrast=0.3` angewendet. Kleinere Exponenten können über `--density-contrast` eine stärkere Hervorhebung kleiner Dichteunterschiede bewirken. Die Farblegende wird weiterhin in tatsächlichen Dichtewerten beschriftet.
- **Prüfung:** Statische Syntaxprüfung erfolgreich. Die vorhandenen NPZ-Daten reichen für einen neuen Plotlauf aus; die laufende Supernova-Simulation muss dafür nicht unterbrochen werden.

## 2026-11-02 – Robuste Druck-Farbgrenzen und Framezahl der vorhandenen Animation geprüft

- **Befund zur Flüssigkeit:** `supernovae_turbolenz_128cells_1.gif` enthält 52 unterschiedliche GIF-Frames; die Zeitlupenwiederholung verlängert nur deren Anzeige. Die laufende 60-Snapshot-Simulation muss abgeschlossen sein, bevor die höhere physikalische zeitliche Auflösung geplottet werden kann.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Druckdarstellung:** Die logarithmische Druckskala verwendet bei `pressure_scale=medium` standardmäßig das 1. bis 95. Perzentil der positiven Medium-Drücke. Hohe Explosionsdrücke werden damit absichtlich am oberen Farbrand gesättigt, während niedrige Hintergrunddruckunterschiede mehr Farbkontrast erhalten.
- **Konfiguration:** Die Grenzen sind über `--pressure-low-percentile` und `--pressure-high-percentile` veränderbar.
- **Prüfung:** Vorhandene GIFs wurden mit Pillow nur lesend auf Framezahl und Dauer geprüft. Kein Simulationslauf wurde durch Codex gestartet.

## 2026-11-02 – Dichteskala anhand der zentralen Schnitte festgelegt

- **Datenbefund:** In den vorhandenen zentralen Medium-Schnitten liegen die Dichtewerte im 1.–99. Perzentil ungefähr zwischen `0.669` und `1.424`. In den vorhandenen Supernova-Schnitten reichen die Werte am Ende ungefähr von `0.012` bis `2.625`.
- **Entscheidung:** Für die Hintergrunddarstellung verwendet der Plotter nun standardmäßig eine logarithmische Dichteskala mit den zentralen Medium-Perzentilen `1...99` als Farbgrenzen. Die extremen Supernova-Dichten werden bewusst gesättigt, damit die Turbulenz sichtbar bleibt. Die zusätzliche Potenztransformation ist standardmäßig deaktiviert (`density_contrast=1`).
- **Druckkorrektur:** Die Druckskala wurde auf die vorherige vollständige Medium-Min/Max-Skala zurückgesetzt (`pressure`-Perzentile standardmäßig `0...100`).
- **Prüfung:** Die NPZ-Felder wurden lesend statistisch ausgewertet; anschließend wurde die Plotdatei syntaktisch geprüft. Kein Simulationslauf gestartet.

## 2026-11-02 – Ursprüngliche kombinierte Druckskala wiederhergestellt

- **Anlass:** Der erste Replot verwendete weiterhin `--pressure-scale medium` und entsprach deshalb nicht der ursprünglichen Druckdarstellung.
- **Änderung:** Die Standard-Druckskala in `plot_supernovae_turbolenz.py` ist wieder `combined`: logarithmische `LogNorm` über die vollständigen positiven Druckwerte von Medium und Supernova, ohne Perzentilbegrenzung (`0...100`).
- **Abgrenzung:** Die Dichte bleibt unabhängig davon logarithmisch mit den zentralen Medium-Perzentilen skaliert, damit die Hintergrundturbulenz sichtbar bleibt.
- **Prüfung:** Statische Codeänderung; kein Simulationslauf gestartet.

## 2026-11-02 – Mismatch des Medium-Datensatzes beim kombinierten Plot gefunden

- **Diagnose:** Die Supernova wurde aus `turbulent_medium_128cells_t5_kf25_gpu2.npz` gestartet, während der kombinierte Plot bisher `turbulent_medium_128cells_t5_gpu2_snapshots.npz` verwendete. Die Dateien beschreiben unterschiedliche turbulente Medien.
- **Nachweis:** Der erste Supernova-Dichte-Schnitt stimmt mit dem zentralen Schnitt des korrekten `kf25`-Finalzustands exakt überein (`max_abs_diff=0`), aber nicht mit dem bisher geplotteten Medium. Der künstliche Sprung bei `t=5` und das scheinbare Verschwinden der Hintergrundturbulenz wurden dadurch erklärt.
- **Befund:** `turbulent_medium_128cells_t5_kf25_gpu2.npz` enthält bereits die Felder `states` und `time_points`; eine erneute Medium-Simulation ist für die Animation nicht erforderlich.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py` verwendet diese korrekte `kf25`-Datei nun als Standard-Mediuminput.
- **Nächster Schritt:** Die vorhandene Supernova-NPZ-Datei mit dem korrekten Mediuminput neu plotten. Die laufende 60-Snapshot-Simulation bleibt davon unabhängig.

## 2026-11-03 – Zweiseitig randverstärkte Dichteskala ergänzt

- **Ziel:** Niedrige und hohe Dichten sollen jeweils mehr Farbauflösung erhalten, während mittlere Dichten um die Hintergrunddichte weniger stark aufgeteilt werden.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Umsetzung:** Neue Option `density_scale=log-two-sided`. Die Skala arbeitet mit `log10(rho)`, ist um die Mediane der Mediumdichte zentriert und verwendet standardmäßig den Randexponenten `0.35`. Kleinere Werte verstärken beide Randbereiche weiter; die mittleren Werte werden komprimiert.
- **Druck:** Die kombinierte logarithmische Druckskala bleibt unverändert.
- **Prüfung:** Statische Syntaxprüfung; kein Simulationslauf gestartet.

## 2026-11-03 – Logarithmische Geschwindigkeitsskala ergänzt

- **Anlass:** Die lineare Geschwindigkeitsskala wurde durch die hohen Explosionsgeschwindigkeiten dominiert. In den vorhandenen 120 Supernova-Schnitten reicht das Maximum bis ungefähr `22.9`, während 99 % der Werte nur bis ungefähr `3.1` und das turbulente Medium überwiegend bis ungefähr `1.4` reichen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`.
- **Umsetzung:** Neue Standardoption `speed_scale=log-medium`. Die logarithmische Skala verwendet einen positiven Boden `speed_floor=0.01` und das 99. Perzentil des turbulenten Mediums als obere Referenz. Hohe Explosionsgeschwindigkeiten werden gesättigt; geringe Geschwindigkeiten erhalten deutlich mehr Farbauflösung.
- **Prüfung:** Die vorhandene 120-Snapshot-NPZ-Datei wurde lesend statistisch ausgewertet. Die Plotdatei wurde syntaktisch geprüft; kein Simulationslauf gestartet.

## 2026-11-03 – Geschwindigkeitsskala moderater eingestellt

- **Anlass:** Der Geschwindigkeitsboden `0.01` verstärkte die niedrigen Geschwindigkeitsunterschiede zu stark.
- **Änderung:** Der Standardwert `speed_floor` wurde auf `0.05` erhöht. Die logarithmische Skala bleibt erhalten, ist aber weniger aggressiv im unteren Bereich.
- **Prüfung:** Statische Codeänderung; für die neue Darstellung ist nur ein erneuter Plotlauf erforderlich.

## 2026-11-03 – Pfade und Imports an neues Repository angepasst

- **Ziel:** Nach dem Umzug in `/export/home/bgschwen/supernovae-thesis` sollen Imports und Standardausgaben unabhängig vom alten Repositorypfad funktionieren und im Ordner `Praktikum_Datenzubereitung` liegen.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/Supernovae_2D.py`, `Supernova_plot_1D.py` und `Supernova_plot_3D.py`.
- **Änderungen:** Der 2D-Plotimport unterstützt nun sowohl den Modulstart aus dem Repository-Hauptverzeichnis als auch den dokumentierten Direktstart aus `Praktikum_Datenzubereitung`. Der 2D-Standardausgabepfad sowie die Defaultausgaben der 1D-/3D-Plotmodule werden über den tatsächlichen Skriptordner aufgelöst.
- **Abgrenzung:** Bereits vorhandene explizite Ausgabeparameter und wissenschaftliche Ergebnisdateien wurden nicht überschrieben oder verschoben.
- **Prüfung:** Anschließend wird eine vollständige Python-Syntaxprüfung durchgeführt; keine Simulation und keine GPU-Nutzung durch Codex.

## 2026-11-03 – Geschwindigkeitsskala auf ursprüngliche lineare Darstellung zurückgesetzt

- **Anlass:** Die logarithmische Geschwindigkeitsskala hob die kleinen Geschwindigkeiten stärker hervor als gewünscht.
- **Änderung:** Die Standarddarstellung der Geschwindigkeit in `plot_supernovae_turbolenz.py` ist wieder linear über den globalen kombinierten Wertebereich. Die optionale logarithmische Variante bleibt im Code verfügbar, wird aber nicht mehr standardmäßig verwendet.
- **Abgrenzung:** Die angepassten Pfade sowie die zweiseitig randverstärkte Dichteskala und die bisherige Druckskala bleiben unverändert.
- **Prüfung:** Statische Syntaxprüfung; kein Simulationslauf gestartet.

## 2026-11-03 – Moderate Potenzskala für geringe Geschwindigkeiten ergänzt

- **Anlass:** Die lineare Geschwindigkeitsskala unterschied geringe Geschwindigkeiten zu wenig, während die logarithmische Skala zu stark verstärkte.
- **Änderung:** `plot_supernovae_turbolenz.py` unterstützt nun `speed_scale=power` mit standardmäßigem `speed_gamma=0.5`. Die PowerNorm hebt niedrige Geschwindigkeiten moderat hervor und verwendet weiterhin den globalen Geschwindigkeitsbereich.
- **Prüfung:** Statische Syntaxprüfung; keine Simulation und kein GPU-Lauf gestartet.

## 2026-11-03 – Moderate logarithmische Druck-Kontrastskala ergänzt

- **Anlass:** Die niedrigen Hintergrunddrücke waren trotz logarithmischer Skala gegenüber dem hohen Explosionsdruck zu schwer zu unterscheiden.
- **Änderung:** `plot_supernovae_turbolenz.py` verwendet standardmäßig `pressure_contrast=0.5`. Die logarithmisch normierten Druckwerte werden dadurch im unteren Bereich stärker aufgefächert; hohe Explosionsdrücke werden stärker komprimiert. Mit `pressure_contrast=1.0` wird die reine ursprüngliche LogNorm wiederhergestellt.
- **Prüfung:** Statische Syntaxprüfung; kein Simulationslauf gestartet.

## 2026-11-03 – Fokussierte Druckskala für den Bereich p=1...10 ergänzt

- **Datenbefund:** Der kombinierte Druckbereich der vorhandenen Daten reicht bis ungefähr `12300`; dadurch belegt der Bereich `p=1...10` nur einen kleinen Teil der logarithmischen Farbskala.
- **Änderung:** `plot_supernovae_turbolenz.py` akzeptiert nun `--pressure-display-min` und `--pressure-display-max`. Werte außerhalb dieses Bereichs werden für die Darstellung gesättigt, die Daten selbst bleiben unverändert.
- **Vorgesehene Darstellung:** Für den Hintergrundvergleich wird zunächst `p=0.3...10` empfohlen. Dadurch wird der Unterschied zwischen `p=1` und `p=10` auf einem großen Farbbereich sichtbar.
- **Prüfung:** Die Druckdaten wurden lesend statistisch ausgewertet; kein Simulationslauf gestartet.

## 2026-11-03 – Geschwindigkeitsstatistik auf Schallgeschwindigkeitsverhältnis umgestellt

- **Ziel:** Die Darstellung soll nur die typische Geschwindigkeit des 3D-Mediums relativ zur Schallgeschwindigkeit zeigen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_mean_velocity.py`.
- **Berechnung:** Für jeden Snapshot werden `mean_speed=<|v|>`, `mean_sound_speed=<sqrt(gamma*p/rho)>` und `speed_to_sound_ratio=mean_speed/mean_sound_speed` berechnet. Die Schallgeschwindigkeit wird lokal aus Druck, Dichte und `gamma` bestimmt und anschließend räumlich gemittelt.
- **Entfernt:** Gemittelter Geschwindigkeitsvektor, Nettofluss, einzelne Geschwindigkeitskomponenten und RMS-Geschwindigkeit werden nicht mehr geplottet oder in die Statistik-CSV geschrieben.
- **Darstellung:** Eine einzelne Kurve zeigt `mean_speed/mean_sound_speed`; eine gestrichelte Linie bei `1` markiert die Schallgeschwindigkeit.
- **Prüfung:** Statische Syntaxprüfung vorgesehen; keine Simulation und keine GPU-Nutzung durch Codex.

## 2026-11-03 – Diagnoseplot für Geschwindigkeit und Schallgeschwindigkeit ergänzt

- **Ziel:** Den Abfall des Quotienten `mean_speed/mean_sound_speed` zeitlich auf seine Ursache untersuchen.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_mean_velocity.py`.
- **Darstellung:** Oberes Panel mit typischer Geschwindigkeit `mean_speed` und mittlerer Schallgeschwindigkeit `mean_sound_speed`; unteres Panel mit deren Quotienten und einer Referenzlinie bei `1`.
- **CSV:** Die numerischen Zeitreihen bleiben unverändert verfügbar und enthalten weiterhin `time`, `mean_speed`, `mean_sound_speed` und `speed_to_sound_ratio`.
- **Prüfung:** Statische Syntaxprüfung; keine Simulation und keine GPU-Nutzung durch Codex.

## 2026-11-03 – Neue Vergleichsvariante mit dreifacher Forcierungsamplitude geplant

- **Ziel:** Den Einfluss einer stärkeren Anfangsturbulenz auf die Supernova-Ausbreitung untersuchen.
- **Änderung gegenüber der bisherigen Medium-Referenz:** `forcing_amplitude=3.0` statt `1.0`.
- **Konstant zu haltende Parameter:** `128^3` Zellen, `t_end=5`, `forcing_wavenumber=25`, `correlation_time=1`, `seed=42`, `rho=1`, `p=1`, `gamma=5/3`, `C_cfl=0.4` und periodische Randbedingungen.
- **Geplanter Ablauf:** Neues turbulentes Medium mit vollständigen Snapshots erzeugen, danach die Supernova für `Delta t=0.1` bis `t=5.1` in diesem Zustand simulieren und mit der zweiseitig randverstärkten Dichteskala plotten.
- **Status:** Nur geplant; kein neuer Medium-, Supernova- oder Plotlauf durch Codex gestartet. Die konkrete GPU wird vom Nutzer beim manuellen Start ausgewählt.

## 2026-11-02 – Zeitlupenfaktor auf 2 reduziert

- **Änderung:** Der Standardwert `slowdown_factor` in `plot_supernovae_turbolenz.py` wurde von `4` auf `2` gesetzt. Damit wird die Darstellung ab `t=4.98` doppelt so schnell wie zuvor abgespielt.
- **Abgrenzung:** Die Anzahl der physikalischen Supernova-Snapshots wird dadurch nicht verändert; nur die Wiederholungsdauer der GIF-Frames ändert sich.
- **Prüfung:** Statische Codeänderung; kein Simulationslauf gestartet.

## 2026-11-03 – Cooling-Option für Vergleichsläufe ergänzt

- **Ziel:** Einen adiabatischen Referenzlauf mit `64^3` Zellen und einen zweiten
  Lauf mit `128^3` Zellen und aktiviertem Cooling vorbereiten.
- **Ausgangslage:** `anfangsmedium.py` verwendete bisher ausschließlich die
  adiabatische Konfiguration. Die installierte `astronomix`-Version besitzt
  jedoch einen Cooling-Zweig mit `CoolingConfig`, `CoolingParams` und einer
  einfachen Power-Law-Kühlkurve.
- **Änderung:** `Praktikum_Datenzubereitung/anfangsmedium.py` akzeptiert nun
  `--cooling` sowie die reproduzierbaren Parameter
  `--cooling-factor`, `--cooling-exponent`,
  `--cooling-reference-temperature` und
  `--cooling-floor-temperature`. Das Cooling ist standardmäßig aus und wird
  erst mit `--cooling` aktiviert. Die gewählten Cooling-Parameter werden in
  den Metadaten gespeichert.
- **Modellannahme:** Für die dimensionslosen Projektgrößen wird zunächst eine
  explizite Power-Law-Kurve mit `Lambda(T)=1*T`, `T_ref=1` und einem Boden von
  `10^-6` verwendet. Die astronomix-Standardwerte mit `T_floor=10^4` würden
  in diesem Codeeinheitensystem praktisch kein Cooling auslösen. Diese Wahl
  ist ein numerischer Vergleichsversuch und keine astrophysikalische
  Kalibrierung.
- **Prüfung:** Python-Syntax und CLI-Hilfe erfolgreich geprüft. Es wurde kein
  Simulations- oder GPU-Lauf durch Codex gestartet. Die GPUs 6 und 7 wurden
  vom Nutzer als frei gemeldet; die tatsächliche Auswahl für die manuellen
  Läufe bleibt beim Nutzer.
- **Offen:** Vor dem Lauf sollte bestätigt werden, dass diese dimensionslose
  Cooling-Annahme gewünscht ist. Cooling-Faktor und Cooling-Zeitskala sind
  wissenschaftlich nicht aus den bisherigen Projektparametern festgelegt.

## 2026-11-03 – Geschwindigkeitsplot des 64³-Mediums erzeugt

- **Datensatz:** `Praktikum_Datenzubereitung/turbulent_medium_64cells_t5_kf25_amp3_gpu6.npz`.
- **Auswertung:** `plot_mean_velocity.py` berechnete aus den gespeicherten
  32 Snapshots die typische Geschwindigkeit, die mittlere lokale
  Schallgeschwindigkeit `sqrt(gamma*p/rho)` und deren Quotienten.
- **Ergebnisse:** PNG und CSV wurden unter den Namen
  `turbulent_velocity_statistics_64cells_amp3_gpu6` im Ordner
  `Praktikum_Datenzubereitung` gespeichert. Die typische Geschwindigkeit
  erreicht ungefähr `0.58`, während der Quotient im Verlauf von etwa `0.39`
  auf `0.20` fällt.
- **Prüfung:** Der erzeugte PNG-Plot wurde visuell kontrolliert. Es wurde kein
  Simulations- oder GPU-Lauf gestartet.

## 2026-11-04 – Geschwindigkeitsplot des 128³-Cooling-Mediums erzeugt

- **Datensatz:** `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_kf25_amp3_cooling_gpu7.npz`.
- **Auswertung:** `plot_mean_velocity.py` wurde CPU-only auf die gespeicherten
  Medium-Snapshots angewendet. Berechnet wurden typische Geschwindigkeit,
  mittlere lokale Schallgeschwindigkeit und deren Quotient.
- **Ergebnisse:** PNG und CSV wurden unter den Namen
  `turbulent_velocity_statistics_128cells_amp3_cooling_gpu7` in
  `Praktikum_Datenzubereitung` gespeichert. Der Quotient erreicht anfänglich
  ungefähr `0.52` und liegt am Ende bei ungefähr `0.39`; damit bleibt das
  Medium in dieser Statistik subsonisch.
- **Prüfung:** Der erzeugte PNG-Plot wurde visuell kontrolliert. Es wurde kein
  Simulations- oder GPU-Lauf gestartet.

## 2026-11-04 – Amp9-Cooling-Lauf bei 68,2 % abgebrochen

- **Versuch:** `128^3` Zellen, `t=0...5`, `gamma=5/3`, `CFL=0.4`, Seed 42,
  `k_f=25`, Forcing-Amplitude `9.0`, explizites Power-Law-Cooling mit
  `factor=1`, `exponent=1`, `T_ref=1` und `T_floor=10^-6` auf GPU 7. Die
  GPU war vom Nutzer als frei angegeben.
- **Verlauf:** Der Nutzer brach den Lauf bei `68,2 %` mit `Ctrl+C` ab. Der
  anschließende `KeyboardInterrupt` innerhalb eines JAX-Callbacks erklärt die
  lange Traceback-Kette; ein eigenständiger numerischer Fehler ist daraus
  nicht abzuleiten.
- **Backend:** astronomix meldete den Fallback auf `NATIVE_JAX`, weil keine
  sichtbare GPU mit Compute Capability `>=8.0` erkannt wurde. Dadurch ist der
  Lauf voraussichtlich deutlich langsamer als mit dem PALLAS/Triton-Backend.
- **Ausgabe:** Es läuft kein Simulationsprozess mehr, und es wurde keine
  vollständige NPZ-Datei erzeugt. Im geposteten Befehl fehlte außerdem
  `--save-snapshots`; für einen späteren Velocity-Plot muss diese Option beim
  Neustart gesetzt werden.
- **Offen:** Der Lauf muss bei Bedarf vollständig neu gestartet werden; ein
  Fortsetzen bei `68,2 %` ist mit dem aktuellen Skript nicht möglich.

## 2026-11-04 – Amp9-Cooling-Lauf erfolgreich durch Codex überwacht

- **Lauf:** Der zuvor abgebrochene Lauf wurde nach ausdrücklicher Freigabe des
  Nutzers erneut auf GPU 7 gestartet: `128^3` Zellen, `t=0...5`, Seed 42,
  `k_f=25`, Forcing-Amplitude `9.0`, `CFL=0.4`, periodische Randbedingungen,
  explizites Power-Law-Cooling mit `factor=1`, `exponent=1`, `T_ref=1` und
  `T_floor=10^-6`.
- **Ausgabe:** `--save-snapshots` war aktiviert. Der Lauf erreichte `100 %`
  ohne Exception und speicherte
  `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_kf25_amp9_cooling_gpu7.npz`.
  Die Datei enthält `states` in der Form `(5, 128, 128, 128)` sowie die
  erwarteten Cooling-Metadaten.
- **Diagnose:** Die vorherige Abbruchstelle bei `68,2 %` wurde überschritten
  und der Lauf erfolgreich beendet. Damit ist kein reproduzierbarer Fehler in
  der Simulation nachgewiesen; wahrscheinlich war der vorherige Lauf durch
  `Ctrl+C` beziehungsweise das nicht reagierende Frontend beendet worden.
  astronomix verwendete weiterhin den `NATIVE_JAX`-Fallback, weil GPU 7 nicht
  als Compute-Capability-`>=8.0` für PALLAS/Triton erkannt wurde.
- **Laufzeit:** Nicht separat mit einer Stoppuhr erfasst; der überwachte
  Rechenlauf dauerte mehrere Minuten. GPU 7 wurde ausschließlich für diesen
  vom Nutzer freigegebenen Simulationszweck verwendet.

## 2026-11-04 – Ursache des fehlenden supersonischen Langzeitbereichs untersucht

- **Datengrundlage:** Vergleich der gespeicherten `64^3`-Referenz ohne Cooling,
  des `128^3`-Laufs mit Amplitude `3` und Cooling, des `128^3`-Laufs mit
  Amplitude `9` und Cooling sowie des vorhandenen `128^3`-Laufs mit Amplitude
  `3` ohne Cooling.
- **Befund für Amplitude 9 mit Cooling-Faktor 1:** Die typische Geschwindigkeit
  steigt bis ungefähr `1.23` und liegt bei `t=5` noch bei `1.16`. Gleichzeitig
  steigt der mittlere Druck bis ungefähr `9.08`, wodurch die mittlere
  Schallgeschwindigkeit bis ungefähr `3.89` wächst. Das Verhältnis fällt
  deshalb nach dem Anfangspeak bis ungefähr `0.30`.
- **Vergleich mit Amplitude 3 und Cooling:** Bei `t=5` liegen typische
  Geschwindigkeit, Schallgeschwindigkeit und Verhältnis ungefähr bei
  `0.69`, `1.77` und `0.39`; die stärkere Forcierung erhöht also die
  Geschwindigkeit weniger stark als den thermischen Druck.
- **Physikalische Interpretation:** Die periodische OU-Forcierung injiziert
  fortlaufend Energie. Bei größerer Amplitude wird ein größerer Anteil der
  kinetischen Energie durch Kompression und Schocks in innere Energie
  umgewandelt. Die mittlere Dichte bleibt wegen der periodischen Randbedingung
  ungefähr `1`; der Anstieg der Schallgeschwindigkeit stammt daher vor allem
  vom Druck beziehungsweise der Temperatur `p/rho`.
- **Lokale Mach-Zahlen:** Im Amplitude-9-Lauf sind anfangs lokal supersonische
  Zellen vorhanden: bei `t≈0.16` haben etwa `24.7 %` der Zellen `M>1`, bei
  `t≈0.47` etwa `17.2 %`. Bei `t=5` ist keine Zelle mehr supersonisch. Die
  bisher geplottete Größe `<|v|>/<c_s>` ist dagegen ein globaler
  charakteristischer Quotient und nicht der Mittelwert der lokalen Mach-Zahlen.
- **Cooling-Schlussfolgerung:** Für die verwendete Power-Law-Kurve ist der
  `cooling-factor` direkt die Stärke des Kühlterms. Bei Exponent `1` entspricht
  Faktor `1` in der aktuellen Dichteordnung ungefähr einer Cooling-Zeit von
  `3.8` Codezeiteinheiten; Faktor `5` beziehungsweise `10` verkürzt sie grob
  auf `0.76` beziehungsweise `0.38`. Ein stärkerer Cooling-Faktor ist daher
  der direkteste nächste Versuch. Die explizite Zeitintegration muss dabei auf
  mögliche Stabilitätsprobleme kontrolliert werden.
- **Status:** CPU-only-Auswertung, keine neue Simulation gestartet. Als
  nächster Versuch wird ein Cooling-Faktor von `5` empfohlen; für einen
  sichereren supersonischen charakteristischen Quotienten könnte anschließend
  Faktor `10` untersucht werden. Diese Parameterwahl ist ein Experiment und
  keine astrophysikalische Kalibrierung.

## 2026-11-04 – Amp9-Lauf mit Cooling-Faktor 5 erfolgreich durchgeführt

- **Lauf:** Nach ausdrücklicher Nutzerfreigabe wurde der `128^3`-Lauf auf GPU
  7 gestartet. Verwendet wurden `t=0...5`, `gamma=5/3`, `CFL=0.4`, Seed 42,
  `k_f=25`, Forcing-Amplitude `9.0`, periodische Randbedingungen und explizites
  Power-Law-Cooling mit `factor=5`, `exponent=1`, `T_ref=1` und
  `T_floor=10^-6`.
- **Ergebnis:** Der Lauf erreichte `100 %` ohne Exception. Die Datei
  `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_kf25_amp9_cooling_factor5_gpu7.npz`
  wurde vollständig gespeichert. Sie enthält 32 gespeicherte Snapshots und
  die Zustandsform `(5, 128, 128, 128)` pro Zustand.
- **Metadatenprüfung:** `cooling=true`, `cooling_factor=5.0`,
  `forcing_amplitude=9.0` und `snapshots_saved=true` wurden aus der NPZ-Datei
  bestätigt.
- **Backend:** astronomix verwendete wie zuvor den `NATIVE_JAX`-Fallback;
  der Lauf überschritt die frühere Abbruchstelle bei `68,2 %` problemlos.

## 2026-11-04 – Cooling-Faktor 5 quantitativ bewertet

- **Datensatz:** `turbulent_medium_128cells_t5_kf25_amp9_cooling_factor5_gpu7.npz`.
- **Befund:** Der charakteristische Quotient erreicht kurzzeitig ungefähr
  `0.91` und liegt bei `t=5` bei ungefähr `0.65`. Die typische Geschwindigkeit
  beträgt am Ende ungefähr `1.26`, die mittlere Schallgeschwindigkeit ungefähr
  `1.94` und der mittlere Druck ungefähr `2.29`.
- **Zielabschätzung:** Für einen Endquotienten von `1.5` wäre bei unveränderter
  typischer Geschwindigkeit eine mittlere Schallgeschwindigkeit von ungefähr
  `0.84` beziehungsweise ein Druck von ungefähr `0.42` erforderlich.
- **Nächste Wahl:** Im Faktor-5-Lauf ist der Druck näherungsweise in einem
  Cooling-/Heizgleichgewicht. Eine grobe Skalierung legt deshalb einen Faktor
  von etwa `25...30` für einen Endquotienten um `1.5` nahe. Als kontrollierten
  nächsten Versuch wird zunächst `cooling_factor=25` empfohlen. Diese
  Extrapolation ist unsicher, weil stärkeres Cooling die Geschwindigkeit und
  die Energiebilanz ebenfalls verändern kann.
- **Prüfung:** CPU-only-Auswertung der vorhandenen NPZ-Datei; keine neue
  Simulation gestartet.

## 2026-11-04 – Faktor-25-Lauf erreicht Zielbereich, aber wurde numerisch ungültig

- **Lauf:** Nach ausdrücklicher Nutzerfreigabe wurde auf GPU 7 ein weiterer
  `128^3`-Lauf mit Amplitude `9.0`, explizitem Cooling und Faktor `25.0`
  gestartet. Der Prozess meldete `100 %` und Exit-Code `0`.
- **Datenprüfung:** Die gespeicherte Datei
  `turbulent_medium_128cells_t5_kf25_amp9_cooling_factor25_gpu7.npz` ist
  dennoch nicht als gültiges Ergebnis verwendbar. Die Snapshots bis ungefähr
  `t=1.09` sind endlich; danach werden `time_points` null beziehungsweise
  `NaN`, und der Endzustand enthält `NaN`. Die Ursache ist ein numerisch zu
  aggressiver expliziter Cooling-Term, nicht ein sauberer abgeschlossener
  physikalischer Lauf.
- **Zwischenergebnis:** In den gültigen frühen Snapshots erreicht der
  charakteristische Quotient ungefähr `1.6...1.7`; das Ziel wird also
  grundsätzlich erreicht, aber die Simulation bleibt nicht bis `t=5` stabil.
- **Codeänderung:** `anfangsmedium.py` besitzt nun die Option
  `--cooling-method {explicit,implicit}`. Zusätzlich werden nicht-endliche
  Zustände sowie ungültige oder nicht streng ansteigende Snapshotzeiten vor
  dem Speichern abgewiesen. Die Standardmethode bleibt für Reproduzierbarkeit
  `explicit`; für Faktor 25 soll die implizite Methode getestet werden.
- **Prüfung:** Syntax-/CLI-Prüfung erfolgreich. Die CLI-Prüfung wurde zuerst
  ohne CPU-Einschränkung gestartet und erzeugte CUDA-OOM-Warnungen beim
  Geräteprüfen, startete aber keine Simulation; die eigentliche Validierung
  erfolgt CPU-only. Kein weiterer GPU-Lauf gestartet.

## 2026-11-04 – Impliziter Faktor-25-Lauf ebenfalls instabil

- **Lauf:** Nach erneuter ausdrücklicher Freigabe wurde auf GPU 7 ein Lauf mit
  `128^3` Zellen, Amplitude `9.0`, Cooling-Faktor `25.0` und
  `--cooling-method implicit` gestartet. Snapshots waren aktiviert.
- **Ergebnis:** Die Integration wurde numerisch ungültig, bevor ein gültiger
  Datensatz geschrieben werden konnte. Die neue Validierung brach beim
  `final_state` mit einer verständlichen `RuntimeError`-Meldung ab; es wurde
  keine gültige NPZ-Ausgabe erzeugt.
- **Interpretation:** Der Wechsel von explizitem zu implizitem Cooling löst das
  Problem nicht. Faktor 25 senkt den Druck so stark, dass die anschließende
  Hydrodynamik in sehr stark supersonische Zustände gerät und negative oder
  nicht-endliche thermodynamische Werte erzeugt. Die Stabilitätsgrenze liegt
  daher nicht nur in der Cooling-Zeitintegration.
- **Nächste Optionen:** Cooling-Faktor reduzieren, `CFL` verkleinern und/oder
  astronomix-Positivitätsschutz beziehungsweise flux-preserving Limiting
  aktivieren. Ein weiterer GPU-Lauf wurde nach diesem Fehlschlag nicht
  automatisch gestartet.

## 2026-11-04 – Faktor-25-CFL-0.2-Lauf instabil und Faktor-15-Lauf erfolgreich

- **Faktor 25 mit CFL 0.2:** Der implizite Lauf auf GPU 7 wurde mit halbierter
  CFL-Zahl erneut getestet. Er blieb bis ungefähr `16,5 %` numerisch aktiv,
  wurde danach aber beim finalen Zustand als nicht-endlich erkannt. Die
  Halbierung der CFL-Zahl genügt für Faktor 25 daher nicht.
- **Faktor 15:** Gemäß der vorher vereinbarten nächsten Stufe wurde danach auf
  GPU 7 ein `128^3`-Lauf mit Amplitude `9.0`, `CFL=0.2`, implizitem Cooling,
  Cooling-Faktor `15.0`, Seed 42, `k_f=25` und 32 gespeicherten Snapshots
  durchgeführt.
- **Ergebnis:** Der Faktor-15-Lauf erreichte `100 %`, wurde ohne Exception
  gespeichert und bestand die nachträgliche Validierung vollständig:
  endliche Zustände, endliche und streng ansteigende Zeitpunkte.
- **Datensatz:**
  `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_kf25_amp9_cooling_factor15_implicit_cfl02_gpu7.npz`.
- **Geschwindigkeitsverhältnis:** Peak ungefähr `1.27`; bei `t=5`
  ungefähr `1.23`. Am Ende liegen typische Geschwindigkeit und mittlere
  Schallgeschwindigkeit bei ungefähr `1.19` beziehungsweise `0.96`, der
  mittlere Druck bei ungefähr `0.59`.
- **Interpretation:** Faktor 15 ist in dieser Konfiguration stabil und führt
  zu einem dauerhaft überschallnahen beziehungsweise supersonischen
  charakteristischen Quotienten, erreicht aber das Ziel `1.5` noch nicht.
- **GPU/Laufzeit:** GPU 7 wurde nach ausdrücklicher Nutzerfreigabe verwendet;
  eine genaue Laufzeit wurde nicht separat gemessen. Die Auswertung danach
  erfolgte CPU-only.

## 2026-11-04 – Cooling aus dem Faktor-15-Medium in die Supernova-Phase übernehmen

- **Ziel:** Die Supernova soll ab dem gültigen turbulenten Zustand bei `t=5`
  bis `t=5.1` simuliert werden, wobei die während der Medium-Erzeugung
  verwendete Cooling-Konfiguration auch in Phase 2 aktiv bleibt.
- **Ausgangsdatensatz:**
  `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_kf25_amp9_cooling_factor15_implicit_cfl02_gpu7.npz`
  mit Amplitude `9.0`, `CFL=0.2`, implizitem Cooling und Faktor `15.0`.
- **Codeänderung:** `Praktikum_Datenzubereitung/supernovae_turbolenz.py`
  liest Cooling-Modell, Methode, Faktor, Exponent, Referenztemperatur und
  Temperaturboden aus den Medium-Metadaten und verwendet diese Werte für die
  Supernova-Phase. Die OU-Forcierung bleibt in Phase 2 deaktiviert. Zusätzlich
  werden nicht-endliche Zustände und ungültige Snapshot-Zeitpunkte vor dem
  Speichern abgewiesen; die Cooling-Parameter werden in der Ausgabedatei
  dokumentiert.
- **Parameter des vorgesehenen Laufs:** `duration=0.1`, `120` Snapshots,
  Explosionsenergie `1.0`, Explosionsradius `0.01`, Glättung `2.0` Zellen und
  `CFL=0.2`. Die Ausgabe wird unter einem neuen Dateinamen gespeichert, damit
  vorhandene Ergebnisse nicht überschrieben werden.
- **Prüfungen:** Python-Kompilierung, CLI-Hilfe und isolierte Erstellung der
  impliziten Cooling-Konfiguration mit Faktor `15.0` erfolgreich. Es wurde
  keine Simulation und kein GPU-Lauf durch Codex gestartet.
- **Annahme/offener Punkt:** Das Cooling wird während der kurzen
  Supernova-Ausbreitung physikalisch als weiterhin aktiv angenommen. Für einen
  adiabatischen Vergleich müsste ein separater Lauf mit explizit deaktiviertem
  Cooling erzeugt werden.

## 2026-11-04 – Fehler beim Speichern der Cooling-Metadaten korrigiert

- **Fehler:** Die Supernova-Integration mit 120 Snapshots erreichte auf GPU 7
  `100 %`, brach danach aber beim Speichern mit `NameError: cooling_enabled`
  ab. Deshalb wurde keine vollständige Supernova-NPZ-Datei erzeugt.
- **Korrektur:** `cooling_enabled` wird nun explizit an
  `_save_central_slices()` übergeben. Der Fehler betraf nur den Speicherschritt;
  die numerische Integration selbst war bis zum Ende gelaufen.
- **Prüfung:** Python-Kompilierung und `git diff --check` erfolgreich. Kein
  neuer GPU-Lauf durch Codex gestartet. Für die GIF-Erzeugung muss der Nutzer
  die Supernova-Phase einmal erneut mit denselben Parametern starten.

## 2026-11-04 – Physikalische Referenzskalierung für warmes ISM ergänzt

- **Ziel:** Die normierten Simulationen sollen zusätzlich auf einen
  astrophysikalisch plausiblen Referenzfall bezogen werden können.
- **Festgelegte Arbeitsannahme:** warmes interstellares Medium mit
  Wasserstoffzahlendichte `n_H=1 cm^-3`, Temperatur `T=8000 K`, physikalischer
  Boxlänge `100 pc`, `gamma=5/3`, mittlerer Teilchenmasse `1.27` und
  `1.4` Wasserstoffmassen pro Wasserstoffkern. Die Boxlänge ist eine
  Modellannahme und muss bei Bedarf mit dem Tutor angepasst werden.
- **Codeänderung:** Neues Modul
  `Praktikum_Datenzubereitung/physikalische_einheiten.py` berechnet aus diesen
  Referenzgrößen die Dichte-, Druck-, Geschwindigkeits-, Zeit- und
  Energieeinheit. `anfangsmedium.py` kann die Skalierung über neue
  `--physical-*`-Argumente in den Medium-Metadaten speichern.
- **Supernovaenergie:** `supernovae_turbolenz.py` akzeptiert nun
  `--physical-explosion-energy-erg` und rechnet die physikalische Energie
  anhand der gespeicherten Energieeinheit in Codeeinheiten um. Für `100 pc`,
  `n_H=1 cm^-3` und `T=8000 K` entspricht `10^51 erg` ungefähr
  `27.95` Codeenergieeinheiten; die Codezeit beträgt ungefähr `10.51 Myr`.
- **Wichtige Einschränkung:** Die Felder bleiben dimensionslos normiert. Die
  neue Skalierung interpretiert die Ergebnisse physikalisch, ersetzt aber noch
  nicht das vereinfachte Power-Law-Cooling durch eine tabellierte
  astrophysikalische Kühlkurve. Ein erster Lauf mit Cooling-Faktor `15` bleibt
  deshalb ein physikalisch skalierter, aber beim Cooling weiterhin
  vereinfachter Vergleichslauf.
- **Prüfungen:** Python-Kompilierung, beide CLI-Hilfen und ein isolierter
  Roundtrip der Skalierungsmetadaten erfolgreich. Kein GPU-Lauf gestartet.

## 2026-11-05 – Tabellierte radiative Cooling-Kurve ergänzt

- **Ziel:** Das bisherige dimensionslose `simple_power_law`-Cooling soll für
  den physikalisch skalierten Lauf durch eine temperaturabhängige radiative
  Cooling-Funktion ersetzt werden.
- **Modell:** Die vorhandene astronomix-Tabelle nach Schure et al. (2009)
  wird als `schure2009_cie` verwendet. Sie beschreibt eine optisch dünne,
  solar-metallische Plasma-Cooling-Kurve im kollisionalen
  Ionisationsgleichgewicht (CIE) und basiert auf SPEX. Die Tabelle deckt etwa
  `10^3.8...10^8.16 K` ab; für diesen Lauf wird ein Temperaturboden von
  `10^4 K` verwendet.
- **Konsistenzannahme:** CIE wird mit ionisiertem Gas und
  `mean_molecular_weight=0.61` gekoppelt. Eine neutrale WNM-Skalierung mit
  `mu=1.27` wird für dieses Cooling-Modell im Code abgewiesen.
- **Codeänderung:** Neues Modul `physikalische_cooling.py` baut aus der
  physikalischen Referenzskalierung die astronomix-`CodeUnits`, konvertiert
  die Schure-Tabelle in Codeeinheiten und rekonstruiert sie in der
  Supernova-Phase aus den Medium-Metadaten. `anfangsmedium.py` akzeptiert
  `--cooling-model schure2009_cie`; die Metadaten dokumentieren Tabelle,
  Temperaturboden und Quelle.
- **Zeitintegration:** Für die tabellierte Kurve wird explizites Cooling
  verlangt. astronomix markiert den impliziten Townsend-Pfad für diese
  piecewise-Power-Law-Tabelle derzeit als nicht zuverlässig. Die bisherige
  implizite Methode bleibt für das alte Test-Potenzgesetz verfügbar.
- **Normierungskorrektur:** Die Geschwindigkeitseinheit ist jetzt korrekt
  `sqrt(p_0/rho_0)`; die Schallgeschwindigkeit beträgt in Codeeinheiten
  `sqrt(gamma)`. Dadurch stimmen Druck-, Temperatur- und Cooling-Umrechnung
  dimensional konsistent überein.
- **Prüfungen:** Syntaxprüfung erfolgreich. Die Schure-Tabelle wurde CPU-seitig
  mit 110 Temperaturpunkten und endlichen Werten erzeugt; ein heißer Testwert
  kühlte nach einem Quellterm-Schritt ab. Keine GPU-Simulation gestartet.

## 2026-11-05 – Speicherfehler nach Schure-Cooling-Lauf korrigiert

- **Fehler:** Der Medium-Lauf mit Schure-CIE-Cooling erreichte `100 %`, brach
  aber beim Speichern mit `NameError: cooling_floor_temperature_code` ab.
  Die numerische Integration war damit nicht als gültige NPZ-Datei verfügbar.
- **Ursache:** Die in `build_simulation()` berechnete Code-Temperatur des
  Cooling-Bodens war im separaten Speicherschritt nicht erneut verfügbar.
- **Korrektur:** Die Umrechnung wurde in eine gemeinsame Hilfsfunktion verlegt
  und wird nun sowohl beim Aufbau der Simulation als auch beim Speichern aus
  den CLI-Parametern rekonstruiert.
- **Prüfung:** Python-Syntax und kleiner Schure-CIE-Konfigurations-Dry-Run
  erfolgreich. Kein neuer Medium- oder Supernova-GPU-Lauf gestartet. Der
  Medium-Lauf muss nach diesem Fix erneut ausgeführt werden.

## 2026-11-05 – Schure-CIE-Supernova mit explizitem Update instabil

- **Medium-Lauf:** Der korrigierte Lauf auf GPU 7 wurde mit `128^3` Zellen,
  `CFL=0.1`, `n_H=1 cm^-3`, `T=10^4 K`, `100 pc` Box und Schure-2009-CIE-
  Cooling erfolgreich bis `t=5` integriert und als gültige 640-MB-NPZ-Datei
  gespeichert. Die Datei enthält 32 vollständige Snapshots, endliche Zustände
  und monotone Zeiten.
- **Supernova-Lauf:** Die Phase 2 mit `E_SN=10^51 erg`, 120 Snapshots und
  expliziter Schure-CIE-Kühlung brach bei ungefähr `4,2 %` wegen
  nicht-endlicher Snapshots ab. Es wurde keine Supernova-NPZ-Datei gespeichert.
- **Ursache:** Die starke zentrale Aufheizung erzeugt lokal eine zu kurze
  Cooling-Zeitskala für den expliziten Temperatur-Quellterm. Die Tabelle selbst
  konnte CPU-seitig korrekt geladen und ein heißer Einzelwert endlich gekühlt
  werden.
- **Korrektur:** `supernovae_turbolenz.py` besitzt nun
  `--phase-two-cooling-method {metadata,explicit,implicit}`. Für Phase 2 kann
  die gleiche Schure-CIE-Kurve mit dem vorhandenen impliziten
  Fixed-Point-Updatepfad von astronomix integriert werden, ohne das bereits
  erfolgreiche Medium neu zu berechnen. Die tatsächlich verwendete Methode
  wird in den Supernova-Metadaten gespeichert.
- **Prüfung:** Syntaxprüfung und Rekonstruktion der Schure-Kurve mit beiden
  Phase-2-Methoden CPU-seitig erfolgreich. Ein erneuter GPU-Supernova-Lauf mit
  `--phase-two-cooling-method implicit` ist noch offen.

## 2026-11-05 – Stabilisierung der Supernova-Energieeinbringung

- **Ziel:** Die Schure-CIE-Supernova-Phase im gültigen turbulenten Medium erneut
  stabil integrieren.
- **Ausgangslage:** Die vorherigen Phase-2-Läufe mit einem Explosionsradius von
  `0.01` Codeeinheiten und deaktiviertem Positivitätsschutz brachen bei etwa
  `4,2–4,7 %` mit nicht-endlichen Zuständen ab.
- **Änderungen:** Der Standard-Explosionsradius in
  `supernovae_turbolenz.py` wurde auf `0.03` Codeeinheiten erhöht. Für Phase 2
  wird nun `POSITIVITY_REDISTRIBUTE` sowohl während der Integrationsstufen als
  auch pro Zeitschritt verwendet; `vacuum_rest=True` verhindert dabei extreme
  rekonstruierte Geschwindigkeiten in nahezu leeren Zellen. NaN-Werte werden
  nicht stillschweigend ersetzt. Explosionsradius, Glättungsbreite und
  Positivitätsschutz werden in den Ergebnis-Metadaten dokumentiert.
- **Physikalische Konfiguration:** Dasselbe Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_gpu7.npz`, implizites
  Schure-2009-CIE-Cooling, `E_SN=10^51 erg`, `CFL=0.1`; die Gesamtenergie der
  Injektion bleibt unverändert.
- **GPU-Freigabe:** Nutzerfreigabe für GPU 7 lag vor; Zweck war ein kurzer
  Stabilitätstest vor dem vollständigen Lauf.
- **Tests:** Der konservative Positivitätsschutz mit 16 Glättungspässen lief
  bis etwa `32,5 %` ohne numerischen Fehler, war aber sehr langsam und wurde
  kontrolliert abgebrochen. Der schnellere Redistribute-Test lief bis etwa
  `19,7 %` ohne den früheren Abbruch und wurde ebenfalls kontrolliert beendet;
  die kurze Testdatei wurde deshalb noch nicht gespeichert.
- **Nächster Schritt:** Vollständiger Phase-2-Lauf mit Radius `0.03`,
  `--num-snapshots 120` und Redistribute-Positivitätsschutz auf GPU 7.

## 2026-11-05 – Dokumentation der numerischen Schutzmaßnahmen über beide Phasen

- **Wichtige methodische Unterscheidung:** Das Anfangsmedium verwendet in
  `anfangsmedium.py` bereits `TurbulentForcingConfig.vacuum_protection=True`.
  Diese Sicherung gehört zur OU-Forcierung und schützt insbesondere vor sehr
  kleinen Dichten beziehungsweise extremen Geschwindigkeiten, die durch die
  Forcierung entstehen können.
- **Phase 1:** Ein allgemeiner `PositivityConfig` mit
  `per_stage_mode`/`per_step_mode` ist derzeit nicht gesetzt; damit bleiben
  diese Modi auf astronomix-Standard (`NONE`). Die vorhandene Medium-Datei ist
  dennoch endlich und numerisch erfolgreich bis `t=5` integriert worden.
- **Phase 2:** Die Supernova-Simulation verwendet zusätzlich
  `POSITIVITY_REDISTRIBUTE` während der Integrationsstufen und pro Zeitschritt
  sowie `vacuum_rest=True`, weil die plötzliche Energieeinbringung einen viel
  stärkeren Stoß erzeugt und die OU-Forcierung in Phase 2 abgeschaltet ist.
- **Interpretation:** Die beiden Phasen verwenden damit nicht exakt dieselbe
  numerische Schutzkonfiguration. Das ist für den aktuellen Stabilisierungslauf
  bewusst dokumentiert. Eine vollständige methodische Vergleichsstudie müsste
  Phase 1 mit demselben Positivitätsschutz neu erzeugen und anschließend Phase
  2 aus diesem neuen Zustand wiederholen. Dabei wären Zustände, Gesamtmasse,
  Gesamtenergie, Impuls und die Häufigkeit ausgelöster Schutzkorrekturen zu
  vergleichen.
- **Offene Entscheidung:** Vorläufig wird der gültige vorhandene
  `t=5`-Zustand für den laufenden Supernova-Test weiterverwendet. Ob der
  allgemeine Positivitätsschutz auch in Phase 1 als Produktionskonfiguration
  aktiviert wird, bleibt nach dem Stabilitätstest und einer
  Erhaltungsgrößenprüfung zu entscheiden.

## 2026-11-05 – Phase-2-Lauf mit Redistribute-Schutz weiterhin instabil

- **Beobachtung:** Der persistente zellij-Lauf mit Radius `0.03`, implizitem
  Schure-CIE-Cooling, `CFL=0.1` und `REDISTRIBUTE` erreichte den Integrations-
  fortschritt `100 %`, wurde aber beim Speichern verworfen. Die zurückgegebenen
  Snapshots enthielten nicht-endliche Werte; es wurde keine NPZ-Datei erzeugt.
- **Abgrenzung:** Es gab keinen Out-of-Memory-Fehler und keinen zellij-Abbruch.
  Der Fehler entstand in der numerischen Phase-2-Entwicklung. Da
  `runtime_debugging` bisher deaktiviert war, wurde der erste fehlerhafte
  Zeitschritt nicht direkt von astronomix gemeldet.
- **Diagnoseänderung:** `supernovae_turbolenz.py` besitzt nun den Schalter
  `--runtime-debugging`. Bei aktivierten astronomix-Checks soll die Integration
  beim ersten negativen oder nicht-endlichen Zustand abbrechen. Zusätzlich
  berichtet die Snapshot-Prüfung bei einem später erkannten Fehler den ersten
  fehlerhaften Snapshot, die betroffenen Variablen und den Wertebereich des
  letzten gültigen Snapshots.
- **Nächster Versuch:** Zuerst ein kurzer diagnostischer GPU-Lauf mit derselben
  Konfiguration und aktiviertem `--runtime-debugging`, bevor neue Vergleichs-
  mediumläufe gestartet werden. Die dafür verwendete GPU ist noch festzulegen.

## 2026-11-06 – Debug-Lauf auf GPU 5 durch JAX-Plattformkonfiguration abgebrochen

- **Start:** Der diagnostische Phase-2-Lauf wurde mit
  `CUDA_VISIBLE_DEVICES=5` und `JAX_PLATFORMS=cuda` gestartet. astronomix
  bestätigte den PALLAS-Backend auf der GPU; damit war keine zweite GPU
  sichtbar.
- **Fehler:** Der Lauf erreichte die eigentliche numerische Stabilitätsprüfung
  nicht. `--runtime-debugging` verwendet in astronomix einen
  `jax.debug.callback`, der ein lokales CPU-Gerät benötigt. Mit
  `JAX_PLATFORMS=cuda` war dieses Gerät deaktiviert, daher brach JAX mit
  `jax.debug.callback failed to find a local CPU device` ab.
- **Interpretation:** Dieser Abbruch sagt nichts über die physikalische
  Stabilität der Supernova aus. GPU 5 wurde korrekt ausgewählt; für den
  Diagnoselauf muss zusätzlich die CPU-Plattform verfügbar sein:
  `CUDA_VISIBLE_DEVICES=5` zusammen mit `JAX_PLATFORMS=cuda,cpu`. Die
  eigentliche Simulation bleibt dabei auf der einzigen sichtbaren GPU 5; die
  CPU wird nur für den Debug-Callback verwendet.
- **Nächster Schritt:** Diagnoselauf mit `JAX_PLATFORMS=cuda,cpu` und derselben
  GPU-Maske wiederholen. Für einen strikt GPU-only Produktionslauf bleibt
  `JAX_PLATFORMS=cuda` möglich, dann aber ohne `--runtime-debugging`.

## 2026-11-06 – Positivitätsgeschütztes Anfangsmedium benötigt CPU-Callback

- **Lauf:** Das neue Anfangsmedium wurde mit `--positivity-protection`,
  `CUDA_VISIBLE_DEVICES=5` und `JAX_PLATFORMS=cuda` gestartet.
- **Ergebnis:** Der Lauf brach beim Eintritt in die Zeitintegration mit
  `jax.debug.callback failed to find a local CPU device` ab. PALLAS wurde
  korrekt auf der einzigen sichtbaren GPU 5 aktiviert; es entstand kein
  numerischer Nichtendlichkeitsfehler und keine neue NPZ-Datei.
- **Interpretation:** Der allgemeine Positivitätsschutz verwendet in dieser
  astronomix-Konfiguration einen JAX-Callback, der zusätzlich ein lokales
  CPU-Gerät benötigt. Für diesen Lauf muss deshalb
  `JAX_PLATFORMS=cuda,cpu` gesetzt werden. `CUDA_VISIBLE_DEVICES=5` begrenzt
  die GPU-Auswahl weiterhin ausschließlich auf GPU 5; die CPU wird nur für den
  Callback verwendet.
- **Zusätzlicher Bedienfehler:** In der verwendeten Shell-Zeile war die
  `tee`-Umleitung nach `--output` nicht korrekt enthalten. Der korrigierte
  Startbefehl wird mit einer separaten Logdatei dokumentiert beziehungsweise
  erneut ausgegeben.

## 2026-11-06 – Referenzlauf für den Vergleich mit Phase-1-Positivitätsschutz

- **Vorhandener Referenzlauf:** Der frühere erfolgreiche Supernova-Lauf ist
  `supernovae_turbolenz_128cells_amp9_cooling15_implicit_cfl02_120snapshots.npz`.
  Sein zugehöriges Medium ist
  `turbulent_medium_128cells_t5_kf25_amp9_cooling_factor15_implicit_cfl02_gpu7.npz`.
  Dieses Medium wurde vor der allgemeinen Phase-1-Positivitätserweiterung
  erzeugt.
- **Versuchsdesign:** Um ausschließlich den Einfluss des numerischen
  Positivitätsschutzes im Anfangsmedium zu untersuchen, müssen Seed,
  Forcierung, Cooling-Modell, Cooling-Parameter, CFL, Auflösung und alle
  Supernova-Parameter identisch bleiben. Nur `--positivity-protection` in
  Phase 1 darf sich unterscheiden.
- **Korrektur der Planung:** Der aktuell gestartete neue Medium-Lauf verwendet
  Schure-CIE-Cooling und `CFL=0.1`; der vorhandene Referenzlauf verwendet das
  einfache Potenzgesetz mit Cooling-Faktor `15` und `CFL=0.2`. Dieser neue Lauf
  ist deshalb kein isolierter Positivitätsschutz-Vergleich. Für einen sauberen
  Vergleich muss das geschützte Medium mit den exakten Referenzparametern neu
  erzeugt werden.

## 2026-11-06 – Ziel des neuen Mediumlaufs: realistisches Cooling

- **Nutzerentscheidung:** Der aktuelle Lauf mit Schure-2009-CIE-Cooling,
  physikalischer Skalierung und aktiviertem Phase-1-Positivitätsschutz soll
  nicht verworfen werden. Ziel ist zunächst die realistischere Cooling-Methode
  zusammen mit der numerisch stabilisierten Mediumerzeugung zu untersuchen.
- **Einordnung:** Der frühere Cooling-Faktor-15-Lauf bleibt eine historische
  Referenz für die bisherige vereinfachte Cooling-Konfiguration. Unterschiede
  zwischen diesem Lauf und dem neuen Schure-Lauf dürfen nicht ausschließlich
  dem Positivitätsschutz zugeschrieben werden, da sich auch das Cooling-Modell
  und die CFL-Konfiguration unterscheiden.
- **Weiterer Vergleich:** Für eine spätere isolierte Untersuchung des
  Phase-1-Positivitätsschutzes kann das bereits vorhandene Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_gpu7.npz` ohne den
  allgemeinen Schutz als Schure-CIE-Kontrollmedium dienen. Die Supernova-Phase
  müsste dann mit identischen Phase-2-Parametern auf beiden Schure-Medien
  durchgeführt werden.

## 2026-11-06 – Allgemeiner Positivitätsschutz für Phase 1 optional aktiviert

- **Ziel:** Ein Kontrollmedium erzeugen, das mit demselben allgemeinen
  Positivitätsschutz wie die Supernova-Phase entwickelt wird. Der Zufallsseed
  und alle physikalischen beziehungsweise turbulenten Parameter bleiben dabei
  unverändert.
- **Implementierung:** `anfangsmedium.py` besitzt nun den optionalen Schalter
  `--positivity-protection`. Wenn er gesetzt ist, verwendet Phase 1
  `POSITIVITY_REDISTRIBUTE` während der Integrationsstufen und pro Zeitschritt
  sowie `vacuum_rest=True`. Ohne den Schalter bleibt das bisherige Verhalten
  reproduzierbar.
- **Metadaten:** Die NPZ-Datei speichert jetzt unter
  `positivity_protection`, ob und mit welchen Modi der allgemeine Schutz aktiv
  war. Die bereits vorhandene OU-Forcierungs-Vakuumsicherung bleibt unabhängig
  davon aktiviert.
- **Prüfung:** Python-Syntaxprüfung, Git-Diff-Prüfung und CLI-Hilfeprüfung
  erfolgreich. Noch kein neues Medium und kein neuer Supernova-Lauf gestartet.
- **Nächster Schritt:** Das Kontrollmedium mit identischem Seed und
  `--positivity-protection` auf einer ausdrücklich ausgewählten freien GPU
  erzeugen und anschließend mit identischer Phase-2-Konfiguration auswerten.

## 2026-11-06 – Parallele Schure-CIE-Vergleichsläufe auf GPU 0 und GPU 2

- **Nutzerfreigabe:** Der Nutzer gab GPU 0 und GPU 2 ausdrücklich als frei
  und zur Verwendung frei.
- **Lauf 1, GPU 0:** Die Supernova-Phase wurde im zuvor erfolgreich erzeugten
  positivitätsgeschützten Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_positivity_gpu5_run2.npz`
  gestartet. Verwendet werden `E_SN=10^51 erg`,
  `explosion_radius=0.03`, `smoothing_cells=2.0`, `duration=0.1`,
  `num_snapshots=120`, `CFL=0.1` und implizites Schure-2009-CIE-Cooling in
  Phase 2. Ausgabe und Log sind
  `supernovae_turbolenz_128cells_schure2009_protected_medium_gpu0_120snapshots.npz`
  beziehungsweise die gleichnamige `.log`-Datei.
- **Lauf 2, GPU 2:** Parallel wurde mit demselben Seed `42`, derselben
  Auflösung `128^3`, derselben Forcierung (`amplitude=9`,
  `wavenumber=25`), `CFL=0.1` und Schure-2009-CIE-Cooling ein neues
  turbulentes Medium erzeugt. Der Lauf verwendet ausdrücklich
  `--disable-vacuum-protection` und **nicht** `--positivity-protection`; damit
  sind beide numerischen Schutzmodule für diesen Kontrolllauf deaktiviert.
  Ausgabe und Log sind
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_unprotected_gpu2.npz`
  beziehungsweise die gleichnamige `.log`-Datei.
- **Technischer Hinweis:** Für die Supernova-Phase wird
  `JAX_PLATFORMS=cuda,cpu` gesetzt, weil der verwendete astronomix-Positivitäts-
  beziehungsweise Callback-Pfad ein lokales CPU-Gerät benötigt. Durch
  `CUDA_VISIBLE_DEVICES=0` bleibt für die Rechnung ausschließlich GPU 0
  sichtbar. Der ungeschützte Mediumlauf verwendet `JAX_PLATFORMS=cuda` und
  `CUDA_VISIBLE_DEVICES=2`.
- **Status beim Start:** Beide Prozesse wurden in separaten Zellij-Sessions
  gestartet und beim ersten Check auf GPU 0 beziehungsweise GPU 2 als aktive
  Python-Prozesse bestätigt. Der endgültige Erfolg oder ein numerischer
  Abbruch ist zum Zeitpunkt dieses Eintrags noch offen.

## 2026-11-06 – Neustart des ungeschützten Medium-Kontrolllaufs

- **Ursache des Neustarts:** Der erste Lauf auf GPU 2 wurde mit
  `JAX_PLATFORMS=cuda` gestartet und scheiterte bereits in der astronomix-
  Zeitintegration an einem JAX-Callback, der ein lokales CPU-Gerät benötigt.
  Es lag dabei noch kein Hinweis auf einen physikalischen Nichtendlichkeits-
  fehler vor.
- **Neuer Lauf:** Der Kontrolllauf wurde mit unveränderten physikalischen und
  numerischen Parametern erneut gestartet, nun mit
  `JAX_PLATFORMS=cuda,cpu`. `CUDA_VISIBLE_DEVICES=2` stellt weiterhin sicher,
  dass nur GPU 2 verwendet wird. `--disable-vacuum-protection` bleibt gesetzt;
  `--positivity-protection` wird nicht verwendet.
- **Session und Ausgabe:** Der Lauf läuft in
  `medium-unprotected-gpu2-20261106-rerun`. Ausgabe und Log sind
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_unprotected_gpu2_rerun.npz`
  beziehungsweise die gleichnamige `.log`-Datei.
- **Kontrolle:** Der Prozess wurde auf GPU 2 mit ungefähr 98 Prozent
  Auslastung und bei etwa 0,5 Prozent Fortschritt bestätigt. Die Supernova-
  Phase läuft parallel weiterhin auf GPU 0.

## 2026-11-06 – Prüfung von AthenaPK, Finite Volume und PP-Flux-Blending

- **Paketprüfung:** In der verwendeten Installation `astronomix==0.6.6`
  wurde kein Solver oder Backend mit der Bezeichnung AthenaPK gefunden. Das
  Paket stellt die Solvermodi `FINITE_VOLUME` und `FINITE_DIFFERENCE` bereit.
- **Aktueller Projektstand:** `anfangsmedium.py` und
  `supernovae_turbolenz.py` verwenden beide `FINITE_VOLUME`. Die bisherige
  Stabilisierung erfolgt dort über `PositivityConfig` mit
  `per_stage_mode=REDISTRIBUTE`, `per_step_mode=REDISTRIBUTE` und
  `vacuum_rest=True`.
- **PP-Optionen:** `positivity_config.preserving_flux=True` ist im installierten
  Paket im Finite-Differenzen-WENO-Flux-Blending implementiert. Für den
  Finite-Volume-Pfad existiert dagegen der positivitätserhaltende
  Rekonstruktions-Limiter `VAN_ALBADA_PP`. Dieser wurde bisher noch nicht in
  einem Projektlauf verwendet.
- **Entscheidung für den nächsten Vergleich:** Der nächste naheliegende,
  direkt kompatible Test ist `FINITE_VOLUME` mit `VAN_ALBADA_PP` bei ansonsten
  identischen Parametern. Ein separater `FINITE_DIFFERENCE`-Lauf mit
  `preserving_flux=True` wäre ein anderer Solververgleich und muss wegen der
  unterschiedlichen WENO-/Zeitintegrationspfade separat geprüft werden.
- **Status:** Es wurde in diesem Prüfschritt kein GPU-Lauf gestartet. Die für
  den Test zu verwendende GPU ist noch festzulegen. Der zuletzt geplante
  ungeschützte Mediumlauf besitzt zusätzlich einen unabhängigen Fehler beim
  Speichern der Metadaten (`vacuum_protection_enabled` nicht definiert), der
  vor einem neuen Kontrolllauf behoben werden muss.

## 2026-11-06 – PP-WENO als auswählbare Simulationsvariante ergänzt

- **Implementierung:** `anfangsmedium.py` akzeptiert nun `--pp-weno`. Der
  Schalter verwendet `FINITE_DIFFERENCE`, `RK4_SSP` und
  `PositivityConfig(preserving_flux=True)`. Ohne den Schalter bleiben
  `FINITE_VOLUME` und `RK2_SSP` unverändert aktiv.
- **Phase 2:** `supernovae_turbolenz.py` übernimmt PP-WENO automatisch aus
  den Medium-Metadaten oder kann es mit `--pp-weno` explizit aktivieren. Die
  Phase 2 verwendet dann ebenfalls `FINITE_DIFFERENCE`, `RK4_SSP` und
  `preserving_flux=True`, während die bisherige Redistribution zusätzlich
  erhalten bleibt.
- **Metadaten:** Solvermodus und PP-WENO-Aktivierung werden in Medium- und
  Supernova-Ausgaben gespeichert beziehungsweise ausgegeben.
- **Fehlerkorrektur:** Die bisher fehlende lokale Variable
  `vacuum_protection_enabled` beim Speichern des Mediums wurde ergänzt. Damit
  kann ein erfolgreich integrierter ungeschützter Lauf künftig als NPZ-Datei
  gespeichert werden.
- **Prüfungen:** `git diff --check`, Python-Syntaxprüfung, CLI-Hilfeprüfung
  und eine CPU-only-Konfigurationsprüfung waren erfolgreich. Dabei wurde
  `solver_mode=FINITE_DIFFERENCE`, `time_integrator=RK4_SSP` und
  `preserving_flux=True` korrekt durch `finalize_config` bestätigt. Noch kein
  GPU-Lauf gestartet; GPU-Freigabe steht aus.

## 2026-11-06 – PP-WENO ersetzt Redistribution in Phase 2

- **Nutzerentscheidung:** PP-WENO soll als eigenständige numerische
  Schutzmethode getestet werden. Die Supernova-Phase darf bei aktiviertem
  PP-WENO daher nicht zusätzlich `REDISTRIBUTE` verwenden.
- **Änderung:** `supernovae_turbolenz.py` verwendet bei PP-WENO nun ausschließlich
  `PositivityConfig(preserving_flux=True)`. Damit sind
  `per_stage_mode=NONE`, `per_step_mode=NONE` und `vacuum_rest=False` aktiv.
  Ohne PP-WENO bleibt die bisherige Phase-2-Konfiguration mit Redistribution
  und `vacuum_rest=True` unverändert.
- **Metadaten:** Die Supernova-Ausgabe kennzeichnet bei PP-WENO die beiden
  Redistribution-Modi als `none` und `vacuum_rest` als `false`.
- **Status:** Noch kein GPU-Lauf gestartet. Der nächste Lauf ist ein PP-WENO-
  Mediumlauf mit Seed 42 und den bisherigen realistischen Schure-CIE-
  Parametern auf einer ausdrücklich freigegebenen GPU.

## 2026-11-06 – Ungültige Ergebnisse optional zur Fehleranalyse speichern

- **Nutzerentscheidung:** Nicht-endliche oder zeitlich ungültige Ergebnisse
  sollen für die Ursachenanalyse gespeichert werden können, dürfen aber nicht
  als gültige Simulationsdaten behandelt werden.
- **Implementierung:** `anfangsmedium.py` und
  `supernovae_turbolenz.py` besitzen nun `--save-invalid`. Mit diesem Schalter
  werden auch Rohzustände mit NaN/Inf gespeichert; die NPZ-Metadaten enthalten
  dann `valid=false`, `invalid_output_saved=true` und
  `validity_diagnostics`. Ohne den Schalter bleibt das bisherige Verhalten
  bestehen: ungültige Zustände werden verworfen und als Fehler gemeldet.
- **Supernova-Diagnostik:** Bei nicht-endlichen Supernova-Snapshots wird die
  vorhandene Detaildiagnose zum ersten fehlerhaften Snapshot zusätzlich in den
  Metadaten abgelegt.
- **Laufstatus:** Der bereits gestartete PP-WENO-Mediumlauf wurde vor dieser
  Änderung gestartet und verwendet den neuen Schalter noch nicht. Er wurde
  nicht gestoppt; die neue Speicheroption gilt ab dem nächsten Start.

## 2026-11-06 – PP-WENO-Medium und anschließende Supernova verkettet

- **Medium:** Der bereits laufende PP-WENO-Mediumlauf auf der ausdrücklich
  freigegebenen GPU 5 wird nicht dupliziert. Er verwendet Seed `42`,
  `128^3` Zellen, `CFL=0.1`, Forcierungsamplitude `9`, Wellenzahl `25`,
  Schure-2009-CIE-Cooling und aktivierte OU-Vakuumsicherung, aber keinen
  allgemeinen `REDISTRIBUTE`-Schutz. Ausgabe:
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`.
- **Verkettete Phase 2:** Eine neue Zellij-Session
  `ppweno-supernova-after-medium-gpu5-20261106` wartet auf den Abschluss des
  Mediumprozesses und startet danach automatisch die Supernova auf GPU 5.
  Die Phase 2 verwendet PP-WENO ohne Redistribution, `duration=0.1`,
  `120` Snapshots, `E_SN=10^51 erg`, Explosionsradius `0.03`,
  `smoothing_cells=2.0` und implizites Schure-CIE-Cooling.
- **Fehleranalyse:** Die Supernova-Phase wird mit `--save-invalid` gestartet,
  damit auch nicht-endliche Snapshots für die Diagnose gespeichert werden und
  über die NPZ-Metadaten als `valid=false` erkennbar bleiben.
- **Kontrolle beim Start der Verkettung:** Der Mediumprozess war aktiv auf GPU 5
  bestätigt; die neue Wartesession war aktiv. Die Supernova hatte zu diesem
  Zeitpunkt noch nicht begonnen.

## 2026-11-06 – PP-WENO-Supernova in vorhandenem geschütztem Medium

- **Ziel:** Die neue PP-WENO-Phase 2 unabhängig davon testen, ob auch das
  turbulente Medium mit PP-WENO erzeugt wurde.
- **Eingabe:** Verwendet wird das bereits validierte Schure-CIE-Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_positivity_gpu5_run2.npz`.
  Dieses Medium wurde ursprünglich mit Finite Volume und allgemeinem
  Positivitätsschutz erzeugt.
- **Phase 2:** Der Supernovalauf verwendet auf GPU 6 explizit
  `FINITE_DIFFERENCE/WENO`, `RK4_SSP` und `preserving_flux=True`. Die
  Redistribution und `vacuum_rest` sind in dieser PP-WENO-Variante deaktiviert.
  Verwendet werden `duration=0.1`, `120` Snapshots, `E_SN=10^51 erg`,
  `explosion_radius=0.03`, `smoothing_cells=2.0`, `CFL=0.1` und implizites
  Schure-2009-CIE-Cooling.
- **Fehleranalyse:** `--save-invalid` ist aktiviert. Ausgabe und Log sind
  `supernovae_turbolenz_128cells_schure2009_existing_protected_medium_ppweno_gpu6_120snapshots.npz`
  beziehungsweise die gleichnamige `.log`-Datei. Ungültige Ergebnisse werden
  gespeichert, aber in den Metadaten als `valid=false` markiert.
- **Kontrolle beim Start:** GPU 6 und Prozess PID 888876 wurden bestätigt; der
  Log weist den erwarteten Finite-Difference/WENO-Solver und PP-WENO aus.

## 2026-11-07 – Ergebnis des PP-WENO-Medium- und Supernovatests

- **Medium:** Der PP-WENO-Mediumlauf auf GPU 5 wurde erfolgreich beendet und
  als `turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`
  gespeichert. Die Metadaten bestätigen `solver_mode=finite_difference`,
  `pp_weno=true`, deaktivierte Redistribution und aktivierte
  OU-Vakuumsicherung. Der Lauf wurde vor der Einführung von `--save-invalid`
  gestartet; deshalb enthält seine ältere Ausgabe noch kein explizites
  `valid`-Feld. Die damalige Speicherlogik hätte nicht-endliche Zustände nicht
  gespeichert, daher ist die gespeicherte Mediumdatei als gültig einzustufen.
- **Supernova:** Die Phase 2 auf GPU 6 wurde mit demselben PP-WENO-Solver,
  ohne Redistribution, abgeschlossen und dank `--save-invalid` gespeichert:
  `supernovae_turbolenz_128cells_schure2009_existing_protected_medium_ppweno_gpu6_120snapshots.npz`.
  Die Metadaten melden `valid=false` und `invalid_output_saved=true`.
- **Numerischer Fehler:** Der erste fehlerhafte Snapshot ist `index=119` mit
  lokaler Zeit `NaN`; betroffen sind Dichte, alle drei Geschwindigkeiten und
  Druck. Die Zeitpunkte sind nicht streng monoton. Die Datei ist damit nur für
  Fehleranalyse geeignet und darf nicht als gültiger Trainings- oder
  Vergleichsdatensatz verwendet werden.
- **GPU-Status:** Beide Python-Prozesse sind beendet; GPU 5 und GPU 6 sind
  wieder frei.

## 2026-11-07 – Supernova im numerisch gültigen PP-WENO-Medium

- **Eingabe:** Für den neuen Lauf wird das numerisch gültige Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`
  verwendet. Damit sind sowohl die Mediumerzeugung als auch die Supernova-
  Phase auf PP-WENO abgestimmt.
- **Phase 2:** Die Supernova läuft mit `FINITE_DIFFERENCE/WENO`,
  `preserving_flux=True`, ohne Redistribution und ohne `vacuum_rest`. Die
  Parameter sind `duration=0.1`, `120` Snapshots, `E_SN=10^51 erg`,
  `explosion_radius=0.03`, `smoothing_cells=2.0`, `CFL=0.1` und implizites
  Schure-2009-CIE-Cooling.
- **Hardware und Ausgabe:** Der Lauf wurde nach Prüfung einer freien GPU auf
  GPU 1 in der Zellij-Session `supernova-valid-ppweno-medium-gpu1-20261107`
  gestartet. Ausgabe und Log sind
  `supernovae_turbolenz_128cells_schure2009_valid_ppweno_medium_gpu1_120snapshots.npz`
  beziehungsweise die gleichnamige `.log`-Datei. `--save-invalid` bleibt
  aktiviert, um einen möglichen numerischen Fehler diagnostisch zu sichern.
- **Kontrolle beim Start:** Prozess PID 1836259 und GPU 1 wurden bestätigt;
  der Fortschritt lag beim ersten Check bei etwa 0,1 Prozent.

## 2026-11-07 – PP-WENO-Supernova im gültigen PP-WENO-Medium beendet

- **Ergebnis:** Die Supernova-Simulation im numerisch gültigen PP-WENO-Medium
  wurde auf GPU 1 vollständig durchlaufen und als NPZ-Datei gespeichert:
  `supernovae_turbolenz_128cells_schure2009_valid_ppweno_medium_gpu1_120snapshots.npz`.
- **Numerische Gültigkeit:** Die Ausgabe ist trotz erfolgreichem Durchlauf
  ungültig: `valid=false`, `invalid_output_saved=true`. Die Zeitpunkte reichen
  nicht endlich bis `t=5.1`; der erste fehlerhafte Snapshot ist `index=119`
  mit lokaler Zeit `NaN`. Dichte, alle drei Geschwindigkeiten und Druck sind
  im fehlerhaften Snapshot nicht endlich.
- **Interpretation:** PP-WENO ohne Redistribution stabilisiert diesen
  Supernova-Lauf in dem zuvor gültigen Medium nicht bis zum letzten Snapshot.
  Die Datei bleibt für die Fehleranalyse erhalten, darf aber nicht als gültiger
  Simulations- oder Trainingsdatensatz verwendet werden.
- **GPU-Status:** Prozess und GPU-Lauf sind beendet; GPU 1 ist wieder frei.

## 2026-11-08 – PP-WENO mit zusätzlichem Redistribution- und Vacuum-Rest-Schutz

- **Nutzerentscheidung:** Nach dem ungültigen PP-WENO-Lauf soll die Wirkung
  einer kombinierten Schutzkonfiguration getestet werden.
- **Neue Option:** `supernovae_turbolenz.py` akzeptiert nun
  `--pp-weno-with-redistribute`. Diese Variante aktiviert gleichzeitig
  `FINITE_DIFFERENCE/WENO`, `preserving_flux=True`,
  `per_stage_mode=REDISTRIBUTE`, `per_step_mode=REDISTRIBUTE` und
  `vacuum_rest=True`.
- **Abgrenzung:** Der bisherige reine PP-WENO-Modus bleibt unverändert und
  verwendet keine Redistribution. Der normale Finite-Volume-Modus behält
  ebenfalls seine bisherige Redistribution-Konfiguration.
- **Prüfung:** Syntaxprüfung, CLI-Hilfe und Git-Diff-Prüfung erfolgreich. Der
  Vergleichslauf auf GPU 1 steht nach dem Commit noch aus.

## 2026-11-08 – Vergleichslauf PP-WENO plus Redistribution gestartet

- **Start:** Der Vergleichslauf wurde nach Prüfung der freien GPU 1 in der
  Zellij-Session `supernova-ppweno-redistribute-gpu1-20261108` gestartet.
- **Konfiguration:** Eingabe ist das gültige PP-WENO-Medium
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`.
  Aktiv sind `FINITE_DIFFERENCE/WENO`, `preserving_flux=True`,
  `REDISTRIBUTE`, `vacuum_rest=True`, `CFL=0.1`, 120 Snapshots,
  `E_SN=10^51 erg`, Explosionsradius `0.03`, implizites Schure-CIE-Cooling
  und `--save-invalid`.
- **Ausgabe:**
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_medium_gpu1_120snapshots.npz`
  mit gleichnamigem Log.
- **Kontrolle:** Der Prozess wurde auf GPU 1 bestätigt. Das Log weist beide
  Schutzkomponenten ausdrücklich als aktiv aus; die Supernova-Integration hat
  begonnen.

## 2026-11-08 – Paralleler CFL-Vergleichslauf mit CFL=0.05

- **Versuchsdesign:** Der bestehende Lauf auf GPU 1 verwendet `CFL=0.1`.
  Parallel wurde auf GPU 2 ein ansonsten identischer Lauf mit `CFL=0.05`
  gestartet. Damit wird ausschließlich der Einfluss der kleineren internen
  CFL-Zeitschritte untersucht; `duration=0.1` bleibt bei beiden Läufen gleich.
- **Gemeinsame Konfiguration:** Beide Läufe verwenden das gültige PP-WENO-
  Medium, `FINITE_DIFFERENCE/WENO`, PP-Flux-Blending,
  `REDISTRIBUTE`, `vacuum_rest=True`, implizites Schure-CIE-Cooling,
  `E_SN=10^51 erg`, Explosionsradius `0.03`, `120` Snapshots und
  `--save-invalid`.
- **GPU 2-Ausgabe:**
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_cfl005_medium_gpu2_120snapshots.npz`
  mit gleichnamigem Log.
- **Kontrolle beim Start:** GPU 1 rechnete den CFL-0.1-Lauf weiter; GPU 2
  wurde für den CFL-0.05-Lauf bestätigt. Beide Logs zeigten beim Start keine
  Fehlermeldung.

## 2026-11-09 – Beide CFL-Vergleichsläufe numerisch gültig

- **CFL=0.1:** Der Lauf auf GPU 1 wurde vollständig beendet und in
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_medium_gpu1_120snapshots.npz`
  gespeichert. Die Metadaten melden `valid=true`; alle Zustände und Zeitpunkte
  sind endlich und die Zeitpunkte streng monoton.
- **CFL=0.05:** Der parallele Lauf auf GPU 2 wurde ebenfalls vollständig
  beendet und in
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_cfl005_medium_gpu2_120snapshots.npz`
  gespeichert. Auch hier melden die Metadaten `valid=true`, endliche Zustände
  und streng monotone Zeitpunkte.
- **Interpretation:** Die Halbierung der CFL-Zahl war für die numerische
  Gültigkeit in dieser Konfiguration nicht erforderlich; beide Läufe waren
  erfolgreich. Unterschiede zwischen den Ergebnissen müssen nun über Felder,
  Erhaltungsgrößen und Laufzeiten untersucht werden, nicht nur über den
  Erfolgsstatus.
- **GPU-Status:** Die beiden Simulationsprozesse sind beendet. GPU 2 ist frei;
  auf GPU 1 laufen beim Check noch andere Prozesse, die nicht zu diesen beiden
  Läufen gehören.

## 2026-11-09 – Tutor-Rückmeldung: CFL=0.5, PP-Flux-Blending und Literaturparameter

- **Neue Prüfaufträge:** Für die aktuelle numerische Konfiguration soll ein
  weiterer Supernovalauf mit `CFL=0.5` auf Gültigkeit geprüft werden. Außerdem
  soll der Einfluss von PP-Flux-Blending ohne zusätzliche Redistribution und
  ohne `vacuum_rest` nachvollziehbar ausgewertet werden. Ein solcher reiner
  PP-WENO-Phase-2-Lauf wurde bereits durchgeführt und endete am letzten
  Snapshot mit nicht-endlichen Werten; die Ausgabe ist als `valid=false`
  diagnostisch gespeichert.
- **Literaturrecherche:** Als erste belastbare Referenzen für die Auswahl von
  Trainingsbereichen wurden Kim & Ostriker (2015), Zhang & Chevalier (2018)
  und Gaensler et al. (2011) identifiziert. Kim & Ostriker untersuchen
  mittlere Wasserstoffdichten von `0.1...100 cm^-3` und verwenden für eine
  einzelne Supernova typischerweise `10^51 erg`. Zhang & Chevalier verwenden
  turbulente Machzahlen `M=3, 10, 30` sowie mittlere Dichten von `1, 10, 100
  cm^-3`; für W44 wird `M >= 10` und für W28 `M <= 3` diskutiert. Für warmes
  ionisiertes Medium berichten Gaensler et al. eine niedrige Schallmachzahl
  `M_s <= 2`.
- **Vorläufige Interpretation:** Für Trainingsdaten sollte zunächst ein
  explizit gekennzeichneter Bereich aus mehreren ISM-Regimen statt eines
  einzelnen "realistischen" Punktes abgedeckt werden. Die endgültige Auswahl
  von Dichte-, Machzahl-, Energie-, Temperatur- und Kühlparametern ist noch
  mit der Betreuung abzustimmen.
- **Vorgemerkte Literatur mit Quellen:**
  - Kim, C.-G. & Ostriker, E. C. (2015), *Momentum Injection by Supernovae
    in the Interstellar Medium*, ApJ 802, 99,
    [arXiv:1410.1537](https://arxiv.org/abs/1410.1537). Verwendbar für die
    Referenzenergie einer einzelnen Supernova von ungefähr `10^51 erg`,
    mittlere Wasserstoffdichten `n_H=0.1...100 cm^-3` und die Abhängigkeit
    der Schalenbildung beziehungsweise des Impulseintrags von der Dichte.
  - Zhang, D. & Chevalier, R. A. (2018), *Numerical simulations of supernova
    remnants in turbulent molecular clouds*, MNRAS 477, 4521,
    [arXiv:1807.06603](https://arxiv.org/abs/1807.06603). Verwendbar für
    turbulente Machzahlen `M=3, 10, 30`, mittlere Dichten `n_H=1, 10,
    100 cm^-3` sowie den Vergleich von weniger und stärker turbulenten
    Umgebungen; die Diskussion ordnet W28 ungefähr `M<=3` und W44 ungefähr
    `M>=10` zu.
  - Gaensler, B. M. et al. (2011), *Low–Mach-number turbulence in
    interstellar gas revealed by radio polarization gradients*, Nature 478,
    214–217, [arXiv:1110.2896](https://arxiv.org/abs/1110.2896). Verwendbar
    als Beobachtungsreferenz für warmes ionisiertes Gas mit einer niedrigen
    Schallmachzahl `M_s<=2`.
  - Schure, K. M. et al. (2009), *A new radiative cooling curve based on an
    up to date plasma emission code*, A&A 508, 751,
    [arXiv:0909.5204](https://arxiv.org/abs/0909.5204). Verwendbar als
    Quelle der tabellierten optisch-dünnen CIE-Kühlkurve; Titel, Autoren und
    arXiv-/A&A-Verweis wurden anhand der Originalquelle geprüft.
- **GPU-Status:** Der CFL-0.5-Lauf wurde noch nicht gestartet, da für jeden
  neuen GPU-Lauf zunächst eine freie und ausdrücklich freigegebene GPU
  benötigt wird.

## 2026-11-09 – CFL=0.5-Supernova gestartet

- **Nutzerfreigabe:** GPU 2 wurde ausdrücklich als frei für den Lauf
  freigegeben.
- **Ziel:** Prüfung, ob die bisher erfolgreiche PP-WENO-Konfiguration auch
  mit der größeren CFL-Zahl `0.5` numerisch gültig bleibt.
- **Eingabe:**
  `turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`.
- **Phase 2:** `FINITE_DIFFERENCE/WENO`, PP-Flux-Blending,
  `REDISTRIBUTE`, `vacuum_rest=True`, implizites Schure-2009-CIE-Cooling,
  `duration=0.1`, `120` Snapshots, `E_SN=10^51 erg`,
  `explosion_radius=0.03`, `smoothing_cells=2.0` und `CFL=0.5`.
- **Hardware und Session:** Der Lauf wurde ausschließlich mit
  `CUDA_VISIBLE_DEVICES=2` in der Zellij-Session
  `supernova-ppweno-redistribute-cfl050-gpu2-20261109` gestartet. Beim
  Start war der Python-Prozess auf GPU 2 bestätigt; die Integration hatte
  begonnen, ein Endergebnis liegt noch nicht vor.
- **Ausgabe:**
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_cfl050_medium_gpu2_120snapshots.npz`
  sowie die gleichnamige `.log`-Datei.

## 2026-11-09 – Parameterbereichs-PDF um Literaturbereiche erweitert

- **Anlass:** Die PDF soll neben den aktuell verwendeten Einzelwerten die
  recherchierten relevanten Bereiche ausdrücklich und getrennt aufführen.
- **Erweiterung:** Eine zusätzliche Übersicht dokumentiert nun die
  Literaturanker und vorgeschlagenen Stützstellen für mittlere Dichte,
  turbulente Machzahl, Einzel- und Mehrfach-Supernovaenergien,
  Temperatur/ISM-Phase, Cooling-Temperaturbereich und Explosionsradius.
  Designbereiche wie `0.5...2 x 10^51 erg` sind ausdrücklich als
  Explorationsvorschlag und nicht als vollständige Beobachtungsverteilung
  gekennzeichnet.
- **Ausgaben:** Aktualisiert wurden
  `parameterbereiche_supernova_trainingsdaten.pdf`,
  `parameterbereiche_supernova_trainingsdaten.tex` und
  `make_parameter_pdf.py`. Die PDF ist eine gültige vierseitige Datei; das
  Erzeugungsskript wurde per Python-Kompilierung geprüft.

## 2026-11-09 – Sternwind-Relevanz und serielles Trainingsdatensatz-Skript

- **Sternwind-Recherche:** Fichtner et al. (2024), *Connecting stellar and
  galactic scales: Energetic feedback from stellar wind bubbles to supernova
  remnants*, [arXiv:2402.11008](https://arxiv.org/abs/2402.11008), berichten
  vor der Supernova von Wind-/Ionisationsblasen mit Größen von mehreren bis
  einigen zehn Parsec. Die Vor-Supernova-Rückkopplung senkt die lokale Dichte
  und kann dadurch radiative Verluste des späteren Supernova-Überrests
  verzögern; die Supernova dominiert trotzdem meist das Gesamtenergiebudget.
  Sternwind ist für unser Problem daher nicht generell irrelevant, sondern
  sollte als eigener Kontrollvergleich mit und ohne Vor-Supernova-Wind
  behandelt werden. Die aktuelle zweiphasige Simulation enthält noch keinen
  Sternwind.
- **Modellierungsentscheidung:** Der bisherige Lauf ohne Sternwind bleibt der
  Basiskontrollfall. Ein Windvergleich benötigt noch festgelegte
  Progenitorparameter (Winddauer, Massenverlust, Windgeschwindigkeit und
  Injektionsradius) sowie eine zeitliche Zuordnung zur physikalischen
  Referenzskalierung. Diese Parameter wurden noch nicht als wissenschaftliche
  Standardwerte festgelegt.
- **Neue Datei:**
  `Praktikum_Datenzubereitung/run_training_dataset.py` führt mehrere
  Experimente seriell aus. Pro Experiment wird zuerst `anfangsmedium.py` und
  anschließend `supernovae_turbolenz.py` aufgerufen. Das Skript streamt die
  Ausgaben in ein Log, schreibt ein JSON-Manifest, prüft die Medium-Metadaten
  und startet die Supernova standardmäßig nicht, wenn das Medium als ungültig
  markiert ist.
- **Konfigurationsvorlage:**
  `Praktikum_Datenzubereitung/training_dataset_config.example.json` enthält
  einen reproduzierbaren Beispielaufbau mit mehreren Experimenten. Der
  Probelauf mit `--dry-run` war erfolgreich und startete keine Simulation.
  GPU-Auswahl erfolgt weiterhin ausschließlich über `CUDA_VISIBLE_DEVICES`;
  das Skript startet keine parallelen Läufe.

## 2026-11-09 – Fehleranalyse des CFL=0.5-PP-WENO-Supernovalaufs

- **Untersuchter Lauf:**
  `supernovae_turbolenz_128cells_schure2009_ppweno_redistribute_cfl050_medium_gpu2_120snapshots.npz`.
  Verwendet wurden PP-WENO/PP-Flux-Blending, `REDISTRIBUTE`,
  `vacuum_rest=True`, implizites Schure-2009-CIE-Cooling, `CFL=0.5`,
  `E_SN=10^51 erg`, `explosion_radius=0.03` und 120 Snapshots.
- **Tatsächlicher Abbruch:** Der Fortschrittsbalken erreichte nur etwa 5.9 %.
  Der letzte tatsächlich beschriebene Snapshot liegt bei lokaler Zeit
  `t≈0.005844`; danach sind die Snapshot-Puffer überwiegend mit Nullen
  vorbelegt und der letzte Eintrag ist `NaN`. Die Ausgabe `100 %` ist hier
  kein erfolgreicher Abschluss: Der astronomix-Fortschrittsbalken setzt bei
  nicht-endlicher Zeit den Anzeigewert künstlich auf 100 %.
- **Numerisches Ergebnis:** `valid=false`, `finite_states=false` und
  `finite_time_points=false`. Die Datei wurde nur wegen `--save-invalid`
  gespeichert und darf nicht als Trainingsdatensatz verwendet werden.
- **Vergleich:** Der gleiche PP-WENO-Solver mit Redistribution war bei
  `CFL=0.1` und `CFL=0.05` gültig. Der reine PP-WENO-Lauf ohne Redistribution
  scheiterte ebenfalls, aber später bei ungefähr `t≈0.0254`. Damit ist
  `CFL=0.5` ein klarer Verstärker der Instabilität, aber nicht die alleinige
  Ursache des grundsätzlichen PP-WENO-Problems.
- **Eingangsmedium:** Das verwendete PP-WENO-Medium ist endlich, enthält aber
  sehr druckarme Zellen: `rho_min≈7.67e-2`, `p_min≈2.40e-5` und eine lokale
  Machzahl bis ungefähr `79`. Zwei Zellen liegen bereits bei `M>10`. Der
  Standard-Positivitätsschutz arbeitet nur mit `minimum_density=1e-14` und
  `minimum_pressure=1e-14`; er verhindert damit negative Werte, begrenzt aber
  keine physikalisch extrem kleinen positiven Drücke oder hohen Machzahlen.
- **Wahrscheinliche Ursache:** Die starke, nur wenige Gitterzellen große
  Supernova-Druckquelle trifft auf diese druckarmen Hoch-Mach-Zellen. Bei
  `CFL=0.5` ist der explizite SSPRK4/WENO-Schritt zu groß, sodass in mindestens
  einer 3D-Zelle die interne Energie beziehungsweise der Druck nicht mehr
  endlich wird. `REDISTRIBUTE` und `vacuum_rest` greifen erst bei den sehr
  niedrigen Dichte-/Positivitätsschwellen und können diesen Hoch-Mach-/Druck-
  overshoot nicht zuverlässig verhindern.
- **Cooling-Bewertung:** Das implizite Schure-Cooling ist als alleinige Ursache
  nicht belegt, weil die identische Phase-2-Cooling-Konfiguration in den
  `CFL=0.1`- und `CFL=0.05`-Redistribution-Läufen gültig war. Es beeinflusst
  jedoch die thermische Entwicklung und kann die druckarmen Bereiche
  verschärfen. Ein exakter erster NaN-Operator wurde in diesem Lauf nicht
  protokolliert, da `--runtime-debugging` nicht aktiviert war.
- **Nächster diagnostischer Schritt:** Ein einzelner kurzer Wiederholungslauf
  mit `--runtime-debugging` und derselben Konfiguration kann den ersten
  fehlerhaften Operator beziehungsweise die erste NaN-/Druckverletzung genauer
  lokalisieren. Dafür ist eine ausdrückliche GPU-Freigabe erforderlich.

## 2026-11-09 – Kritische Nachprüfung: Schutzlücken statt gesicherter Hoch-Mach-Ursache

- **Korrektur der vorigen Interpretation:** Die Hoch-Mach-Zellen im Medium
  sind nachgewiesen, ihre kausale Verbindung mit dem CFL-0.5-Abbruch jedoch
  nicht. Weder der erste fehlerhafte 3D-Ort noch der erste fehlerhafte
  Rechenoperator wurden gespeichert. Die Behauptung, die Supernova habe
  gerade diese Zellen erreicht und dadurch den Abbruch ausgelöst, ist nicht
  belegt. Hohe Machzahl allein ist kein Instabilitätsbeweis. CFL=0.5 ist in
  diesem Versuch gescheitert; eine allgemeine Stabilitätsgrenze folgt daraus
  nicht. Die letzte echte Ausgabe liegt bei lokal t=0.005844, der Logfortschritt
  vor NaN bei etwa 5.9 %; der exakte Ausfallzeitpunkt ist nicht gespeichert.
- **CPU-Funktionstests:** Neu angelegt und erfolgreich ausgeführt:
  `Praktikum_Datenzubereitung/diagnose_ppweno_schutz.py`. Keine Simulation oder
  GPU-Nutzung; JAX meldete ausschließlich CpuDevice(0). Tests beziehen sich
  auf die aktuell installierten astronomix-Quellen im pde-Environment; ein
  vollständiger historischer Quellcode-Hash des ursprünglichen Laufs fehlt.
- **Mehrdimensionale Limiter-Lücke:** `_hydro_step_rhs` begrenzt die Flüsse
  jeder Achse ausgehend vom gleichen Zustand getrennt und addiert danach die
  drei Inkremente. Ein synthetischer Test mit dem echten Limiter ergibt aus
  rho=1 für jedes einzelne Achsenupdate rho=0.4, insgesamt aber rho=-0.8.
  Verwendet wurde dt/dx=0.05 und ein synthetischer Dichtefluss mit Steigung 12.
  Dies beweist eine fehlende allgemeine Garantie für das zusammengesetzte
  Update, nicht dass genau diese Flüsse im Supernova-Lauf vorkamen. Die
  zugrundeliegende Literatur verlangt eine geeignete positive Zerlegung:
  Hu, Adams & Shu, https://arxiv.org/abs/1203.1540 (Methodenteil).
- **Runge-Kutta-Kopplung:** `_integrators/_explicit_rk.py:ssprk4` ruft vor
  vier RHS-Auswertungen `pre_stage` auf, vor der fünften (`rhs(u4, ...)`)
  nicht. Der Hook-Test bestätigt diese Aufrufreihenfolge. Ein unzulässiges
  u4 kann daher vor der abschließenden Korrektur schon in WENO und Cooling
  gelangen. Zusätzlich begrenzt der Limiter U+deltaU, während RK teilweise
  gewichtete Zustände plus deltaU bildet. In der letzten Kombination gibt
  es sogar einen negativen Startzustandskoeffizienten. Bei nichtlinearem
  Flux-Blending/Cooling darf die SSP-Garantie deshalb nicht ungeprüft aus
  der Bezeichnung RK4_SSP übernommen werden.
- **Rundung des Druckbodens:** Gespeicherte Felder sind float32. Beim Aufbau
  E=E_kin+p/(gamma-1) kann der Boden p=1e-14 gegenüber E_kin verloren gehen.
  Beispiel: float32(1000+1.5e-14)-float32(1000)=0. Eine nachgeschaltete
  Subtraktion zur Druckrekonstruktion kann Null oder kleine negative Werte
  liefern. Dies ist ein nachgewiesener arithmetischer Mechanismus, nicht
  die eindeutige Rekonstruktion des konkreten NaN-Auslösers.
- **Validierung bislang unzureichend:** Aus den tatsächlich beschriebenen
  zentralen Schnitten wurden im CFL-0.1-Lauf 7 Zell-Snapshot-Einträge mit
  p<=0 gefunden (globales Schnittminimum -1.820885e-6), im CFL-0.05-Lauf 47
  (Minimum -3.3708284e-6). Beide Dateien melden dennoch valid=true, weil der
  Export nur Endlichkeit und Zeitmonotonie prüft. Vollständiges Durchlaufen
  ist damit nachgewiesen, strikte Positivität und physikalische Gültigkeit
  nicht. Die Zahlen gelten nur für gespeicherte Schnitte, nicht alle 3D-Zellen.
- **Cooling bleibt prüfbedürftig:** Der implizite Pfad führt maximal 50
  ungedämpfte Fixpunktiterationen aus, ohne Konvergenzfehler zu melden.
  Im FD-Pfad wird die Cooling-Energieänderung zu den bereits begrenzten
  hydrodynamischen Inkrementen addiert; der Flux-Limiter prüft diese Summe
  nicht. Der Temperaturboden verwirft Cooling-Updates unterhalb des Bodens
  und behält die alte Temperatur; er hebt bereits kältere Zellen nicht an.
  Eine stabile, positivitätserhaltende Gesamtkopplung ist dadurch nicht
  garantiert. Kleinere CFL-Erfolge schließen Cooling als Mitursache nicht aus.
- **Folgerung und nächste Schritte:** Schutz vor jeder Flussauswertung,
  gemeinsame Positivitätsprüfung von 3D-Flüssen und Quellen sowie eine
  rundungsrobuste Druckrekonstruktion untersuchen. Für kausalen Nachweis
  werden 3D-Diagnosen vor/nach jedem Teilschritt benötigt (erste Verletzung,
  Ort, rho, p, E, kinetische Energie, dt und Cooling-Konvergenz). NaN-Ersetzung
  durch Nullen würde Fehler verdecken. Kein Solver-Fix und kein neuer
  Produktionslauf in dieser Nachprüfung vorgenommen.

## 2026-11-09 – Tutor empfiehlt supersonische Trainingsläufe

- **Nutzerhinweis:** Der Tutor meint, dass nun supersonische Läufe gestartet
  werden können. Als nächster wissenschaftlicher Schritt soll daher eine
  supersonische Turbulenzkonfiguration für die Datenerzeugung untersucht
  werden.
- **Bisherige Ergebnisse, die dabei zu beachten sind:** Es gab bereits
  Amplitude-9-Läufe, deren charakteristisches Verhältnis
  `<|v|>/<c_s>` am Ende bei ungefähr `1.23` lag (Cooling-Faktor 15,
  `CFL=0.2`). Diese Größe ist nicht identisch mit der räumlichen Verteilung
  lokaler Machzahlen. Ein anderer Amplitude-9-Lauf ohne hinreichendes Cooling
  hatte am Ende keine lokal supersonischen Zellen. Daher muss vor der Auswahl
  eines Datensatzes klar sein, ob „supersonisch“ das globale Verhältnis, die
  mittlere lokale Machzahl oder einen Anteil der Zellen mit `M>1` bedeutet.
- **Numerische Vorbehalte:** Die vorherige Fehleranalyse hat offene Fragen
  zur multidimensionalen PP-WENO-Begrenzung, zu den SSPRK-Stufen, zur
  float32-Druckrekonstruktion und zur Kopplung des impliziten Cooling-Terms
  aufgezeigt. Außerdem meldeten CFL-0.1/0.05-Ausgaben `valid=true`, obwohl
  die gespeicherten Schnitte einzelne nichtpositive Drücke enthielten. Ein
  supersonischer Zustand darf deshalb nicht allein anhand endlicher Werte
  oder des Fortschrittsbalkens als gültig eingestuft werden.
- **Planungsstatus:** Noch keine neue Machzahl, Forcing-Amplitude, Cooling-
  Einstellung oder CFL-Zahl festgelegt; keine Simulation gestartet. Für den
  nächsten Versuch sind Zieldefinition für die Machzahl, Auswahl des bereits
  vorhandenen validierten Mediums und Positivitätskriterien vorab festzulegen.

## 2026-11-09 – Validierung im seriellen Trainingsdaten-Runner korrigiert

- **Anlass:** Der Runner las das Metadatenfeld `metadata`, während beide
  Simulationsskripte `metadata_json` in ihren NPZ-Dateien speichern. Außerdem
  wurde Phase 2 allein anhand des Prozess-Exitcodes als abgeschlossen markiert.
- **Änderung:** `run_training_dataset.py` liest jetzt `metadata_json` (mit
  Rückwärtskompatibilität für `metadata`) und verlangt für neu erzeugte Medien
  explizit `valid=true`. Zusätzlich prüft es im Medium `primitive_state` auf
  erwartete Form, Endlichkeit sowie strikt positive Dichte und Druck.
- **Phase-2-Prüfung:** Nach Exit-Code 0 validiert der Runner die
  Supernova-NPZ-Metadaten, Felder, Endlichkeit, Zeitmonotonie sowie strikt
  positive Dichte und Druck in den gespeicherten zentralen Schnitten. Nur dann
  wird der Manifeststatus `complete`; andernfalls `supernova_invalid`. Die
  Prüfung der Supernova-Schnitte ersetzt keine Prüfung des gesamten
  3D-Zustands; die NPZ-Datei enthält hier nur zentrale 2D-Schnitte.
- **Verifikation:** Syntaxprüfung erfolgreich. Isolierte NPZ-Fixtures für
  gültiges Medium/Supernova-Ergebnis, nichtpositiven Mediumdruck,
  nichtpositiven Supernovadruck und `valid=false` bestanden. Ein Dry-Run mit
  temporärem Ausgabeordner gab Phase 1 und Phase 2 seriell aus. Es wurden keine
  Simulationen gestartet.

## 2026-11-09 – Startparameter für Energie- und Dichtesweeps

- **Ziel:** Beim Start des seriellen Datensatz-Runners Energie- und
  Wasserstoffdichtewerte als Sweep angeben können.
- **Eingaben:** Vorgesehen sind Supernovaenergien `0.5, 1, 2 × 10^51 erg`
  sowie `n_H=0.1...100 cm^-3` mit Schrittweite `5 cm^-3`.
- **Änderung:** `run_training_dataset.py` akzeptiert nun
  `--sweep-energy-e51` und `--sweep-nh-range START STOP STEP`. Der Endwert
  wird aufgenommen, auch wenn dafür der letzte Schritt kürzer ausfällt.
  Vorhandene Medium- und Supernova-NPZ-Dateien werden vor einem echten Lauf
  erkannt und nicht überschrieben.
- **Sweepgröße und Dichtefolge:** Der vorgeschlagene Dichtesweep ist
  `0.1, 5.1, 10.1, ..., 95.1, 100 cm^-3`; mit drei Energien ergeben sich
  63 serielle Experimente. Nach aktuellem Runnerdesign wird für jedes
  Energie-Dichte-Paar ein eigenes Medium gerechnet, auch wenn bei gleicher
  Dichte dieselben Mediumparameter verwendet werden.
- **Dokumentation:** Ein Startbeispiel mit `--dry-run` wurde in
  `Praktikum_Datenzubereitung/README.md` ergänzt.
- **Machzahl offen:** `anfangsmedium.py` nimmt eine Forcing-Amplitude an,
  keine direkt einstellbare Ziel-Machzahl. Die Forcing-Amplitude ist nicht
  ohne Kalibrierung mit einer erreichten Machzahl gleichzusetzen. Für die
  geplanten Werte `0.5...1.0` muss daher zunächst festgelegt werden, ob der
  bereits geplottete Kennwert `<|v|>/<c_s>` bei `t=5` angesteuert werden soll
  oder eine andere Machstatistik. Bis dahin wurde keine Machzahl als
  Simulationsparameter implementiert.
- **Prüfungen/Läufe:** Keine GPU-Simulation gestartet. Ein Dry-Run und
  Syntax-/Funktionstests wurden in diesem Arbeitsschritt noch nicht
  ausgeführt.

## 2026-11-10 – Machzahl-Kalibrierung vorbereitet

- **Ziel:** Den Zusammenhang zwischen OU-Forcing-Amplitude, mittlerer
  Wasserstoffdichte und erreichter Machzahl bestimmen, bevor die Zielwerte
  `0.5...1.0` in den Datensatz-Sweep aufgenommen werden.
- **Vorhandene Daten CPU-seitig ausgewertet:** Bei `128^3`, Seed `42`,
  `A=9`, `n_H=1 cm^-3`, `CFL=0.1` und Schure-2009-CIE-Cooling ergab der
  finale Zustand im vorhandenen PP-WENO-Medium ohne allgemeinen
  REDISTRIBUTE-Schutz den bestehenden Kennwert
  `<|v|>/<c_s>=1.0535`. Der Mittelwert der lokalen Machzahlen war `1.0773`,
  und `51.8 %` der Zellen hatten lokal `M>1`.
- **Numerik beeinflusst den Messwert:** Zwei weitere vorhandene Dateien mit
  gleicher Auflösung, Seed, Amplitude, Referenzdichte, CFL und Cooling, aber
  anderer Schutz-/Solverkonfiguration, ergaben für denselben Kennwert `0.7936`
  beziehungsweise `0.7736`. Die finalen Dichte-, Druck- und
  Geschwindigkeitsfelder hatten in diesen Dateien jeweils `2,097,152` von
  `2,097,152` Zellen endlich und positiv. Die älteren Dateien besitzen kein
  explizites `valid`-Metadatenfeld; die Endzustandsprüfung allein beweist
  keine Positivität während aller Zwischenstufen. Kalibrierungen müssen daher
  Solver und Schutzkonfiguration festhalten und konstant lassen.
- **Vorbereitete Auswertung:** Neu angelegt wurde
  `Praktikum_Datenzubereitung/calibrate_mach_forcing.py`. Es startet bei
  manueller Ausführung ausschließlich Mediumläufe mit den Defaults aus der
  Trainingsdaten-Konfiguration, misst den finalen Kennwert
  `<|v|>/<c_s>` und protokolliert zusätzlich mittlere lokale Machzahl sowie
  den Zellanteil mit `M>1`. Ergebnisse und Validitätsstatus werden in CSV und
  JSON-Manifest gespeichert. Ein Dry-Run ist verfügbar; vorhandene Dateien
  werden nicht überschrieben.
- **Pilotpunkte:** Als grober Start sind Amplituden `3, 6, 9` und Dichten
  `0.1, 1, 100 cm^-3` vorgesehen (neun serielle Mediumläufe). Das ist eine
  erste Prüfung der Dichteabhängigkeit, keine vollständige Kalibrierung aller
  21 späteren Dichtewerte. Diese Pilotwerte sind Versuchsplanung, keine
  bestätigte Mach-Amplituden-Zuordnung.
- **Änderte Dateien:** `calibrate_mach_forcing.py`,
  `Praktikum_Datenzubereitung/README.md` und dieses Arbeitsprotokoll. Die
  uncommitteten Änderungen am seriellen Datensatz-Runner aus dem Eintrag vom
  9. November blieben erhalten.
- **Läufe/Prüfungen:** Vorhandene NPZ-Endzustände wurden mit Python/NumPy
  CPU-seitig gelesen; es wurde keine Simulation gestartet. Für die neue
  Kalibrierungsdatei wurden in diesem Schritt keine Tests oder Dry-Runs
  ausgeführt. Keine GPU wurde vom Nutzer für einen neuen Lauf benannt.
- **Nächster Schritt:** Nutzer wählt eine freie GPU und startet den
  dokumentierten Pilotlauf manuell. Danach werden die erreichten Kennwerte
  geprüft und entschieden, welche Amplituden für die Dichten zwischen den
  Pilotpunkten nachgemessen werden müssen.

## 2026-11-10 – GPU-Warteschlange mit autocvd ergänzt

- **Nutzeranforderung:** Der Machzahl-Pilot soll beim Start selbst auf eine
  verfügbare GPU warten und dann automatisch anlaufen, da die geeigneten GPUs
  aktuell belegt sind.
- **Implementierung:** `calibrate_mach_forcing.py` ruft vor dem ersten
  Medium-Unterprozess `autocvd(num_gpus=1)` auf. Die Auswahl wird im
  Elternprozess gesetzt und von allen seriellen Mediumläufen übernommen.
  Standardmäßig wird unbegrenzt gewartet und alle 30 Sekunden neu geprüft;
  optional sind Wartezeit und Prüfintervall über CLI-Optionen einstellbar.
  `--dry-run` wartet nicht und ruft `autocvd` nicht auf.
- **Verfügbarkeitsprüfung:** Die installierte `autocvd==0.2.1`-Implementierung
  nutzt `nvidia-smi` und betrachtet eine GPU als frei, wenn kein Compute-
  Prozess gelistet ist. Das ist keine Scheduler-Reservierung; konkurrierende
  auto-Auswahlen können theoretisch dieselbe GPU wählen.
- **Environment:** `autocvd==0.2.1` ist im Environment
  `/export/home/bgschwen/micromamba/envs/pde` installiert und wurde in
  `Praktikum_Datenzubereitung/requirements_pde_gpu.txt` ergänzt.
- **Geänderte Dateien:** `calibrate_mach_forcing.py`,
  `Praktikum_Datenzubereitung/README.md`,
  `Praktikum_Datenzubereitung/requirements_pde_gpu.txt` und dieses Protokoll.
- **Läufe/Prüfung:** Es wurde keine GPU-Auswahl aufgerufen, keine GPU-Simulation
  gestartet und kein Funktionstest ausgeführt. Die Paketverfügbarkeit wurde
  nur über Python-Metadaten geprüft; damit wurde weder JAX importiert noch eine
  GPU belegt.
- **Nächster Schritt:** Nutzer kann den dokumentierten Befehl starten. Wenn
  keine GPU frei ist, zeigt `autocvd` den Wartezustand und beginnt nach
  erfolgreicher Auswahl mit den neun seriellen Mediumläufen.

## 2026-11-11 – Mach-Kalibrierung ausgewertet und Snapshot-Wiederholung vorbereitet

- **Abschluss des ersten Kalibrierungslaufs:** Der am 10. November gestartete
  Lauf wurde auf GPU 5 mit Exit-Code 0 abgeschlossen. Alle neun Kombinationen
  aus `n_H = 0.1, 1, 100 cm^-3` und Forcing-Amplituden `3, 6, 9` erreichten
  `t=5`; je Lauf waren `2,097,152/2,097,152` Zellen numerisch gültig.
- **Charakteristischer Mach-Kennwert** `<|v|>/<c_s>` (Spalten: Amplitude
  `3, 6, 9`): `n_H=0.1`: `0.589, 0.858, 1.062`; `n_H=1`:
  `0.574, 0.855, 1.041`; `n_H=100`: `0.295, 0.271, 0.252`. Bei
  `n_H=100` stieg die mittlere Geschwindigkeit mit der Amplitude, aber die
  mittlere Schallgeschwindigkeit stieg stärker. Diese Ergebnisse sind
  Endzustandsmessungen, keine zeitlichen Velocity-Verläufe.
- **Ausgangslage für Plots:** Die neun Kalibrierungs-NPZ-Dateien enthalten
  `primitive_state` und Zeitpunkte, aber keine Snapshot-Felder (`states`);
  `snapshots_saved=false`. Damit ist `plot_mean_velocity.py` auf ihnen nicht
  für den Zeitverlauf verwendbar.
- **Änderung für Wiederholung:** `calibrate_mach_forcing.py` setzt nun
  `save_snapshots=true` und erzeugt nach jedem gültigen Lauf mit
  `plot_mean_velocity.py` einen PNG-Zeitplot und eine CSV-Zeitreihe. Läufe
  ohne gespeicherte Zustände werden nicht als vollständige Plot-Kalibrierung
  akzeptiert. Die gemeinsame Machzahl-CSV und das JSON-Manifest bleiben
  erhalten.
- **Geplanter neuer Satz:** Forcing-Amplituden `3, 9, 15`, mittlere
  Wasserstoffdichten `0.1, 1, 10, 100 cm^-3`, zwölf serielle Mediumläufe.
  Ausgabeziel: `Praktikum_Datenzubereitung/mach_calibration_snapshots`; so
  bleiben die ersten Ergebnisse unberührt. Bei `128^3` und 32 Snapshots
  benötigen die NPZ-Zustände voraussichtlich ungefähr 1.2 GB pro Lauf, also
  zusammen etwa 14 GB.
- **Geänderte Dateien:** `Praktikum_Datenzubereitung/calibrate_mach_forcing.py`,
  `Praktikum_Datenzubereitung/README.md` und dieses Protokoll.
- **Laufstatus/Prüfungen:** Für die zwölf neuen Läufe wurde keine GPU
  ausgewählt und keine Simulation gestartet. Es wurden keine Tests oder
  Dry-Runs ausgeführt. Vor dem manuellen Start muss der Nutzer die freie GPU
  bestätigen; die Snapshots können insgesamt etwa 14 GB Speicher belegen.

## 2026-11-11 – Plot-Ausgabe der Snapshot-Wiederholung angepasst

- **Nutzerpräzisierung:** Während der zwölf Läufe sollen Daten gesichert
  werden, damit Velocity-Zeitplots oder Medium-GIFs später gezielt und
  manuell erstellt werden können. Es sollen keine PNG-Plots automatisch beim
  Simulationslauf entstehen.
- **Änderung:** `calibrate_mach_forcing.py` speichert weiterhin die 32
  Zustands-Snapshots im NPZ und schreibt pro gültigem Lauf eine CSV mit `time`,
  `mean_speed`, `mean_sound_speed` und `speed_to_sound_ratio`. Die automatische
  PNG-Erstellung wurde entfernt. `plot_anfangsmedium.py` liest die NPZ-Snapshots;
  `plot_mean_velocity.py` kann später manuell den Velocity-Zeitplot erzeugen.
  Der manuelle Plotlauf wählt einen nummerierten Dateinamen, falls die
  zugehörige CSV bereits existiert, und überschreibt die gespeicherte CSV nicht.
- **Dokumentation:** README entsprechend präzisiert; das vorherige Protokoll
  bleibt chronologisch erhalten und dieser Eintrag hält die Korrektur fest.
- **Geänderte Dateien:** `calibrate_mach_forcing.py`,
  `plot_mean_velocity.py`, `Praktikum_Datenzubereitung/README.md` und dieses
  Protokoll.
- **Prüfungen/Läufe:** Keine GPU-Simulation, kein Dry-Run und keine Tests
  ausgeführt. Die Änderung wurde anhand der beiden Plot-Skripte und des
  Kalibrierungsrunners nachvollzogen.

## 2026-11-11 – NPZ als einzige Plot-Datenquelle bestätigt

- **Klärung:** `plot_anfangsmedium.py` benötigt die räumlichen Snapshot-Felder
  aus der NPZ-Datei. `plot_mean_velocity.py` liest dieselben Snapshots und
  berechnet daraus den Zeitverlauf; beim manuellen Plotaufruf kann es die
  Velocity-Zeitreihen-CSV erzeugen. Einzelne Velocity-CSV-Dateien während der
  Kalibrierung sind daher für die späteren Plots nicht erforderlich.
- **Änderung:** Die automatische Erzeugung von per-run Velocity-CSV-Dateien
  wurde aus `calibrate_mach_forcing.py` entfernt. Die NPZ-Snapshots bleiben
  erhalten; die gemeinsame `mach_calibration.csv` mit den finalen
  Machzahlmessungen wird weiter geschrieben.
- **Geänderte Dateien:** `calibrate_mach_forcing.py`,
  `Praktikum_Datenzubereitung/README.md` und dieses Protokoll.
- **Prüfungen/Läufe:** Kein GPU-Lauf, kein Dry-Run und keine Tests ausgeführt.

## 2026-11-11 – Ursache des Abbruchs auf compgpu14 geklärt

- **Nutzerbestätigung:** `compgpu14` ist bis zum 16.11. für eine
  andere Gruppe reserviert. Der Nutzer wurde vom System entfernt; dadurch
  erhielt der Prozess das Interrupt-Signal und endete mit Exit-Code 130.
- **Korrigierte Einordnung:** Der Abbruch war eine Folge der GPU-/Host-
  Reservierung, kein numerischer oder CUDA-Fehler der Simulation und kein
  absichtlicher manueller Abbruch. Die frühere Ursache war anhand des Logs
  zunächst nicht feststellbar.
- **Nächster Schritt:** Den Kalibrierungslauf nach Ende der Reservierung auf
  einem freigegebenen Host oder einer anderen autorisierten GPU mit einem
  neuen Ausgabeordner erneut starten. Keine Wiederholung wurde gestartet.

## 2026-11-11 – Neustart auf compgpu13 durch vorhandene Ausgaben blockiert

- **Versuch:** Der Nutzer startete den 12er-Runner erneut auf `compgpu13` mit
  demselben Zielordner `mach_calibration_snapshots`.
- **Ergebnis:** Ein Startversuch traf auf eine bereits vorhandene
  `medium_nh0p1_amp3.npz`; der folgende Versuch wurde wegen des bereits
  vorhandenen Kalibrierungsmanifests abgewiesen. Der Schutz vor Überschreiben
  hat den Neustart verhindert. Bei der anschließenden Prüfung lagen im Ordner
  das Manifest und das Teil-Log, aber keine NPZ-Datei; das Manifest enthält
  noch den alten Status `running` von compgpu14.
- **Loghinweis:** Die erneute Verwendung desselben `tee`-Zielnamens hat die
  zentrale Datei `mach_calibration_snapshots.log` durch die kurze
  Fehlermeldung ersetzt. Das ausführlichere Teil-Log
  `medium_nh0p1_amp3.log` im Ausgabeverzeichnis ist erhalten.
- **Nächster Schritt:** Für einen erneuten Versuch einen neuen Ausgabeordner
  und einen eigenen zentralen Lognamen verwenden. Keine Dateien wurden von
  Codex gelöscht oder überschrieben; kein neuer Mediumlauf wurde gestartet.

## 2026-11-11 – Snapshot-Kalibrierung auf compgpu13: VRAM-Erschöpfung

- **Befund zum Ausgabeordner:** `mach_calibration_snapshots_compgpu13_retry1`
  enthielt bereits ein Manifest mit Startzeit `2026-11-11T10:56:29Z` und
  GPU-Auswahl `[0]`. Deshalb wurde der danach erneut eingegebene Startbefehl
  korrekt wegen vorhandener Manifest-/CSV-Ausgaben beziehungsweise NPZ-Pfaden
  abgewiesen.
- **Laufstatus im Manifest:** Bei der Prüfung waren `nh0p1_amp3` und
  `nh0p1_amp9` als `simulation_failed`, Exit-Code 1, vermerkt; `nh0p1_amp15`
  stand noch als `running`. In den Logs zu den drei Kombinationen stehen
  CUDA-`RESOURCE_EXHAUSTED`-/Out-of-memory-Meldungen. JAX konnte unter anderem
  eine weitere Allokation von etwa `1.09 GiB` nicht reservieren.
- **GPU-Kontext:** Das Manifest dokumentiert GPU 0. Bei einer späteren Abfrage
  belegte ein anderer Compute-Prozess den Großteil des GPU-Speichers. Das
  stützt Speicherkonkurrenz als wahrscheinlichen Faktor, beweist aber nicht,
  wann genau der zweite Prozess hinzugekommen ist.
- **Ergebnis:** Für die ersten Kombinationen wurden keine gültigen
  Snapshot-NPZ-Dateien erzeugt. Die letzte Manifest-Angabe `running` ist
  möglicherweise veraltet; der Lauf wurde nicht als vollständig bestätigt.
- **Nächster Schritt:** Nicht denselben Ausgabeordner wiederverwenden. Vor
  einem weiteren Lauf muss eine tatsächlich ausreichend freie GPU verfügbar
  sein; anschließend einen neuen Ausgabeordner und Lognamen wählen. Codex
  startete keinen weiteren Lauf und löschte keine vorhandenen Diagnose-Logs.

## 2026-11-11 – Kalibrierung auf compgpu13 erneut in Warteschlange gestellt

- **Nutzerauftrag:** Den 12er-Snapshotlauf mit Forcing-Amplituden `3, 9, 15`
  und `n_H = 0.1, 1, 10, 100 cm^-3` in der Zellij-Session `gpu13` erneut
  starten und mit `autocvd` auf eine freie GPU warten.
- **Ausgabeziel:** Neuer Ordner
  `Praktikum_Datenzubereitung/mach_calibration_snapshots_compgpu13_retry2`
  und separater Logname `mach_calibration_snapshots_compgpu13_retry2.log`;
  frühere Diagnoseausgaben bleiben erhalten.
- **Status bei Einreihung:** Zellij-Pane
  `mach-calibration-autocvd-retry2` ist aktiv. `autocvd` meldete
  `0/1 GPU verfügbar`; bis zu diesem Zeitpunkt war noch keine GPU ausgewählt
  und keine Mediumsimulation gestartet. GPUs sind auf `compgpu13` aktuell
  belegt. Der Runner wartet mit 30-Sekunden-Abfragen weiter.
- **GPU-Freigabe:** Nutzer hat den Start ausdrücklich angefordert; ausgewählte
  physische GPU und Laufzeit sind noch offen, bis `autocvd` eine Karte findet.

## 2026-11-11 – Retry-2-Lauf auf GPU 6 endete vor dem ersten Snapshot

- **Fortschritt:** Das Manifest bestätigt GPU 6. Der erste Mediumlauf
  `n_H=0.1 cm^-3`, Amplitude `3` wurde in Zellij bis etwa `72.4 %`
  fortgeschrieben.
- **Aktueller Zustand:** Bei der Prüfung war kein Projektprozess mehr in der
  GPU-Prozessliste sichtbar. Der Zellij-Pane stand nach einem erneuten
  Startversuch wegen des vorhandenen Manifests an der Shell. Im Ausgabeordner
  liegt kein NPZ-Snapshot; das Manifest hat daher noch veraltet den Status
  `running`.
- **Fehlerursache:** Das erhaltene Medium-Log endet bei `72.4 %` ohne
  Traceback. Die zentrale Retry-2-Logdatei wurde beim erneuten Aufruf mit
  `tee` durch die `FileExistsError`-Meldung ersetzt. Der Grund, weshalb der
  ursprüngliche Integrationsprozess stoppte, ist deshalb nicht mehr aus den
  vorhandenen Logs bestimmbar. Während des Laufs war GPU 6 mit weiteren
  Prozessen geteilt; ein Zusammenhang ist möglich, aber nicht belegt.
- **Nächster Schritt:** Ausgabeordner `mach_calibration_snapshots_compgpu13_retry2`
  nicht erneut verwenden. Vor einem weiteren Lauf neue GPU-Verfügbarkeit
  sicherstellen und einen frischen Ausgabeordner sowie Lognamen verwenden.

## 2026-11-11 – Verschachtelte Kalibrierungsausgaben aus Git-Status ausnehmen

- **Befund:** Nach dem Code-Commit zeigte Git noch 30 ungetrackte Einträge.
  Sie lagen ausschließlich in den erzeugten `mach_calibration*`-
  Ergebnisordnern (NPZ-Snapshots, Logs, Manifest- und CSV-Dateien). Die
  vorhandenen `.gitignore`-Muster trafen nur Dateien direkt unter
  `Praktikum_Datenzubereitung`, nicht Dateien in diesen Unterordnern.
- **Änderung:** Eine gezielte `.gitignore`-Regel nimmt die
  `Praktikum_Datenzubereitung/mach_calibration*/`-Ergebnisverzeichnisse aus
  Git aus. Die lokalen Ergebnisse werden nicht gelöscht; Quellcode wie
  `calibrate_mach_forcing.py` bleibt weiterhin versionierbar.
- **Lauf:** Retry-3 in Zellij `gpu13` blieb unberührt und läuft separat weiter.

## 2026-11-11 – CSV des Mediumzustands vor der Supernova exportiert

- **Ziel:** Für die Darstellung des Zustands unmittelbar vor dem Einsetzen der Supernova wurde aus dem turbulenten Medium die zentrale z-Schnittfläche des letzten Snapshots exportiert.
- **Quelle:** `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_warmism100pc_schure2009_ppweno_gpu5.npz`; letzter gespeicherter Zeitpunkt `t=5.0`, 128³ Zellen, Seed 42.
- **Ausgabe:** `Praktikum_Datenzubereitung/turbulent_medium_128cells_t5_schure2009_ppweno_gpu5_z64.csv`, 16.384 Zellen in `z_index=64`. Spalten: Zellmittelpunktkoordinaten `x_code,y_code` sowie `rho_code,vx_code,vy_code,vz_code,p_code`. Werte sind in den dimensionslosen Codeeinheiten der NPZ-Datei.
- **Hinweis:** Das GIF wird aus NPZ-Dateien erzeugt; diese CSV ist ein zusätzlicher Export der Medium-Schnittfläche.

## 2026-11-12 – Velocity-Zeitplots der gültigen Retry-3-Läufe erzeugt

- **Ziel:** Die zeitliche Entwicklung von typischer Geschwindigkeit,
  Schallgeschwindigkeit und dem Quotienten `<|v|>/<c_s>` für alle gültigen
  Läufe der Machzahl-Kalibrierung vergleichen.
- **Datensatz:** `mach_calibration_snapshots_compgpu13_retry3`; verwendet
  wurden die zehn Experimente mit Status `complete` aus dem Manifest. Die
  Läufe `nh0p1_amp15` und `nh100_amp15` mit Status `invalid` wurden ausgelassen.
- **Auswertung:** `plot_mean_velocity.py` las die vorhandenen NPZ-Snapshots
  CPU-only und erzeugte pro gültigem Lauf eine PNG-Grafik und eine CSV-Datei
  im selben Ergebnisordner. Dateinamen folgen
  `mean_velocity_<run_id>.png` beziehungsweise `.csv`.
- **Interpretationshinweis:** Der Plotter schließt pro Snapshot nicht-endliche
  Zellen sowie Zellen mit nichtpositiver Dichte oder Druck aus den Mittelwerten
  aus. Kurven sind damit Mittelwerte über jeweils gültige Zellen.
- **Prüfung:** Alle zehn Plotaufrufe endeten erfolgreich; keine Simulation,
  GPU-Auswertung oder Quellcodeänderung wurde vorgenommen.

## 2026-11-12 – Velocity-Zeitplots der zwei ungültigen Retry-3-Läufe ergänzt

- **Ziel:** Die Zeitverläufe der beiden im Manifest als `invalid` markierten
  Läufe ebenfalls sichtbar machen.
- **Datensätze:** `medium_nh0p1_amp15.npz` und
  `medium_nh100_amp15.npz` aus
  `mach_calibration_snapshots_compgpu13_retry3`.
- **Auswertung:** `plot_mean_velocity.py` konnte beide vorhandenen Snapshot-
  Dateien CPU-only verarbeiten. Für jeden Lauf wurden PNG und CSV erzeugt und
  im VS-Code-Fenster des Projekts geöffnet.
- **Einschränkung:** Der Plotter maskiert pro Snapshot Zellen mit nicht-endlicher
  oder nichtpositiver Dichte beziehungsweise Druck. Die Plots visualisieren
  daher Mittelwerte der jeweils verbleibenden gültigen Zellen; sie heben den
  Status `invalid` der Läufe nicht auf.
- **Prüfung:** Beide Plotaufrufe endeten erfolgreich. Keine Simulation,
  GPU-Auswertung oder Quellcodeänderung wurde vorgenommen.

## 2026-11-12 – Auffällige Velocity-Zeitkurven nachgeprüft

- **Datengrundlage:** CSV-Zeitreihen, gespeicherte interne/kinetische Energie
  und vollständige Zustands-Snapshots der Läufe `nh10_amp3`, `nh100_amp15`
  und `nh0p1_amp15`; CPU-only-Auswertung.
- **`nh10_amp3`:** In keinem gespeicherten Snapshot wurden Zellen durch die
  Positivitätsmaske des Plotters ausgeschlossen. Zwischen `t=3.750` und
  `t=3.906` fällt die mittlere Schallgeschwindigkeit von `2.298` auf `2.062`
  und die interne Energie von `4.752` auf `3.901`; die kinetische Energie
  steigt nur von `0.336` auf `0.360`. Das weist auf einen starken Abbau
  thermischer Energie in diesem Intervall hin. Aktives explizites
  Schure-CIE-Cooling ist eine plausible Erklärung; die genaue Ursache ist
  ohne Teilschritt-Diagnostik nicht belegt.
- **`nh100_amp15`:** Bis `t=4.688` wurden keine Zellen ausgeblendet. Im
  Snapshot `t=5` sind `81.916/2.097.152` Zellen (rund `3,9 %`) nicht positiv
  beziehungsweise ungültig. Gleichzeitig fällt die mittlere
  Schallgeschwindigkeit von `7.068` auf `3.215` und die interne Energie von
  `44.618` auf `9.512`. Der letzte Plotabschnitt ist daher wegen Cooling und
  des bereits ungültigen Endzustands nicht als belastbarer physikalischer
  Verlauf zu interpretieren; die Zellmaske beeinflusst zusätzlich den
  dargestellten Mittelwert.
- **`nh0p1_amp15`:** Im finalen Zustand ist eine Zelle mit negativem Druck;
  das beeinflusst den über rund 2,1 Millionen Zellen gebildeten Mittelwert
  kaum, hebt den Status `invalid` aber nicht auf.
- **Einschränkung:** Snapshotabstände betragen ungefähr `0.156` Codezeiteinheiten
  und zeigen nicht, in welchem Integrations- oder Cooling-Teilschritt die
  Änderung einsetzt. Keine Simulation gestartet und kein Code geändert.

## 2026-11-13 – Velocity-Zeitplots des Machzahl-Sweeps

- **Vorhandene Plots:** Die zwölf Einzelgrafiken `mean_velocity_nh*_amp*.png` lagen bereits im Ordner `Praktikum_Datenzubereitung/mach_calibration_snapshots_compgpu13_retry3`; sie wurden auf Nutzerhinweis wiedergefunden.
- **Zusätzliche Ausgabe:** Bei der Suche wurden irrtümlich zwölf weitere Einzelplots samt Statistik-CSV unter `velocity_plots_20261113/` erzeugt; außerdem eine 4x3-Übersicht `velocity_overview_12runs.png`. Keine Simulation und keine GPU verwendet.
- **Gültigkeit:** Die beiden ungültigen Fälle (`n_H=0.1` und `100 cm^-3`, jeweils Forcing 15) sind in der Übersicht markiert. Die Plotroutine maskiert Zellen mit nichtpositiver Dichte oder nichtpositivem Druck; diese Kurven sind daher nur diagnostisch und stellen keine gültigen Resultate dar.

## 2026-11-16 – Ausgabeumfang für Supernova-Vergleich und Trainingsdaten festgelegt

- **Nächster Vergleich:** Die zehn als gültig markierten turbulenten Medien des Machzahl-Sweeps sollen jeweils als Anfangszustand für eine Supernova-Simulation dienen. Für diese Vergleichsläufe genügen die zentralen 2D-z-Schnitte als Plot-Ausgabe; die numerische Integration bleibt vollständig 3D.
- **Trainingsdaten:** Für spätere Trainingsdatensätze müssen vollständige 3D-Endzustände gespeichert werden. `supernovae_turbolenz.py` speichert derzeit standardmäßig nur zentrale 2D-Schnitte; vor der Trainingsdatenerzeugung ist daher die Ausgabe zu erweitern.
- **Laufparameter als Arbeitsannahme:** Vorgesehene Werte aus `training_dataset_config.example.json`: `E_SN=10^51 erg`, `duration=0.1`, 120 Snapshots, Explosionsradius `0.03`, `CFL=0.1`, PP-WENO mit REDISTRIBUTE/vacuum_rest und implizites Schure-CIE-Cooling. GPU-Freigabe und Start stehen noch aus.

## 2026-11-16 – Zehn Supernova-Läufe auf gültigen Kalibrierungsmedien gestartet

- **Ziel:** Die zehn im Kalibrierungsmanifest als `complete` markierten turbulenten Medien nacheinander als Anfangszustände für Phase 2 verwenden; die zwei als `invalid` markierten Medien werden ausgeschlossen.
- **Runner:** Neu erstellt `Praktikum_Datenzubereitung/run_supernovae_on_calibration_media.py`. Er validiert die zehn Eingaben, lädt die `supernova_defaults` aus `training_dataset_config.example.json`, wählt per `autocvd` genau eine freie GPU und protokolliert jeden Lauf mit Status und Validierung in einem Batch-Manifest.
- **Konfiguration:** `duration=0.1`, `120` Snapshots, `E_SN=10^51 erg`, Radius `0.03`, `smoothing_cells=2`, `CFL=0.1`, PP-WENO plus REDISTRIBUTE/vacuum_rest, implizites Schure-2009-CIE-Cooling und `save_invalid=true`. Phase 1 der Medien hatte explizites Cooling.
- **Ausgabe:** `Praktikum_Datenzubereitung/mach_calibration_snapshots_compgpu13_retry3/supernova_phase2_10valid/`; pro Lauf zentrale z-Schnittdaten, nicht vollständige 3D-Endzustände. Batch-Log: `supernova_phase2_10valid_autocvd.log`.
- **GPU-Freigabe und Start:** Nutzer wies an, autocvd zur automatischen Auswahl einer freien GPU einzusetzen. `autocvd` wählte GPU 4. Der serielle Lauf `nh0p1_amp3` wurde am 2026-11-16 gestartet; das Log bestätigte GPU-Backend und Start der vollständigen 3D-Integration.
- **Prüfung:** CPU-only-Dry-Run fand alle zehn gültigen NPZ-Medien und gab zehn eindeutige Befehle aus. Kein Überschreiben vorhandener Ergebnisse; keine Test-Suite ausgeführt.

## 2026-11-18 – Abschlussstand des Supernova-Vergleichs aus dem Manifest

- Das gespeicherte `supernova_batch_manifest.json` im Ordner `mach_calibration_snapshots_compgpu13_retry3/supernova_phase2_10valid/` weist für alle zehn Läufe einen Endstatus aus. Die Serie endete am 17. November.
- Sechs Fälle haben den Status `complete`. Vier sind `invalid`: nh0p1_amp3, nh0p1_amp9, nh1_amp9 und nh1_amp15. Die Zuordnung basiert auf der dokumentierten Validierung der Phase-2-Ausgaben. Die Ursache der numerischen Fehler bleibt offen.
- Die gespeicherten zentralen z-Schnitte dienen dem Vergleich. Für die geplanten 3D-Trainingspaare fehlt die Ausgabe vollständiger 3D-Endzustände. Für diese Bestandsaufnahme wurden das Manifest und die Dokumentation gelesen, keine Simulation und keine erneute numerische Validierung ausgeführt.

## 2026-11-18 – Wiederholte Verbindungsabbrüche bei VS Code untersucht

- Die persönlichen VS-Code-Serverprotokolle melden um 11:30, 11:47, 12:16, 16:04 und 16:18 Uhr den Verlust der Clientverbindung. Daneben sind reguläre Sitzungsenden verzeichnet. Die Zuordnung zu den vom Nutzer bemerkten Abbrüchen bleibt offen.
- Der VS-Code-Server registrierte um 16:18:17 einen Verbindungsverlust und nahm um 16:18:33 eine neue Verbindung an. Die fünfminütige Aufräumfrist für die alte Sitzung lief um 16:23:33 ab. Zu diesem Zeitpunkt erschien auch die Meldung `Unexpected SIGPIPE`.
- Der untersuchte Host `compgpu14` lief seit dem 10. November. Laut atop waren zwischen 16:10 und 16:20 im Mittel rund 97 % der CPU-Kapazität frei. Bei der Messung um 16:20 waren rund zwei Drittel des Arbeitsspeichers frei.
- Die Serverprotokolle lassen die Ursache des ersten Verbindungsverlusts offen. Das SSH-Systemprotokoll ist mit dem Projektkonto nicht lesbar. Für die Zuordnung fehlt die lokale Remote-SSH-Ausgabe zum selben Zeitpunkt.

## 2026-11-18 – Wiederverbindung mit dem Protokoll des Macs abgeglichen

- Laut lokalem Remote-SSH-Protokoll begann um 16:18:29 ein neuer SSH-Verbindungsaufbau, rund elf Sekunden nach dem vom Server erfassten Abbruch. Die Passwortanmeldung gelang um 16:18:32. Um 16:18:33 stand der Tunnel, und VS Code fand den laufenden Serverprozess.
- Der Ausschnitt erklärt die erneute Passwortabfrage. Er enthält keine Meldung der vorherigen Sitzung zum Zeitpunkt der Trennung. Der ursprüngliche Auslöser bleibt offen.

## 2026-11-19 - Machzahl-Sweep korrigiert und Fortsetzung gestartet

- **Ziel und feste Konfiguration:** Kalibrierung der Machzahl fuer TurbGen-Medien mit solenoidalem Forcing. Geplant sind 20 Kombinationen aus physikalischer Wasserstoffzahldichte `n_H = 0.1, 1, 10, 100 cm^-3` und `driving_velocity = 1, 1.5, 2, 2.5, 3`. Gemeinsam: 128^3 Zellen, Boxgroesse 1, `t_end=2`, 33 Snapshots, `gamma=5/3`, Seed 42, FD-Riemann, implizites Schure-2009-CIE-Cooling, `CFL=1`.
- **Gewuenschte Messgroessen:** Machzahl am letzten gespeicherten Zeitpunkt sowie zeitlicher Mittelwert zwischen `t=1.5` und `t=2` der raeumlich gemittelten lokalen Machzahl. Die Resultate sollen als CSV-Tabelle neben NPZ-Ausgaben und einem Batch-Manifest landen.
- **Erster Versuch und Ursache des Abbruchs:** `nh0p1_dv1` hatte die Integration bis `t=2` beendet und eine NPZ-Datei geschrieben. Die Auswertung brach ab, weil sie `primitive_state` als Zeitreihe behandelte. Im Dateiformat ist `primitive_state` nur der Endzustand mit Form `(5,128,128,128)`; alle gespeicherten Zeitpunkte liegen in `states` mit Form `(33,5,128,128,128)`, die Zeiten in `time_points` mit Form `(33,)`. Die Simulation selbst war nicht der Ausloeser.
- **Korrektur und Wiederaufnahme:** Der korrigierte Fortsetzungslauf liest die Snapshots aus `states`, berechnet daraus die Mach-Statistik und soll den bereits geschriebenen Fall `nh0p1_dv1` wiederverwenden. Die uebrigen Faelle werden fortgesetzt; Manifest und CSV werden laufweise aktualisiert.
- **Aktueller Status:** Der Sweep-Fortsetzungslauf laeuft in Zellij `gpu14`, Pane `terminal_75`, wartet aber bei `autocvd` auf eine freie GPU (`0/1 GPU(s) available`). Eine GPU-Ausfuehrung des korrigierten Sweeps ist noch nicht bestaetigt. Bislang vorhanden sind NPZ und Log fuer `nh0p1_dv1` sowie das Batch-Manifest; Mach-Auswertung/CSV sind noch nicht fertig.

## 2026-11-19 - Supernovae-Kontrolllauf mit einheitlichem Positivitaetsschutz angefordert

- Im Vergleichsordner `fd_riemann_forcing_comparison_batch2/supernova_nh100_protection_cfl_compare_20261119/` liegen zwei beendete, als gueltig gepruefte Simulationen (Metadaten gueltig, endliche Werte, positive Dichte und positiver Druck, monotone Zeiten): CFL 1 mit zusaetzlich gesetztem harten Positivitaets-Floor und Step-Retry sowie CFL 0.1 ohne diese zusaetzlichen Optionen. Beide nutzen FD-Riemann und implizites Schure-CIE-Cooling.
- Auf Nutzerwunsch wird CFL 1 mit denselben Standardoptionen wie bei den anderen Laeufen erneut gerechnet. `PositivityConfig()` bedeutet hier keine zusaetzlichen per-step Floor-/Retry-Optionen; die solverseitige Positivitaetsbehandlung von FD-Riemann bleibt aktiv. Der bisherige CFL-1-Lauf mit Zusatzoptionen bleibt als separater Vergleich erhalten.
- **Aktueller Status:** Der korrigierte CFL-1-Lauf wartet in Zellij `gpu14`, Pane `terminal_73`, bei `autocvd` auf eine freie GPU (`0/1 GPU(s) available`). Start und Abschluss sind noch nicht bestaetigt.

## 2026-11-19 - Stand der Supernova-Animationen

- Fuenf GIFs der gueltigen Supernova-Laeufe liegen unter `Praktikum_Datenzubereitung/supernova_5valid_gifs_fdriemann_implicit_cfl1/`: `nh0p1_amp3`, `nh0p1_amp9`, `nh1_amp9`, `nh1_amp15` und `new_nh0p1_legacy_ou`.
- GIFs der beiden NH100-Vergleichslaeufe liegen unter `fd_riemann_forcing_comparison_batch2/supernova_nh100_protection_cfl_compare_20261119/`. Die bisher erzeugten Animationen zeigen separat Dichte; sie wurden nicht mit dem Projekt-Plotprogramm erstellt, das Dichte, Druck und Geschwindigkeit gemeinsam darstellt. Eine Neuerstellung mit der vorgesehenen Projekt-Plotroutine ist noch offen.

## 2026-11-19 - NH100 CFL=0.1 Kontrolllauf neu gestartet

- Der CFL=1-Lauf mit Standard-Positivitaetskonfiguration wurde validiert: Metadaten melden `valid=False`; Werte sind endlich, aber mindestens Dichte oder Druck ist nicht ueberall positiv. Die Konfiguration hatte keine zusaetzlichen per-step Floors oder Step-Retries.
- Auf Nutzerwunsch wurde derselbe Supernova-Fall mit CFL=0.1 neu gestartet. Geaendert wurde nur der CFL-Wert; beibehalten: dasselbe NH100-Eingabemedium `nh100_legacy_ou_implicit_cfl1_1.npz`, FD-Riemann, implizites Schure-2009-CIE-Cooling, Standard-Positivitaetskonfiguration, Dauer 0.1, 120 Snapshots, Explosionsenergie `1e51 erg`, Radius 0.03 und 2 Glaettungszellen.
- `autocvd` waehlt GPU 4. Beim Start wurden CUDA/PALLAS erkannt; der Lauf begann die 3D-Integration. Beim letzten Statuscheck stand er bei rund 19.5 % (`t=0.0195/0.1`); GPU 4 war mit rund 8.9 GiB und 96 % Auslastung belegt.
- Zellij: neuer Tab `nh100-cfl0p1` in Sitzung `gpu14`, mit nur einem Pane. Ergebnis und Log liegen geplant unter `/tmp/fd_riemann_forcing_comparison_batch2/supernova_nh100_protection_cfl_compare_20261119/nh100_fdriemann_implicit_cfl0p1_default_positivity_rerun.npz` und entsprechendem `.log`.
- Der vorhandene CFL=0.1-Lauf `no_protection` bleibt unveraendert; dieser neue Lauf ist eine separate Wiederholung mit eigenem Ausgabepfad.

- **Fortschritt bei letzter Kontrolle:** Der CFL=0.1-Lauf war bei 57 % (`t=0.0570/0.1`) und lief auf GPU 4 mit rund 8.9 GiB VRAM und 96 % Auslastung. Er war zu diesem Zeitpunkt noch nicht abgeschlossen.

## 2026-11-19 - Validierung der CFL=0.1-Wiederholung

- Die CFL=0.1-Ausgabe ist gueltig: NPZ-Metadaten `valid=True`; Dichte, Druck und Zeiten sind endlich; Dichte und Druck sind ueberall positiv; Zeitpunkte sind streng monoton. Gespeichert sind 120 Snapshots bis zur absoluten Zeit `5.1000000015`.

## 2026-11-19 - Projekt-GIF fuer den gueltigen CFL=0.1-Lauf erstellt

- Verwendet wurde die Projektdatei `Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py`, nicht eine separate Ad-hoc-Animation. Sie kombiniert die Medium-Snapshots mit dem Supernova-Ergebnis und stellt Dichte, Druck sowie Geschwindigkeitsvektoren dar.
- Eingaben: `nh100_legacy_ou_implicit_cfl1_1.npz` als Medium und `nh100_fdriemann_implicit_cfl0p1_default_positivity_rerun.npz` als Supernova.
- Ausgabe: `/tmp/fd_riemann_forcing_comparison_batch2/supernova_nh100_protection_cfl_compare_20261119/projektplot_cfl0p1_default_positivity_rerun.gif` (29 MB). Der Plotter beendete sich ohne Fehler und bestaetigte die gespeicherte kombinierte Animation.

- Eine Kopie fuer den direkten Zugriff im Projekt liegt unter `Praktikum_Datenzubereitung/supernova_nh100_cfl_comparison_20261119/projektplot_cfl0p1_default_positivity_rerun.gif` (29 MB).

## 2026-11-19 - Sechs Supernova-Wiederholungen und Machzahl-Sweep aktualisiert

- Das finale Manifest `supernova_6cases_fdriemann_implicit_cfl1_retry3/batch_manifest.json` weist fuenf gueltige Laeufe aus: `nh0p1_amp3`, `nh0p1_amp9`, `nh1_amp9`, `nh1_amp15` und `new_nh0p1_legacy_ou`. Der sechste Fall `new_nh100_legacy_ou_implicit_cfl1` ist ungueltig: Metadaten, endliche Werte und monotone Zeiten sind gueltig, aber Dichte/Druck sind nicht ueberall positiv. Fuer die fuenf gueltigen Faelle wurden Projekt-GIFs erstellt.
- Der fortgesetzte 20-Fall-Machzahl-Sweep hat in Pane `terminal_75` die ersten 17 Faelle als `complete` ausgewiesen. Noch offen sind die drei driving-velocity-Faelle 2.0, 2.5 und 3.0 bei `n_H=100 cm^-3`; der Runner wartete beim letzten Blick auf eine GPU. Die bisherigen End-Machzahlen reichen ungefaehr von 0.4 bis 2.97.

## 2026-11-19 - GIFs fuer zwoelf gueltige Mediumlaeufe gesammelt

- Mit `Praktikum_Datenzubereitung/plot_anfangsmedium.py` wurden GIFs mit Dichte, Druck und Geschwindigkeitsvektoren erstellt. Alle liegen zusammen in `Praktikum_Datenzubereitung/medium_12_valid_gifs_20261119/`; der Ordner enthaelt zwoelf Dateien mit insgesamt rund 87 MB.
- Die Auswahl umfasst die zehn als gueltig markierten Originalmedien (Amplitude 15 bei `n_H=0.1` und `100 cm^-3` ausgeschlossen) sowie die zwei neu erzeugten gueltigen Ersatzmedien `nh0p1_legacy_ou` und `nh100_legacy_ou`. Die urspruenglichen beiden NPZ-Dateien bleiben im alten Manifest als ungueltig markiert und wurden nicht als gueltige Medien geplottet.

## 2026-11-19 - CFL=0.1-Wiederholungen der drei ungueltigen TurbGen-Medien vorbereitet

- **Ziel:** Den Einfluss der CFL-Zahl auf die drei bei CFL=1 ungueltigen Mediumlaeufe bei `n_H=100 cm^-3` untersuchen.
- **Faelle:** TurbGen-Zielgeschwindigkeiten `2.0`, `2.5` und `3.0`; jeweils `128^3` Zellen, periodische Randbedingungen, Boxlaenge 100 pc, Referenztemperatur 10000 K, `gamma=5/3`, Seed 42, `t=0...2`, 33 Snapshots, solenoidales TurbGen-Forcing mit `k_min=2`, `k_max=6`, `k_driving=0.6`, Amplitudenfaktor 1 und 10 Forcing-Schritte pro Turnover sowie FD-Riemann und implizites Schure-2009-CIE-Cooling. Gegenueber den CFL=1-Laeufen soll nur `CFL=0.1` geaendert werden.
- **Vorgesehene Ausgabe:** Neuer Ordner `Praktikum_Datenzubereitung/mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119/`; NPZ-Dateien und Logs erhalten je Fall eigene Namen. Die CFL=1-Ergebnisse bleiben unveraendert.
- **Ausfuehrungsstatus:** Noch nicht gestartet. Gemaess der dokumentierten Startregel startet Codex keine Simulation; der Nutzer startet die drei Laeufe manuell auf einer freigegebenen GPU. Der konkrete GPU-Identifier ist offen.
- **Naechster Schritt:** Die drei Laeufe seriell mit `CFL=0.1` ausfuehren und danach Endzustand, Snapshotzeiten, endliche Werte sowie positive Dichte und positiven Druck pruefen. Ein gueltiger Lauf soll anschliessend in einer separaten CSV-/Manifestauswertung als gueltig markiert werden; ungueltige Rohdaten bleiben erhalten.

## 2026-11-19 - CFL=0.1-Lauf gestartet und nach Laufzeithinweis pausiert

- **Startfreigabe:** Der Nutzer bat Codex, die Wiederholungen in Zellij zu starten und bestaetigte, dass `autocvd` eine freie GPU auswaehlen darf. `autocvd` waehlt GPU 4.
- **Erster Startversuch:** Der Lauf lud wegen eines Modulpfadfehlers die alte Projektdatei statt des TurbGen-Overlays und endete vor der Integration. Log und Manifest bleiben in `mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119/` erhalten; es wurde keine Simulation gestartet.
- **Korrigierter Start:** Das Overlay wurde als Python-Paket aufgeloest; `nh100p0_dv2p0` startete mit PALLAS auf GPU 4 und erreichte `t=0.110044/2` (5,5 %). Wegen der bei CFL 0,1 gegenueber CFL 1 etwa zehnmal kleineren Zeitschritte wurde dem Nutzer ein voraussichtlich mehrstuendiger Gesamtaufwand fuer drei Faelle genannt.
- **Pausierung:** Der Nutzer hatte den Aufwand noch nicht bestaetigt; der Prozess wurde mit Ctrl-C angehalten. Es wurde keine NPZ-Ergebnisdatei geschrieben. GPU 4 war bei der anschliessenden Kontrolle wieder ohne Prozessbelegung.
- **Ausgaben:** Der abgebrochene Versuch ist unter `mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119_retry2/` dokumentiert. Die Script-Ausgabe fuer eine bestaetigte Fortsetzung ist auf einen neuen, separaten Ordner `..._retry3/` gesetzt, damit keine Logs oder Manifeste ueberschrieben werden.
- **Offen:** Fortsetzung der drei seriellen Laeufe nach Bestaetigung des mehrstuendigen Aufwands.

## 2026-11-19 - CFL=0.1-Wiederholungen nach Aufwandsbestaetigung gestartet

- **Freigabe:** Der Nutzer bestaetigte nach Hinweis auf voraussichtlich rund 35-40 Minuten pro Fall beziehungsweise etwa zwei Stunden fuer drei serielle Laeufe die Fortsetzung. `autocvd` darf eine freie GPU automatisch waehlen.
- **Korrektur nach dem ersten Importfehler:** Das Python-Modul wird nun mit dem TurbGen-Overlay als Arbeitsverzeichnis gestartet. Der fehlgeschlagene Importversuch und der vor Bestaetigung abgebrochene Teilversuch bleiben in den separaten Ordnern `mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119/` und `..._retry2/` erhalten.
- **Runner:** `Praktikum_Datenzubereitung/run_turbgen_cfl_repeats.py` fuehrt die Faelle `dv=2.0, 2.5, 3.0` seriell mit `CFL=0.1` aus, streamt die Logs in Zellij und schreibt Manifest sowie Machzahl-CSV. Ausgabeordner ist `Praktikum_Datenzubereitung/mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119_retry3/`.
- **Startstatus:** Zellij-Sitzung `gpu14`, Pane `terminal_90`; `autocvd` waehlt GPU 4 (A100). Der Fall `nh100p0_dv2p0` hat begonnen; beim ersten Statuscheck stand er bei `t=0.000201718/2`. Die beiden anderen Faelle stehen aus. Noch keine NPZ-Ergebnisse oder Machzahlmessungen.
- **Startzeit:** 2026-11-19 14:23:49 UTC laut Manifest.

## 2026-11-19 - Zwoelf gueltige Supernova-GIFs in einem Ordner gesammelt

- Nach Klarstellung des Nutzers ist die gewuenschte Auswahl die zwoelf final gueltigen Supernova-Ergebnisse, nicht die zwoelf Anfangsmedien. Die sechs gueltigen Original-Phase-2-Laeufe, fuenf gueltigen FD-Riemann-Wiederholungen aus `retry3` und der gueltige NH100-CFL=0.1-Standardlauf ergeben zusammen zwoelf Ergebnisse.
- Alle zwoelf GIFs liegen in `Praktikum_Datenzubereitung/supernova_12_valid_gifs_projectplot_20261119/`. Sechs bereits mit dem Projektplotter erzeugte GIFs wurden uebernommen; die sechs fehlenden wurden mit `plot_supernovae_turbolenz.py` gerendert. Jedes zeigt das Medium zusammen mit der Supernova, mit Dichte, Druck und Geschwindigkeitsvektoren.
- Die zuvor erstellten GIFs der zwoelf Anfangsmedien sind eine getrennte Ausgabe und gehoeren nicht zu dieser Supernova-Auswahl.

## 2026-11-19 - Statuskontrolle der CFL=0.1-TurbGen-Wiederholungen

- **Kontrollzeitpunkt:** 16:28 Uhr Lokalzeit; Zellij-Sitzung `gpu14`, Pane `terminal_90`.
- **Abgeschlossen:** `nh100p0_dv2p0` erreichte `t=2` und wurde im Batch-Manifest als `complete` markiert. Die Snapshotpruefung bestaetigte endliche Werte, positive Dichte und positiven Druck sowie streng ansteigende Zeiten. Gemessene mittlere lokale Machzahl: `1.16851` am Ende und `1.02783` als Zeitmittel fuer `t=1.5...2`.
- **Laufzeit:** Vom Runnerstart um 15:23 Uhr bis zur Dateiaktualisierung um 16:28 Uhr vergingen ungefaehr 65 Minuten. Das ist laenger als die erste Hochrechnung von 35-40 Minuten pro Fall; die tatsaechliche Gesamtlaufzeit bleibt offen.
- **Aktueller Fortschritt:** `nh100p0_dv2p5` war soeben gestartet (GPU 4, PALLAS, Fortschrittsanzeige 0 %). `nh100p0_dv3p0` steht im Manifest auf `pending`. `nvidia-smi` zeigte GPU 4 mit etwa 97 % Auslastung und rund 2.7 GiB Speicherverbrauch fuer den Prozess.
- **Ausgaben:** NPZ, Log, CSV und Manifest liegen im Ordner `mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119_retry3/`. Die CFL=1-Ausgaben bleiben unveraendert.

## 2026-11-19 – Supernovae auf 17 gültigen Mach-Sweep-Medien

- Batch gestartet; Quelle: /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/mach_turbgen_solenoidal_implicit_cfl1_t2_20261119/batch_manifest.json. Verwendet werden die 17 im CFL=1-Sweep als complete und in den NPZ-Metadaten als gültig markierten Medien. Die drei ungültigen Fälle bleiben bis zum erfolgreichen CFL=0,1-Rerun außen vor.
- Einstellungen: FD-Riemann, CFL=1, implizites Schure-2009-CIE-Cooling, Astronomix-Standard-Positivitätsschutz, Energie 1e51 erg, Explosionsradius 0,03, Dauer 0,1, 120 Ausgabe-Snapshots; Phase-2-Forcierung aus. GPU via autocvd: [3].
- Ausgaben, Logs und Statusmanifest: /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/supernova_17_valid_machsweep_fdriemann_implicit_cfl1_20261119.

- Batch beendet; Status: 15/17 vollständig gültig. Details im Batchmanifest.

## 2026-11-20 – Fünf Supernova-Läufe auf nH=100-Medien

- Gestartet mit drei GPU-IDs via autocvd: [2, 4, 6]. Zunächst laufen parallel zwei CFL=0,1-Wiederholungen der zuvor ungültigen Supernovae (Medien aus dem gültigen CFL=1-Sweep) und ein CFL=1-Lauf auf einem neu gültigen CFL=0,1-Medium; die restlichen zwei neuen Medien folgen auf frei werdenden GPUs.
- Gemeinsame Einstellungen: FD-Riemann, implizites Schure-2009-CIE-Cooling, Astronomix-Standard-Redistribution, 1e51 erg, Radius 0,03, Dauer 0,1, 120 Snapshots; keine Forcierung während der Supernova.
- Outputs, Logs und Statusmanifest: /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/supernova_5cases_nh100_machsweep_cfl_compare_20261120.

- Batch beendet. Statusverteilung: {'complete': 2, 'invalid': 3}.

## 2026-11-20 – CFL=0,1-Wiederholung der drei ungültigen Supernovae

- Die drei neuen Supernovae auf Medien nh100/dv=2,0, 2,5, 3,0 waren mit CFL=1 ungültig. Sie werden nun mit CFL=0,1 wiederholt; die drei Eingangsmedien selbst sind gültig und stammen aus dem CFL=0,1-Mach-Sweep.
- Parallelstart via autocvd auf GPUs [2, 4, 6]; sonst gleiche Parameter wie im Fünfer-Batch (FD-Riemann, implizites Schure-CIE-Cooling, Astronomix-Standard-Redistribution, 1e51 erg, Radius 0,03, Dauer 0,1, 120 Snapshots).
- Korrektur der Startreihenfolge im vorherigen Eintrag: anfänglich liefen dv=1,0 mit CFL=0,1 sowie dv=2,0 und 3,0 mit CFL=1 parallel; dv=2,5 mit CFL=1 folgte auf einer frei werdenden GPU. Die zweite CFL=0,1-Wiederholung folgte nach der ersten.

- CFL=0,1-Wiederholungen abgeschlossen; Gesamtstatus im Batchmanifest: {'complete': 5, 'invalid': 3}.

## 2026-11-20 – GIFs der 20 final gültigen Mach-Sweep-Supernovae

- Auswahl: 15 gültige Supernovae aus dem 17er-Batch und fünf gültige CFL=0,1-Ergebnisse aus dem Vergleichs-/Wiederholungsbatch; alle fünf ungültigen CFL=1-Versuche sind ausgeschlossen. Gesamt: 20.
- Alle 20 GIFs werden mit dem Projektplotter /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/plot_supernovae_turbolenz.py aus Medium- und Supernova-NPZ erstellt. Für den verkürzten Mediumlauf bis t=2 wird der verlangsamte Abschnitt bei t=1,98 begonnen. Ausgabeordner: /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/supernova_20_valid_machsweep_projectplot_gifs_20261120.

- GIF-Erstellung wird nach den ersten zwei fertigen Dateien mit drei parallelen Plot-Prozessen fortgesetzt; ein abgebrochener Teil-Output wurde entfernt.

- GIF-Batch beendet; Status: {'complete': 20}. Details: /export/home/bgschwen/supernovae-thesis/Praktikum_Datenzubereitung/supernova_20_valid_machsweep_projectplot_gifs_20261120/gif_batch_manifest.json.

## 2026-11-20 – Einheitliche Namen für die fünf CFL=0,1-Supernova-GIFs

- Die fünf GIFs und zugehörigen Plot-Logs verwenden nun dasselbe Namensschema wie die übrigen Mach-Sweep-Ergebnisse: nur Dichte und Antriebsgeschwindigkeit stehen im Dateinamen. Das GIF-Manifest wurde mit den neuen Pfaden aktualisiert.
- projectplot_nh100p0_dv1p0.gif und projectplot_nh100p0_dv1p5.gif: Medium aus dem gültigen CFL=1-Sweep; der Supernova-Versuch mit CFL=1 war ungültig, die Wiederholung mit CFL=0,1 ist gültig.
- projectplot_nh100p0_dv2p0.gif, projectplot_nh100p0_dv2p5.gif und projectplot_nh100p0_dv3p0.gif: Medium-Wiederholung mit CFL=0,1 war gültig; Supernova-Versuche mit CFL=1 waren ungültig, Wiederholungen mit CFL=0,1 sind gültig.
- Alle fünf finalen Supernova-GIFs zeigen damit gültige CFL=0,1-Supernova-Läufe. Die ungültigen CFL=1-Versuche und ihre Parameter bleiben im Batchmanifest erhalten. Die übrigen Supernova-Einstellungen sind FD-Riemann, implizites Schure-2009-CIE-Cooling, Astronomix-Standard-Redistribution, 1e51 erg, Explosionsradius 0,03 und Dauer 0,1.

## 2026-11-25 – Versandfertige Zusammenfassung des Supernova-Setups

- **Ziel:** Das aktuelle, in den Mach-Sweep-Vergleichsläufen verwendete Setup für den Gruppenleiter knapp zusammenfassen.
- **Quellen:** Protokolleinträge vom 19.–20.11.2026, Mach-TurbGen-Manifeste, `run_turbgen_cfl_repeats.py` und `supernovae_turbolenz.py`.
- **Ergebnis:** `supernova_simulations_setup_2026-11-25.pdf` enthält getrennte Tabellen für turbulentes Anfangsmedium und Supernova-Phase sowie den dokumentierten Ergebnisstand und Hinweise zu CFL-Varianten und fehlender vollständiger 3D-Ausgabe für Trainingspaare. Die Beispielkonfiguration für künftige Trainingsdaten ist ausdrücklich als separates Setup gekennzeichnet.
- **Erzeugung/Prüfung:** PDF mit Matplotlib auf CPU erzeugt; keine Simulation, GPU oder Trainingsauswertung ausgeführt. Dateierzeugung endete erfolgreich; Dateigröße rund 45 kB.
- **Offen:** Der neueste zugrunde liegende Laufbericht ist vom 20.11.2026; spätere Änderungen am Setup sind nicht dokumentiert.

## 2026-11-25 – PDF-Vorschau korrigiert und im Simulationsordner abgelegt

- Bei der ersten sichtbaren Vorschau überlappten die beiden Tabellen; die PDF wurde deshalb nicht als versandfertig behandelt.
- Das Layout wurde auf feste Tabellenbereiche umgestellt und die lesbare einseitige Version unter `Praktikum_Datenzubereitung/supernova_simulations_setup_2026-11-25.pdf` neu erzeugt.
- **Prüfung:** PNG-Vorschau visuell kontrolliert; Tabellen, Ergebnisnotizen und Quellenzeile sind lesbar und ohne Überlappung. Keine Simulation oder GPU verwendet.

## 2026-11-29 – Kompakte Übergabe für neue Chats erstellt

- **Ziel:** Eine kurze Markdown-Datei bereitstellen, die Projektziel, dokumentiertes Setup, Ergebnisse, offenen 3D-Ausgabepunkt und wichtige Arbeitsregeln für einen neuen Chat zusammenfasst.
- **Datei:** `KONTEXT_FUER_NEUEN_CHAT.md`; nennt außerdem die weiterführenden Dateien `AGENTS.md`, `ARBEITSPROTOKOLL.md` und die Projekt-README.
- **Inhalt:** Enthält die 20 Dichte-/dv-Machzahlkombinationen mit End-Machzahlen sowie den CFL-Hinweis für die drei erfolgreichen Wiederholungen.
- **Prüfung:** Zahlen mit den beiden Mach-Sweep-Manifests abgeglichen. Keine Simulation, GPU oder Trainingsauswertung ausgeführt.

## 2026-12-08 – Auflösung der Sedov–Taylor-Phase im Mach-Sweep

- Die 20 zugeordneten Medium- und Supernova-NPZ aus `supernova_20_valid_machsweep_projectplot_gifs_20261120/gif_batch_manifest.json` wurden lesend mit den beiden Supernova-Batchmanifesten und Lauf-Logs abgeglichen. Gitter: 128³ in 100 pc, also Δx = 0,78125 pc. Supernova: 10⁵¹ erg thermisch, nominaler Einbringungsradius 3 pc, Glättungsbreite 1,5625 pc, FD-Riemann und implizites Schure-CIE-Cooling mit Temperaturboden 10⁴ K. Die fünf gültigen Supernova-Fälle bei nominal n_H = 100 cm⁻³ verwenden CFL = 0,1. Die CFL-1-Versuche verfehlten die Positivitätsprüfung.
- Das Volumenmittel von n_H innerhalb 3 pc um das Boxzentrum wurde aus dem gespeicherten Medium-Endzustand vor der Explosion berechnet. Dabei gilt n_H = rho_code mal der Wasserstoff-Referenzdichte in den Metadaten. Mit Kim & Ostriker (2015), Gl. (8), ergibt sich R_sf ≈ 22,6 pc × (n_H / cm⁻³)^−0,42 bei 10⁵¹ erg. Dies ist eine Abschätzung für ein homogenes Vergleichsmedium. Die vier Zellen aus Girichidis et al. (2016), SILCC II, § 2.4, entsprechen hier 3,125 pc. Für nominal n_H = 0,1 / 1 / 10 / 100 ergeben die fünf lokalen Fälle je Gruppe R_sf/Δx = 70,3–83,7 / 23,7–48,5 / 8,8–12,8 / 3,47–4,31.
- Bei nominal 100 und dv = 1 / 1,5 / 2 / 2,5 / 3 betragen die lokalen Dichten im 3-pc-Volumen 93,03 / 94,97 / 93,35 / 156,33 / 108,20 cm⁻³. Die geschätzten Radien betragen 3,37 / 3,34 / 3,36 / 2,71 / 3,16 pc und umfassen 4,31 / 4,27 / 4,30 / 3,47 / 4,04 Zellen. Mit der Gewichtung nach dem Einbringungsprofil ergeben sich 4,23 / 4,23 / 4,33 / 3,63 / 3,97 Zellen. Die Schalenbildungszeit aus Gl. (7) liegt bei etwa 2,7–3,6 kyr, der erste gespeicherte Zeitpunkt nach der Einbringung bei 7,01–7,18 kyr.
- Der aus dem anfänglichen Druckzuwachs bestätigte radiale Tanh-Kern enthält 50 % der Energie innerhalb von 3,38 pc und 90 % innerhalb von 5,23 pc. Bei nominal 100 liegen rechnerisch 50–69 % der Energie bereits anfänglich außerhalb des je Fall geschätzten R_sf. Aufwärmung über zu viel Gas ist damit ein plausibler Beitrag zur numerischen Überkühlung. Kim & Ostriker finden für thermische Einbringung in ihren Konvergenztests deutlich kleinere Anfangsradien (r_init < R_sf/3).
- Im zentralen Schnitt beträgt die Maximaltemperatur bei nominal 100 anfangs 2,35–5,99 Mio. K, nach rund 7 kyr in drei Fällen etwa 15.000–16.100 K und in den übrigen etwa 0,62 und 2,25 Mio. K. Nach rund 14 kyr beträgt das Schnittmaximum in allen fünf Fällen nur 17.200–20.700 K. Der Median der Änderung der nach außen gerichteten Geschwindigkeit in 1-pc-Ringen übersteigt bei rund 7 kyr in vier Fällen 10 km/s bis zum Ring mit Mittelpunkt 3,5 pc, beim Fall dv = 2,5 in keinem Ring innerhalb 20 pc. Bei rund 42 kyr reicht dieses Signal je nach Fall bis 3,5–4,5 pc oder bleibt unter 10 km/s. Der Schnittdiagnostik liegen die gespeicherten Anfangsfelder zugrunde. Turbulenz entwickelt sich auch ohne Explosion weiter.
- Der Anstieg von thermischer plus kinetischer Energiedichte gegenüber dem Medium vor der Explosion, über einen Kreis mit 15 pc Radius im Schnitt summiert und auf die in den Kreis eingebrachte thermische Energie normiert, liegt beim ersten Snapshot nach der Injektion für nominal 100 zwischen −19 % und +4,2 %, für nominal 10 bei +30 bis +40 %. Die Differenz ist keine radiative Energiebilanz, da Hintergrundentwicklung und Transport in und aus dem Schnitt beziehungsweise Kreis enthalten sind. Phase-2-NPZ enthalten keine integrierten 3D-Energien oder Kühlverluste. Die sichtbare schnelle Abkühlung und geringe frühe Ausbreitung erlauben daher keine quantitative Trennung physikalischer von numerischer Kühlung. Die älteren NH100-OU-Fälle Amp3/Amp9 liegen bei 4,24/4,17 Zellen und zeigen ebenfalls einen starken frühen Temperaturrückgang. Der separat protokollierte ältere NH100-FD-Riemann-Kontrolllauf unter `/tmp` war hier nur als GIF-Kopie greifbar. Kein Simulationscode geändert und keine neuen Läufe gestartet.

## 2026-12-08 – Schure-Kühlkurve am Ende der Sedov–Taylor-Phase geprüft

- Die Logs und NPZ-Metadaten der fünf gültigen Mach-Sweep-Supernovae bei nominal n_H = 100 cm⁻³ melden Schure-2009-CIE, implizites Update und einen Temperaturboden von 10⁴ K. Die Temperatur- und Lambda-Tabellen wurden aus dem Quelltext von `schure_cooling` in der installierten astronomix-Version 0.6.6 gelesen und logarithmisch interpoliert, wie im Paket vorgesehen. Die historische FD-Riemann-Kopie unter `/tmp` ist nicht mehr verfügbar. Die damalige Implementierung kann daher nicht bytegenau mit der installierten Version verglichen werden.
- Lokale Kühlzeit t_cool = e_th / (n_e n_H Lambda) mit den in astronomix voreingestellten Massenanteilen X = 0,76, Z = 0,02 und γ = 5/3 ausgewertet. Für nominal n_H vor dem Stoß = 100 cm⁻³ und einen idealisierten starken Stoß mit vierfacher Dichte liefert die Tabelle für T = 10⁷ / (2 × 10⁶) / 10⁶ / (2 × 10⁵) K die Koeffizienten Lambda = 3,47 × 10⁻²³ / 9,67 × 10⁻²³ / 1,63 × 10⁻²² / 1,77 × 10⁻²¹ erg cm³ s⁻¹ und Kühlzeiten 8,57 / 0,614 / 0,182 / 0,00336 kyr. Das ist die momentane Kühlzeit bei gegebenem Zustand, keine integrierte Abkühlung bis zum Temperaturboden. Der Kühlterm ist temperatur- und dichteabhängig, nicht an eine Evolutionsphase oder einen Radius gekoppelt.
- Die Abschätzung von Kim & Ostriker (2015), Gl. (5)–(7), wurde mit der Schure-Kurve statt der dortigen Potenznäherung wiederholt. Für 10⁵¹ erg, die fünf gemessenen lokalen Umgebungsdichten und ein homogenes Vergleichsmedium ergibt die Minimierung von Stoßzeit plus momentaner Kühlzeit Schalenbildung nach 3,14–4,00 kyr. Das liegt vor dem ersten gespeicherten Zeitpunkt nach der Explosion (7,01–7,18 kyr). Die Abschätzung setzt den idealisierten Stoß voraus und ist keine Messung aus den turbulenten Läufen.
- Aus Druck und Dichte der zentralen Phase-2-Schnitte rekonstruierte Temperaturen fallen bis etwa 14 kyr in allen fünf Fällen auf Schnittmaxima von 1,66–2,00 × 10⁴ K. Hier wurde für die Temperatur das effektive Molekulargewicht des astronomix-Kühlterms (μ ≈ 0,590) statt des Referenzwerts 0,61 in der physikalischen Skalierung verwendet. Im ersten Schnitt direkt nach dem Energieeintrag sind 20–60 % des positiven Druckzuwachses in Zellen mit einer momentanen Kühlzeit unter 1 kyr, mit dem höchsten Anteil bei dv = 2,5. Das ist eine Abschätzung des lokalen Kühlpotenzials im Schnitt, keine gemessene verlorene Energie. Fehlende 3D-Verlustdiagnosen und frühe Snapshots verhindern die Trennung von physikalischen Einbußen und numerischer Überkühlung. Kein Simulationscode geändert und keine neuen Simulationsläufe gestartet.

## 2026-12-08 – Separate Skripte für mechanischen Pilotlauf und thermische Referenz

- `Praktikum_Datenzubereitung/supernovae_v2.py` ist eine separate Kopie des Phase-2-Skripts mit wählbarer Einbringung. Standardmedium für beide Testskripte ist der gespeicherte NH100-Fall mit TurbGen-dv 2,5 und Seed 42 aus dem CFL-0,1-Mediumbatch. Standardwerte für Phase 2 sind eine Referenzenergie von 10⁵¹ erg, CFL 0,1, eine lokale Dauer von 0,02 Codezeiteinheiten, 60 Ausgabeintervalle sowie das implizite Schure-CIE-Cooling aus den Medium-Metadaten. Die Forcierung ist in Phase 2 aus.
- Die mechanische Einbringung verwendet Gl. (7) von Gatto et al. (2015), [arXiv:1411.0009](https://arxiv.org/abs/1411.0009), mit der gemittelten Wasserstoffdichte innerhalb von standardmäßig 3 pc. Die Testvariante belässt die turbulente Dichteverteilung und verteilt den radialen Impuls gleichmäßig pro Zelle. Gegenüberliegende Zellen erhalten entgegengesetzte Impulse. Der Code protokolliert Zielimpuls, tatsächlich hinzugefügten Impuls, Nettoimpuls und Änderung der kinetischen und thermischen Energie. Innerhalb der Einbringungsregion werden Zellen bei Bedarf auf 10⁴ K angehoben. Die Methode wird manuell gewählt. Mit `--injection thermal --thermal-kernel legacy-tanh` ist ein thermischer Kontrolllauf mit dem bisherigen Profil vorgesehen.
- `Praktikum_Datenzubereitung/supernovae_thermische_referenz.py` stellt standardmäßig auf 384³ Zellen in derselben 100-pc-Box um und bringt die Wärme mit einem kompakten Profil innerhalb 0,8 pc ein. Die Unterteilung jeder Mediumzelle in gleichförmige Teilzellen erhält die ursprünglichen Zellintegrale für Masse, Impuls und Energie, liefert aber keine neue Turbulenzstruktur unterhalb der Auflösung des gespeicherten Mediums. Das feinere Gitter bleibt eine ungetestete Referenzkonfiguration.
- Die neuen NPZ-Dateien speichern zentrale z-Schnitte und die 3D-Summen von Masse, Energie und vorzeichenbehaftetem radialem Impuls über die Box. Die Gültigkeitsprüfung der ausgegebenen Zeitpunkte verwendet Endlichkeit und Positivität im gesamten 3D-Zustand sowie das Erreichen der Endzeit. Der frühere FD-Riemann-Preset ist in der aktuellen astronomix-Installation nicht verfügbar. Beide Testvarianten verwenden standardmäßig den vorhandenen Finite-Volume-Solver. Für einen Vergleich mit identischem Solver steht der thermische Kontrolllauf in der neuen Kopie zur Verfügung.
- Statische Syntaxprüfung und Kontrolle des Git-Diffs durchgeführt. Das ursprüngliche Phase-2-Skript und die Ergebnisdateien sind unverändert. Kein Simulationslauf, keine GPU-Nutzung und keine Laufzeitmessung.

## 2026-12-08 – Neue Supernova-Varianten auf FD-Riemann des Mach-Sweeps umgestellt

- Die neuen Läufe sollen die Numerik der fünf gültigen NH100-Supernovae aus dem 20er-Sweep übernehmen. Der in der damaligen Arbeitsdokumentation identifizierte Astronomix-Commit `09ca814980ec1f170f94febbfcd577b06ae762d3` wurde aus [dem Astronomix-Repository](https://github.com/leo1200/astronomix/tree/09ca814980ec1f170f94febbfcd577b06ae762d3) wiederhergestellt. Das Python-Paket liegt isoliert unter `.venv/astronomix-mach-sweep-09ca814/astronomix`. Die Installation in `pde` wurde nicht geändert. In einem neuen Checkout muss das Verzeichnis `astronomix` desselben Commits erneut an diesem Pfad abgelegt werden.
- `supernovae_v2.py` und der gemeinsame Einstieg für `supernovae_thermische_referenz.py` verwenden den historischen Preset `FD_RIEMANN_IDEAL_GAS` mit Gasgleichung `IDEAL_GAS` und der Standardkonfiguration `PositivityConfig()`. Diese verwendet keinen zusätzlichen harten Floor und keine Schrittwiederholung. Der Quellpfad und der nach der Finalisierung aktive Preset werden geprüft. Die NPZ-Metadaten dokumentieren Commit, Preset und Positivitätsoptionen.
- Die Defaults entsprechen dem historischen dichten Vergleich mit CFL 0,1, lokaler Dauer 0,1, 120 Ausgabezeitpunkten, implizitem Schure-CIE-Cooling, 10⁵¹ erg, periodischen Rändern und abgeschalteter Forcierung. Die geplanten Unterschiede bleiben die Einbringungsmethode und bei der thermischen Referenz das feinere Gitter mit kompaktem Wärmeeintrag. Der Callback speichert Schnitte und 3D-Summen, ohne die vollständige Zeitreihe der 3D-Felder im Speicher zu halten.
- In einer CPU-Konfigurationsprüfung wurde das gespeicherte Medium für dv = 2,5 geladen. Der wiederhergestellte Preset blieb nach der Finalisierung aktiv, und die Einstellungen für Cooling, CFL, Endzeit, Positivität und Ausgabeanzahl wurden bestätigt. Der berechnete Sollimpuls und der im initialisierten Zustand hinzugefügte radiale Impuls lagen beide bei rund 143.500 Sonnenmassen km/s. Die thermische Referenz verwendet denselben Konfigurationspfad. Die GPU-Ausführung und der Integrationslauf wurden nicht geprüft oder gestartet.

## 2026-12-08 – Einstellungen des historischen Sedov-Vergleichs mit 128 Zellen rekonstruiert

- Für den geplanten Vergleich der Schockradien bei vier Umgebungsdichten wurden `sedov_1d128_3d128_comparison.gif`, die beiden 128er-Profil-NPZ, `sedov_analytic_profiles.npz` und die Simulations- und Plot-Skripte abgeglichen. Die Profildateien enthalten je 60 Zeitpunkte von 0 bis 0,1. Das GIF zeigt 60 Bilder mit je 100 ms. Es vergleicht Dichte, Geschwindigkeitsbetrag und logarithmisch dargestellten Druck für die radiale 1D-Simulation, radial gemittelte 3D-Profile, einzelne 3D-Zellen und die analytische Sedov-Lösung.
- Der Test verwendet Codeeinheiten. Das homogene Medium startet bei Dichte 1, Hintergrunddruck 10⁻⁴ und Geschwindigkeit null. Die Skripte setzen Gamma = 5/3, CFL = 0,4 und den Finite-Volume-Modus. In 1D reichen die 128 radialen Zellen bis Radius 1. In 3D liegen 128³ Zellen in einem Würfel mit Seitenlänge 1 und Explosionszentrum (0,5, 0,5, 0,5). Cooling, Turbulenzantrieb und Magnetfelder sind deaktiviert. Hardware, Paketrevision und konkreter Startbefehl der beiden 128er-Läufe sind in den Profildateien nicht dokumentiert.
- Der anfängliche Druck in beiden Profildateien bestätigt den thermischen Energieeintrag E = 1 mit dem Tanh-Profil bei nominalem Radius 0,01 und Glättungsbreite 2 Zellbreiten (0,015625). Die analytische NPZ verwendet dieselbe Referenzdichte und Energie. Ihr Schockradius beträgt bei t = 0,1 etwa 0,4583. Werden für den geplanten Vergleich nur die Code-Dichten geändert, liegt der analytische Radius für Dichte 0,1 bei t = 0,1 bereits bei etwa 0,726. Die Schockfront erreicht in der bisherigen 3D-Box die erste Außenfläche bei Radius 0,5. Die Einheit der neu zu untersuchenden vier Dichten bleibt offen. Keine Simulation und keine GPU-Nutzung.

## 2026-12-08 – Wiederaufnahme einer Codex-Sitzung geprüft

- Codex CLI 0.174.0 meldete auf compgpu1 beim Wiederaufnehmen der Sitzung einen SQLite-Fehler mit Code 11. Die zugehörige Rollout-Datei enthielt 287 gültige JSON-Zeilen und die passende Sitzungs-ID. Eine schreibgeschützte Prüfung der SQLite-Hauptdateien ergab Strukturfehler in `thread_history_1.sqlite` und `ok` für `state_5.sqlite`. Das Codex-Verzeichnis liegt auf NFSv4. Die Ursache des konkreten Schadens bleibt offen.
- Ein separater Codex-App-Server öffnete eine bytegleiche Kopie der Rollout-Datei mit frischem `CODEX_SQLITE_HOME` auf dem lokalen Dateisystem und lieferte beide gespeicherten Gesprächsrunden. Die lokalen Zustands- und Verlaufsdatenbanken bestanden anschließend `PRAGMA quick_check`. Der interaktive Start mit dem regulären Codex-Profil wurde nicht geprüft.

## 2026-12-08 – Originalcode der 20 Mach-Sweep-Supernovae gesichert

- Die protokollierten Startbefehle der beiden Supernova-Batches laden `Praktikum_Datenzubereitung.supernovae_turbolenz` aus `/tmp/fd_riemann_rerun_overlay` mit der Astronomix-Installation unter `/tmp/astronomix-fd-riemann`. Beide Verzeichnisse waren auf `compgpu14` noch vorhanden. Der Originalcode beider Verzeichnisse wurde ohne Python-Caches unter `.venv/mach-sweep-original/` im Projekt gesichert und mit dem Transferarchiv byteweise abgeglichen. Der SHA-256-Wert des Phase-2-Skripts lautet `1fa89b3bce0321b640883d6ee84d29e43bda833598acec1734fda96b6dc8f8b2`.
- Die Originalinstallation meldet Astronomix 0.6.6. Gegenüber dem separat wiederhergestellten Upstream-Stand `09ca814980ec1f170f94febbfcd577b06ae762d3` unterscheidet sich im Paketcode `astronomix/time_stepping/time_integration.py` durch eine lokale Ergänzung für das ältere OU-Turbulenzmodell. Die gesicherte Originalinstallation enthält diese Ergänzung. Die Forcierung war in der Supernova-Phase des Sweeps deaktiviert.
- CPU-Konfigurationsprüfung mit vier homogenen Zuständen im Speicher für `n_H=0,1; 1; 10; 100 cm⁻³`, 128³ Zellen in 100 pc, `rho_code=p_code=1`, Anfangsgeschwindigkeit null und der historischen Referenzskalierung bei 10⁴ K. Geprüft wurden der Import aus beiden gesicherten Quellpfaden, der finalisierte Preset `FD_RIEMANN_IDEAL_GAS`, ausgeschaltete Forcierung, die Möglichkeit einer adiabatischen Konfiguration über `cooling: false` und der thermische Eintrag von 10⁵¹ erg über den alten Tanh-Kern. CFL 0,1 wurde für die Konfigurationsprüfung gesetzt. Der eigentliche Integrationslauf und das Zeitfenster des Dichtevergleichs bleiben offen.

## 2026-12-08 – Acht homogene Supernova-Läufe für den Schockradiusvergleich vorbereitet

- Nach dem Gespräch mit dem Gruppenleiter wird der Schockradius als Funktion der Zeit für vier homogene, ruhende Medien untersucht. Der Nutzer legte Wasserstoffdichten von 0,1, 1, 10 und 100 cm⁻³, eine Explosionsenergie von 10⁵¹ erg, den Phase-2-Originalcode des 20er-Mach-Sweeps und je einen Lauf mit und ohne Cooling fest.
- Gemeinsamer Anfangszustand mit `rho_code=p_code=1` und Nullgeschwindigkeit. Bei 10⁴ K, mittlerer Teilchenmasse 0,61 und Masse pro Wasserstoffkern 1,4 in Einheiten der Wasserstoffmasse folgen die physikalischen Drücke (3,169 × 10⁻¹³, 3,169 × 10⁻¹², 3,169 × 10⁻¹¹ und 3,169 × 10⁻¹⁰ dyn/cm²). Jedes Paar erhält identische Anfangsfelder. Der radiative Fall verwendet das historische implizite Schure-2009-CIE-Cooling mit Temperaturboden 10⁴ K, der adiabatische Fall verwendet `cooling: false`.
- Übernommene Parameter sind 128³ Zellen in 100 pc, periodische Ränder, γ = 5/3, FD-Riemann ohne zusätzliche harte Floors oder Schrittwiederholung sowie die thermische Tanh-Einbringung mit 3 pc nominalem Radius und zwei Glättungszellen. Der Batch ist für alle acht Läufe mit CFL 0,1, 120 Ausgaben und 50 kyr konfiguriert. Das kürzere gemeinsame Zeitfenster hält den analytischen Radius der dünnsten Variante bei etwa 37,76 pc und damit innerhalb der 50 pc vom Zentrum bis zur ersten Boxfläche. Die endliche Ausdehnung des Energieeintrags ist besonders bei hoher Dichte für die frühe Radiusbestimmung relevant.
- `Praktikum_Datenzubereitung/run_homogeneous_supernova_sweep.py` hat acht Anfangs-NPZ und ein Manifest in `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208/` erzeugt. Eine CPU-Prüfung hat jede gespeicherte Eingabe über den Originalcode geladen und Solver, Cooling-Schalter, Zeitkonfiguration und normierte Energieeinbringung bestätigt. Diese Prüfung umfasst den Anfangszustand vor der Zeitintegration.
- Der Nutzer gab `compgpu1` für diesen Batch frei und bat um parallele Ausführung mit `autocvd`. Beim Ressourcencheck waren alle zehn TITAN Xp ohne Compute-Prozesse und hatten je rund 11,9 GiB frei. Start, GPU-Zuordnung und Gültigkeit werden im Batchmanifest festgehalten. Für den Plot sind die Schockradien aus den gültigen zentralen z-Schnitten zu bestimmen. Übergabe, README und AGENTS wurden auf den aktuellen Stand gebracht.

## 2026-12-08 – Acht homogene Läufe auf compgpu1 gestartet

- Start um 16:52:26 Uhr MEZ nach Nutzerfreigabe. Der Batch läuft im Zellij-Pane `terminal_1` mit dem Namen `sedov-8-cooling` in der Sitzung `codex-chat`. Pro Lauf wird eine der von `autocvd` ermittelten freien GPUs verwendet. Die Zuordnung ohne/mit Cooling ist 2/3 für 0,1 cm⁻³, 4/5 für 1 cm⁻³, 6/7 für 10 cm⁻³ und 8/9 für 100 cm⁻³.
- Die acht Logs bestätigen den Aufruf des Originalcodes und den Beginn der Supernova-Phase. Die geplante Endzeit ist 50 kyr, entsprechend 0,005946752 Codezeiteinheiten. Laufdauer, letzter erreichter Zeitpunkt und Validierung werden nach Abschluss dem Batchmanifest entnommen.

## 2026-12-08 – Callback-Fehler behoben und Parallelbatch wiederholt

- Alle acht ersten Prozesse endeten beim ersten Fortschrittscallback. JAX meldete, dass der Callback bei `JAX_PLATFORMS=cuda` kein lokales CPU-Gerät finden konnte. Die Logs und das Manifest des ersten Versuchs bleiben unter `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208/`.
- Der Runner verwendet wie die historischen Starts `JAX_PLATFORMS=cuda,cpu`. Der zweite Versuch wurde am 08.12.2026 um 16:53:56 Uhr MEZ auf `compgpu1` in der Zellij-Sitzung `codex-chat`, Pane `terminal_2` (`sedov-8-cooling-retry1`), gestartet. Ausgabeordner ist `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/`. Alle acht Eingabedateien sind bytegleich mit den Eingaben des ersten Versuchs. `autocvd` wies erneut die GPUs 2 bis 9 zu, je eine pro Fall in derselben Reihenfolge.
- Die Startkontrolle bestätigte Fortschrittsmeldungen aus der Zeitintegration und aktive GPU-Last für alle acht Prozesse. Die gemeldete Belegung lag bei rund 8,4 GiB pro GPU. Die Abschlussvalidierung steht zu diesem Zeitpunkt noch aus.

## 2026-12-08 – Ziel für die dichteabhängige Zellbreite präzisiert

- Der Nutzer legt als übergeordnetes Ziel fest, die notwendige physikalische Zellbreite Δx in pc pro Zelle für jede Umgebungsdichte zu bestimmen. Die Radius-Zeit-Kurven des homogenen Batches dienen als Ausgangspunkt für die Wahl des Auswertungsfensters, der Boxgröße und der Auflösungen für einen Gittervergleich.
- Für n_H = 0,1 / 1 / 10 / 100 cm⁻³ liefert Gl. (8) von Kim und Ostriker bei 10⁵¹ erg Schalenbildungsradien von etwa 59,4 / 22,6 / 8,59 / 3,27 pc. Die Literaturreferenz R_sf/10 entspricht 5,94 / 2,26 / 0,86 / 0,33 pc pro Zelle. Bei der derzeit für alle Fälle gleichen Zellbreite 0,78125 pc ergeben sich rund 76,1 / 28,9 / 11,0 / 4,18 Zellen pro Schalenbildungsradius. Das sind analytische Planungswerte. Die numerische Konvergenz des Schockradius und die akzeptable Abweichung bleiben offen. [Kim und Ostriker (2015), Gl. (8) und Abschnitt IV.2](https://arxiv.org/html/1410.1537)
- Der Vergleich berücksichtigt den thermischen Einbringungsradius und die Glättung. Bei den hohen Dichten liegt die Einbringung mit nominal 3 pc nahe an der Skala der Schalenbildung oder über dem Literatur-Richtwert R_sf/3. Die dünnste Variante erreicht laut Literatur die Schalenbildung erst bei rund 156 kyr und knapp 59,5 pc. Für dieses Stadium wird ein größeres Auswertungsfenster und eine größere Box benötigt. Der laufende Batch endet bei 50 kyr. Weitere Auflösungen und Einbringungsparameter wurden noch nicht festgelegt. [Kim und Ostriker (2015), Tabelle 1 und Abschnitt IV.2](https://arxiv.org/html/1410.1537)

## 2026-12-08 – Skalierung der Zielboxen mit dem Schalenbildungsradius festgelegt

- Der Nutzer legt für die Folgesimulationen die Skalierung `L = k × R_sf` und `Δx = k × R_sf/N_cells` fest. `N_cells` ist die Zellzahl pro Achse, der Faktor `k` soll 3 oder 4 sein. Für 128 Zellen pro Achse ergeben sich bei Verwendung der Literaturwerte für n_H = 0,1 / 1 / 10 / 100 cm⁻³ rechnerisch Δx = 1,393 / 0,530 / 0,201 / 0,077 pc für `k=3` und 1,858 / 0,706 / 0,268 / 0,102 pc für `k=4`. Diese dienen zur Planung, bis pro Dichte ein numerischer Schalenbildungsradius vorliegt.
- Als Messgröße ist der Schockradius beim Ende der Sedov–Taylor-Phase vorgesehen. Die adiabatische Variante liefert die Vergleichskurve, während der Lauf mit Cooling den Schalenbildungszeitpunkt bestimmt. Ein Literaturkriterium ist das Maximum der räumlich integrierten Masse bei Temperaturen über 2 × 10⁴ K. Die gespeicherten Schnittdaten erlauben dafür eine Näherung unter Kugelsymmetrie. Eine direkte 3D-Heißgasmasse ist in den bisherigen NPZ-Dateien nicht gespeichert. Zusätzliche Diagnostik und belastbare Messwerte bleiben offen. [Kim und Ostriker (2015), Abschnitte III und IV.1](https://arxiv.org/html/1410.1537)
- Die Boxfläche liegt bei `L/2`. Das Zeitfenster für die Folgeläufe wird deshalb zusammen mit dem Faktor festgelegt. Die offene Wahl zwischen 3 und 4, die Formel und die Grenzen der aktuellen Testläufe sind in README, Übergabe und AGENTS ergänzt. Zu diesem Stand wurde die Geometrie rechnerisch abgeschätzt. Neue Mess- oder Simulationsläufe wurden dafür nicht gestartet.

## 2026-12-08 – Auflösung der thermischen Einbringung bei geringer Dichte geprüft

- Die Sorge des Nutzers betrifft die Konzentration des Energieeintrags auf eine einzelne Zelle auf den gröberen Gittern für niedrige Dichte. Aus dem Originalcode wurde die über Zellvolumina normierte Tanh-Gewichtung mit 3 pc nominalem Radius und Glättungsbreite 2 Δx ausgewertet. Das Zentrum des geraden 128³-Gitters liegt zwischen acht Zellen.
- Für Boxseitenlängen 100,0 / 178,3 / 237,8 pc liegen 208 / 32 / 8 Zellmittelpunkte innerhalb von 3 pc. Dort werden 38,0 / 15,8 / 6,1 % der Energie eingebracht. Die jeweils am stärksten gewichtete einzelne Zelle erhält etwa 0,24 / 0,59 / 0,76 % der Energie. Die Radien, die 90 % der eingebrachten thermischen Energie einschließen, betragen 5,23 / 8,21 / 10,63 pc. Die beiden größeren Boxen sind Planungswerte für n_H = 0,1 cm⁻³.
- Der Rechengang prüft das Anfangsprofil. Eine Aussage über die Konvergenz des Solvers oder der späteren Radien folgt daraus erst nach einem Vergleich verschiedener Auflösungen. Bei einem Gittervergleich sollen nominaler Radius und Glättung in physikalischen Einheiten möglichst gleich bleiben. Der Codeparameter für den Radius ist `r_init/L`, der für die Glättung ist `δ/Δx`. Kein Simulationslauf gestartet.
- **Zusätzliche Einordnung:** Die Sorge einer punktförmigen Ein-Zellen-Injektion trifft auf dieses konkrete Tanh-Profil nicht zu. Die Originalroutine berechnet Zellgewichte `w(r) = 0,5 [1 − tanh((r − r_init)/δ)]`, summiert sie über das Gitter und normiert die Gewichte auf die vorgegebene Gesamtenergie. Der nominale Radius ist daher kein harter Rand der Energieverteilung. Bei gerader Zellzahl liegt das Zentrum zwischen acht Zellen; das Profil umfasst zusätzlich Zellen außerhalb der Kugel `r_init`.
- **Einfluss der Glättung:** Mit `δ=2Δx` beträgt die Glättungslänge auf den betrachteten Boxen 1,563 / 2,786 / 3,715 pc. Bei den drei Gittern liegen 208 / 32 / 8 Zellmittelpunkte innerhalb 3 pc, während dort 38,0 / 15,8 / 6,1 % der Energie landen. Die am stärksten gewichtete Einzelzelle erhält 0,24 / 0,59 / 0,76 % der Gesamtenergie. Der 90-%-Energieradius beträgt 5,23 / 8,21 / 10,63 pc. Die Form bleibt über ein Profil verteilt, wird bei größerer Zellweite aber physikalisch breiter und gröber abgetastet.
- **Folgerung:** Die Zahlen stammen aus einer statischen Auswertung der normierten Gewichte an den 128³ Zellmittelpunkten; es wurden keine Hydrodynamik integriert. Sie zeigen weder den Fehler des Solvers noch die Konvergenz des späteren Schockradius. Ein kontrollierter Gittervergleich soll sowohl den nominalen Injektionsradius `r_init` als auch die Glättungsbreite `δ` in physikalischen Einheiten konstant halten. Im Originalcode entsprechen die Eingaben `--explosion-radius = r_init/L` und `--smoothing-cells = δ/Δx`. Wird `smoothing-cells=2` bei wechselnder Δx beibehalten, ändert sich zugleich die physikalische Einbringungsregion; dieser Einfluss muss dann separat ausgewiesen werden.

## 2026-12-08 – Codex-Remote-Verbindung nach App-Server-Neustart geprüft

- Der verwaltete Codex-App-Server 0.174.0 auf compgpu1 läuft seit 17:28 Uhr mit aktivierter Remote Control und antwortet am lokalen Unix-Socket. Die CLI ist mit ChatGPT angemeldet. Die externe Registrierung scheitert wiederholt mit HTTP 403 und der Meldung „Multi-factor authentication required“. Offen sind die erneute Anmeldung mit MFA und die anschließende Geräte-Kopplung.
- Beim Wiederverbinden in Zellij meldete die TUI einen Timeout. Im selben Zeitraum verzeichnete das lokale Codex-Protokoll weiterhin SQLite-Strukturfehler beim Schreiben des Gesprächsverlaufs. Der genaue Zusammenhang mit dem Timeout ist offen. Die Prüfung war lesend.

## 2026-12-09 – GIF der Schockradien für acht homogene Läufe vorbereitet

- **Ziel:** Zeitentwicklung der Schockfront aus dem erfolgreichen Acht-Läufe-Batch darstellen.
- **Ausgangsdaten:** `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/`, laut Manifest acht abgeschlossene NPZ-Ausgaben; 128³-Simulationen, gespeicherte zentrale z-Schnitte, vier Dichten und jeweils adiabatisch/mit Cooling.
- **Geänderte Datei:** `Praktikum_Datenzubereitung/plot_homogeneous_shock_radii.py`.
- **Methode:** Azimutales Mittel der Dichte im zentralen z-Schnitt; Frontposition als Maximum von `d(log rho)/dr` außerhalb des nominalen 3-pc-Einbringungsradius. Der äußerste Dichtepeak außerhalb derselben Grenze wird punktiert als Vergleich gezeigt. Zeit und Radius werden mit der in den NPZ-Metadaten gespeicherten physikalischen Skalierung in kyr und pc umgerechnet.
- **Einschränkung:** Das ist eine Näherung aus einem 2D-Schnitt, keine 3D-Schockflächenmessung. Die Methode und der Dichtepeak sind visuell/numerisch zu prüfen; der Peak kann durch Kompressionsstruktur und Gitterauflösung verschoben sein. Für wissenschaftliche Endwerte sollte die Frontdefinition gegen Temperatur, Druck oder volle 3D-Diagnostik abgeglichen werden.
- **Ausführung:** Nicht gestartet, entsprechend der Projektregel, dass der Nutzer Auswertungs- und Simulationsläufe selbst startet. Keine Tests ausgeführt.
- **Manueller Start:** `/export/home/bgschwen/micromamba/envs/pde/bin/python -m Praktikum_Datenzubereitung.plot_homogeneous_shock_radii`. Standardausgabe ist `sedov_shock_radii_8runs.gif`; falls vorhanden, wird eine nummerierte Variante gewählt.
- **Nachtrag 2026-12-09:** Auf ausdrückliche Bitte des Nutzers wurde die CPU-Auswertung mit dem obigen Befehl ausgeführt. Das GIF wurde unter `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/sedov_shock_radii_8runs.gif` gespeichert. Keine Simulation und keine GPU-Nutzung.
- **Nachtrag 2026-12-09:** Auf Bitte des Nutzers wurde die Plot-Auswahl auf Cooling-Läufe beschränkt (vier Dichten, jeweils Schure-CIE). Das Skript wurde angepasst und erneut auf CPU ausgeführt. Neue Datei: `Praktikum_Datenzubereitung/sedov_homogeneous_nh_sweep_20261208_retry1/sedov_shock_radii_8runs_1.gif`; die vorherige GIF-Datei blieb erhalten.
- **Nachtrag 2026-12-09:** Auf Wunsch des Nutzers wurden analytische Sedov–Taylor-Schockradien für γ=5/3, E=10⁵¹ erg und n_H=0,1/1/10/100 cm⁻³ ergänzt. Die Referenz setzt ein homogenes adiabatisches Medium voraus und ist daher Vergleichsmaßstab, keine Cooling-Lösung. `py_compile` war erfolgreich; der CPU-Plotlauf erzeugte `sedov_shock_radii_8runs_2.gif`. Vorherige GIFs blieben erhalten.

## 2026-12-09 – Sieben dichteabhängige Boxen für die Schalenbildung vorbereitet

- Für n_H = 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³ wurde jeweils ein homogener, ruhender Schure-CIE-Fall mit der gewünschten Boxseitenlänge L = 4 R_sf vorbereitet. Bei zunächst 128 Zellen pro Achse ergibt sich Δx = 4 R_sf / 128. Das Nutzerbeispiel R_sf = 50 pc ergibt L = 200 pc und Δx = 1,5625 pc.
- Die Startwerte folgen den theoretischen Gl. (7–8) von Kim & Ostriker (2015) bei 10⁵¹ erg. R_sf beträgt 59,44 / 30,24 / 22,60 / 11,50 / 8,59 / 4,37 / 3,27 pc. Die Endzeit ist als Arbeitsannahme doppelt so lang wie die jeweilige Literatur-Schalenbildungszeit. Die analytische adiabatische Front erreicht bis dahin rund 66 % des Abstands zur ersten Boxfläche. Geometrischer Abstand und Endzeiten wurden für alle sieben Fälle geprüft. [Kim & Ostriker (2015)](https://arxiv.org/html/1410.1537)
- Verwendet werden der gesicherte Originalsolver FD-Riemann, CFL 0,1 und implizites Schure-CIE-Cooling. Für das Tanh-Profil wurden als Arbeitsannahme Radius und Glättung bei 3 pc und 1,5625 pc gedeckelt und für kleine Überreste zusätzlich auf R_sf,analytisch/8 und R_sf,analytisch/16 begrenzt. Beide Größen bleiben je Dichte in pc fest, wenn später die Zellzahl geändert wird.
- `run_homogeneous_supernova_sweep.py prepare-scaled` schreibt Anfangszustände und Manifest in `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/`. `--cells` wählt die Zellzahl pro Achse und `--densities` die Fälle. `--reference-manifest` übernimmt gemessene Schalenbildungsradien und -zeiten. Adiabatische Kontrollen können per `--with-adiabatic` ergänzt werden.
- Der neue Diagnosepfad `measure_homogeneous_shell_formation.py` übernimmt den Startzustand und die Numerik aus dem Originalcode. Er speichert zentrale Schnitte, radial gemittelte 3D-Dichte, die Masse über 20.000 K und einen Druckindikator an den Boxflächen. Die Schockposition ist der äußere Dichteabfall. Der Radius beim Maximum der Heißgasmasse wird zusammen mit Zeitpunkt und Zeitintervall im Laufmanifest festgehalten. Der Plotter kann die neuen Daten direkt lesen. Die Auflösungsabhängigkeit der Messung bleibt zu prüfen.
- Die sieben vorbereiteten Zustände wurden mit dem Originalcode auf CPU initialisiert und auf Solver, Cooling, Energie, Gitter und Endzeit geprüft. Synthetische Zustände prüften die 3D-Reduktion, Ghost-Zellen, Radiusbestimmung, Grenzfälle der Schalenbildung sowie das Schreiben und Einlesen der Diagnoseausgabe. Der Fall 50 pc und die Umstellung von 128 auf 256 Zellen wurden mit einem synthetischen Referenzmanifest geprüft. Es wurde keine Zeitintegration und keine GPU-Ausführung gestartet.

## 2026-12-09 – Endzeit des dichteabhängigen Batches auf 1,25 t_sf gesetzt

- Für die erste Runde verwendet der vorbereitete Batch `sedov_scaled_shell_formation_20261209` die geschätzte Schalenbildungszeit aus Gl. (7) von Kim & Ostriker. Für jede Dichte wird die physikalische Endzeit mit `t_end_code = 1,25 t_sf_kyr / (1000 time_unit_Myr)` separat berechnet. Der Faktor 1,25 gilt auch als Standard für `prepare-scaled`.
- Für n_H = 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³ sind die Endzeiten 195,147 / 80,525 / 55,000 / 22,695 / 15,501 / 6,396 / 4,369 kyr. Die analytische adiabatische Front erreicht am Ende in jeder Box rund 54,8 % des Abstands zur ersten Außenfläche. Die Box bleibt bei L = 4 R_sf und Δx = L / N_cells.
- Aktualisiert wurden die Zeitangaben und die davon abgeleiteten analytischen Endradien im Manifest sowie die Laufbeschreibung. Die Umrechnung wurde anhand der physikalischen Zeiteinheit jeder Eingabe-NPZ überprüft. Die Prüfsummen aller sieben Anfangsdateien stimmen überein. Kein Simulationslauf gestartet. Ob das gemessene Maximum der Heißgasmasse im kürzeren Zeitfenster liegt, ist anhand des Diagnosefelds `shell_formation` zu prüfen.

## 2026-12-09 – Sieben dichteabhängige Cooling-Läufe parallel gestartet

- Der Nutzer gab den Parallelstart auf `compgpu1` ausdrücklich frei. Vor dem Start meldete `nvidia-smi` zehn TITAN Xp ohne Compute-Prozesse. Der Batch `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/` enthielt sieben vorbereitete und geprüfte Eingaben sowie keine bestehenden Lauf-Logs oder Ausgaben.
- Start um 11:45:07 Uhr MEZ in der Zellij-Sitzung `codex-chat`, Pane `terminal_3` (`sedov-7-scaled`), über `run_homogeneous_supernova_sweep run` mit `--max-parallel 7`. Für n_H = 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³ wählte `autocvd` die GPUs 3 / 4 / 5 / 6 / 7 / 8 / 9. Die Prozesse verwenden `JAX_PLATFORMS=cuda,cpu`.
- Die nominale Einbringung wurde wie vom Nutzer gewünscht aus dem vorbereiteten Manifest übernommen. In derselben Dichtefolge betragen die Radien 3,000 / 3,000 / 2,825 / 1,437 / 1,074 / 0,546 / 0,408 pc. Jeder Fall verwendet 10⁵¹ erg, ein 128³-Gitter, Boxseitenlänge 4 R_sf, Endzeit 1,25 t_sf, CFL 0,1 und implizites Schure-CIE-Cooling. Der Originalsolver wird über den Diagnosepfad für 3D-Heißgasmasse und Schockposition aufgerufen.
- Bei der Startkontrolle hatten alle sieben Fälle die Zeitintegration begonnen und weitere Zeitschritte protokolliert. Der Fall bei 0,1 cm⁻³ stand bei 0,2 %, die übrigen bei 0,5 %. Bei einer frühen Messung lagen die GPUs 3 bis 9 bei 99–100 % Last und rund 2.493 MiB belegtem Speicher je GPU. Der Abschlussstatus und die gemessenen Schalenbildungsradien stehen noch aus.

## 2026-12-09 – Vorläufiges Schockradius-GIF aus sechs abgeschlossenen Läufen erstellt

- **Ziel:** Die bereits abgeschlossenen Läufe des Batchs `sedov_scaled_shell_formation_20261209` während des noch laufenden Falls bei 0,1 cm⁻³ visualisieren.
- **Eingaben:** Die sechs als `complete` markierten NPZ-Ausgaben für n_H = 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³; 128³-Gitter, Cooling. Der 0,1-cm⁻³-Fall war während der Erstellung laut Manifest noch `running` und wurde ausgelassen.
- **Methode:** `plot_homogeneous_shock_radii.py` las die gespeicherten radialen 3D-Dichteprofile und markierte die im Manifest gemessenen Schalenbildungszeitpunkte. Für diese sechs Fälle sind die Zeiten 39,60 / 26,60 / 10,22 / 6,85 / 2,45 / 1,64 kyr und die Radien 25,51 / 18,36 / 9,34 / 6,98 / 3,28 / 2,45 pc. Analytische adiabatische Sedov–Taylor-Kurven sind als Referenz enthalten.
- **Ergebnisdatei:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/sedov_shock_radii_scaled_completed6.gif` (1,2 MiB). Das GIF wurde neu angelegt; keine bestehende GIF-Datei wurde überschrieben.
- **Prüfung:** Der CPU-Plotlauf wurde erfolgreich beendet. Es wurden nur vorhandene NPZ-Daten gelesen; keine Simulation und keine GPU-Auswertung gestartet. Nach der GIF-Erstellung stand der 0,1-cm⁻³-Fall weiterhin auf `running` (Logfortschritt 84,5 %); das Manifest wurde nicht verändert.
- **Einschränkung / nächster Schritt:** Das GIF ist ein Zwischenstand ohne 0,1 cm⁻³. Nach dessen erfolgreichem Abschluss kann ein vollständiges GIF aus allen sieben Läufen erstellt werden; die visuelle Darstellung ersetzt keine unabhängige Validierung der Schockmessung.

## 2026-12-09 – Folgebatch mit 2,5-facher Sedov–Taylor-Schalenbildungszeit vorbereitet

- **Entscheidung:** Auf Wunsch des Nutzers wird für den Folgebatch statt `1,25 t_sf` das Zeitfenster `2,5 t_sf` verwendet. Der Faktor bezieht sich auf die analytische Schalenbildungszeit nach Kim & Ostriker (2015), Gl. (7–8). Gewählt wurde 2,5 statt 2,0, um mehr Entwicklung nach der erwarteten Schalenbildung abzudecken.
- **Geometrieprüfung:** Bei unverändertem Boxfaktor `L = 4 R_sf` wächst der analytische adiabatische Sedov–Taylor-Radius gegenüber 1,25 `t_sf` mit `t^0,4`; für 2,5 `t_sf` ergibt sich rechnerisch rund 72 % des Abstands zur Boxfläche. Die Vorbereitung prüft zusätzlich mindestens eine Zellbreite Abstand.
- **Vorbereiteter Batch:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x/manifest.json` enthält sieben Zustände für 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³, jeweils 128³ Zellen. Endzeiten: 390,295 / 161,049 / 110,000 / 45,390 / 31,002 / 12,793 / 8,738 kyr. Die Literaturreferenzen wurden einheitlich weiterverwendet; die noch fehlende Messung des 0,1-cm⁻³-Erstlaufs ist daher keine Mischreferenz in diesem Batch.
- **Code und Dokumentation:** Der Standard `SCALED_END_TIME_FACTOR` wurde auf 2,5 gesetzt. README und AGENTS halten fest, dass der ursprüngliche Batch bei 1,25 bleibt und ein separater Folgebatch vorbereitet wurde.
- **Prüfung:** `prepare-scaled` wurde mit `JAX_PLATFORMS=cpu` erfolgreich ausgeführt; alle sieben Eingabe-NPZ und das Manifest wurden angelegt. Es wurde keine Zeitintegration und keine GPU-Ausführung gestartet. Der Erstbatch lief während der letzten Statusprüfung bei 0,1 cm⁻³ noch und sein Log zeigte 90,5 %; das Pane wurde nicht geschlossen.
- **Nächster Schritt:** Der Nutzer prüft das Manifest und startet den vorbereiteten Folgebatch manuell nach Abschluss bzw. Freigabe der benötigten GPUs. Der dokumentierte Startbefehl steht in `Praktikum_Datenzubereitung/README.md`.

## 2026-12-09 – 2,5-facher Sedov–Taylor-Folgebatch gestartet

- **Freigabe:** Der Nutzer bestätigte ausdrücklich, dass GPU 3 wieder frei sei und gab den parallelen Start der neuen 2,5-`t_sf`-Läufe frei.
- **Start:** 09.12.2026, 12:37:56 UTC (13:37:56 MEZ), auf `compgpu1` mit `run_homogeneous_supernova_sweep run ..._2p5x --max-parallel 7`.
- **GPU-Zuteilung:** `autocvd` wählte GPUs 3 / 4 / 5 / 6 / 7 / 8 / 9 für n_H = 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³. Alle sieben Manifeststatus wurden auf `running` gesetzt. Die Logs zeigten zunächst die ersten Zeitschritte und bei der Folgeprüfung Fortschritte von 0,1 bis 0,5 %, ohne Fehlermeldungen.
- **Ausgaben:** Manifest und Logs befinden sich unter `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x/`. Der Erstbatch bleibt separat und abgeschlossen. Kein Checkpoint oder Ergebnis wurde überschrieben.
- **Nächster Schritt:** Status und Messwerte ausschließlich aus dem neuen Batchmanifest und den Einzellogs ermitteln. Keine weiteren Läufe starten, solange diese Jobs laufen.

## 2026-12-09 – Vorläufigen Auswerteplan für Schock- und Endradien besprochen

- **Ziel des Nutzers:** Aus den Schockradius-Zeitreihen der sieben Dichten ein GIF mit Einzelzeitpunkten, analytischer Sedov–Taylor-Referenz und angepassten Kurven erstellen; daraus einen End- bzw. Stallaradius je Dichte und eine Dichte-zu-Radius-Beziehung zur Wahl der Zellweite ableiten.
- **Vorschlag, noch nicht als Auswertemethode festgelegt:** Frühe adiabatische Entwicklung separat gegen (R\propto t^{2/5}) prüfen. Die radiative Entwicklung nicht mit demselben Sedov–Taylor-Potenzgesetz fitten: idealisierte Modelle verwenden in späteren Phasen andere Exponenten, etwa (2/7) bzw. (1/4) ([Kim et al. 2015](https://doi.org/10.1088/0004-637X/802/2/99); [Cioffi, McKee & Bertschinger 1988](https://adsabs.harvard.edu/pdf/1988ApJ...334..252C)).
- **Offene physikalische Definition:** In einem homogenen Medium muss eine radiative Schale nicht gegen einen endlichen konstanten Radius konvergieren. Eine operative Fade-/Stallgrenze kann über (v_\mathrm{shock}\) nahe der Umgebungsschallgeschwindigkeit definiert werden; ein saturierender Fit mit (R_\infty) ist als zusätzliche Beschreibung nur gerechtfertigt, falls die berechneten Zeitreihen im simulierten Fenster tatsächlich abflachen ([Kim et al. 2015](https://doi.org/10.1088/0004-637X/802/2/99)).
- **Vorgesehene Folgeschritte:** (1) Radius-Zeit-GIF mit Punkten je Snapshot und analytischer Referenz; (2) Fit und Unsicherheit pro Dichte, dann Radius bei klar definierter Fade-Grenze oder begründetem Plateau; (3) Log-Log-Trend bzw. Interpolation von Radius über Dichte, zunächst ohne Extrapolation außerhalb 0,1–100 cm⁻³; (4) bei Boxfaktor (f=3) oder 4 (\Delta x=fR_\mathrm{final}/128). Das ergibt 128/f Zellen pro Radius; die Boxfläche liegt bei (fR_\mathrm{final}/2).
- **Weitere offene Kontrolle:** Der Einbringungsradius und seine Glättung müssen gegenüber der neuen dichteabhängigen Zellweite separat festgelegt werden; sonst kann sich neben der Auflösung auch das numerische Anfangsprofil ändern. Der gewählte Endradiusbegriff, ein Plateau-Fit und Boxfaktor 3 vs. 4 bleiben mit der Forschungsgruppe abzustimmen.

## 2026-12-09 – Begriff des finalen Radius präzisiert

- Der Nutzer meint mit „finalem Radius“ den Stallradius, an dem sich die Explosion nicht mehr weiter ausbreitet. Die Auswertung soll daher nicht bloß den Radius bei Schalenbildung bestimmen.
- Für die Messung wird aus der Schockradius-Zeitreihe eine späte Ausbreitungsrate (dR_\mathrm{shock}/dt) bestimmt. Eine endliche numerische Schwelle dafür, wann die Ausbreitung als beendet gilt, ist noch festzulegen; exakt null Geschwindigkeit wird aus diskreten Snapshots nicht vorausgesetzt. Falls der 2,5-`t_sf`-Lauf diese späte Phase nicht erreicht, ist eine Laufzeitverlängerung nötig, bevor ein Stallradius berichtet wird.

## 2026-12-09 – Gemeinsame Projektübergabe für Claude und Codex

- **Ziel:** Der Nutzer möchte Claude parallel zu Codex verwenden und verlangt einen kopierbaren Überblick über den Projektstand sowie fortlaufende Dokumentation, damit beide Assistenten auf demselben Stand arbeiten.
- **Ausgangslage:** `CLAUDE.md` verweist auf `AGENTS.md`; `KONTEXT_FUER_NEUEN_CHAT.md` enthält bereits eine Zusammenfassung vom 09.12.2026. Die maßgeblichen Detailquellen sind `AGENTS.md`, `ARBEITSPROTOKOLL.md`, `Praktikum_Datenzubereitung/README.md` und die Batchmanifeste. Im Git-Status bestanden bereits mehrere Nutzeränderungen und unversionierte Ergebnisordner; diese wurden nicht verändert.
- **Änderung:** `AGENTS.md` ergänzt um Regeln zur gemeinsamen Projektquelle, chronologischen Protokollierung, Aktualisierung der Übergabe, Erhaltung fremder Änderungen und Trennung von Fakten/Annahmen/offenen Punkten. `KONTEXT_FUER_NEUEN_CHAT.md` um dieselbe gemeinsame Arbeitsregel ergänzt.
- **Prüfung:** Markdown-Dateien und aktuelle Protokolleinträge gelesen. Keine Simulation, GPU-Nutzung, externe Nachricht oder Ergebnisdateiänderung ausgeführt.
- **Nächster Schritt:** Künftige wesentliche Arbeiten zeitnah in `ARBEITSPROTOKOLL.md` dokumentieren und den Kurzkontext aktualisieren, wenn sich der aktuelle Stand oder nächste Schritte ändern.

## 2026-12-09 – `CLAUDE.md` per `/init` um technische Orientierung ergänzt

- **Ziel:** Der Nutzer bat, die vorhandene `CLAUDE.md` zu initialisieren und dabei die erste Zeile `@AGENTS.md` beizubehalten.
- **Änderung:** `CLAUDE.md` behält `@AGENTS.md` als erste Zeile. Ergänzt wurden Einstiegsreihenfolge der Projektquellen, Interpreter und Startweise per `-m` aus dem Hauptverzeichnis, CPU-/GPU-Umgebungsvariablen, gefahrlos prüfbare Dry-Run-/Prepare-Pfade, die Zweiphasen-Architektur (Medium → Supernova), die Runner-Skripte, der Hinweis, dass `run_homogeneous_supernova_sweep.py` den gesicherten Originalcode unter `.venv/mach-sweep-original/` aufruft, sowie Ausgabekonventionen. Regeln aus `AGENTS.md` wurden nicht dupliziert.
- **Prüfung:** README, Kontextdatei, Requirements und Modulköpfe gelesen. Keine Simulation, GPU-Nutzung oder Änderung an Ergebnisdateien.

## 2026-12-09 – Einbringungsradius und Glättung auf Zellen umgestellt (Claude)

- **Entscheidung des Nutzers:** Die Supernova wird nominal über eine feste Zellzahl eingebracht, nicht über einen festen pc-Radius. Die bisherige Arbeitsannahme `min(3 pc, R_sf/8)` entfällt; es gilt nur noch `R_sf/8`. Begründung des Nutzers: Der Solver rechnet in Zellen, daher soll der Diskretisierungsfehler des Anfangsprofils für alle Dichten gleich sein.
- **Herleitung:** Bei `L = 4 R_sf` und 128 Zellen ist `Δx = R_sf/32`; 4 Zellen = `R_sf/8`, 2 Zellen Glättung = `R_sf/16`. Das Setup ist damit über die Dichten geometrisch selbstähnlich. **Annahme/Einschränkung:** Gleiche Zellzahl bedeutet gleichen Profil-Diskretisierungsfehler, aber nicht automatisch identische Gesamtfehler, da Umgebungstemperatur (10⁴ K) und Kühlkurve nicht mit R_sf skalieren.
- **Befund an den bestehenden Batches (aus den Manifesten):** In `sedov_scaled_shell_formation_20261209` und `..._2p5x` griff die 3-pc-Obergrenze bei 0,1 cm⁻³ (3 pc = 1,6 Zellen, Glättung 0,84 Zellen) und 0,5 cm⁻³ (3,2 Zellen, Glättung 1,65 Zellen). Ab 1 cm⁻³ entsprachen die Läufe bereits 4 bzw. 2 Zellen. Die vorhandenen Ergebnisse wurden nicht verändert.
- **Codeänderung:** `Praktikum_Datenzubereitung/run_homogeneous_supernova_sweep.py`: `prepare-scaled` hat neue Optionen `--injection-cells` (Standard 4) und `--smoothing-cells` (Standard 2), keine pc-Obergrenze mehr; das Manifest speichert die Regel unter `injection_rule`; Prüfung, dass der Einbringungsradius kleiner als R_sf bleibt. Hinweis im Code und in der README: Bei Gitterstudien mit anderem `--cells` die Zellzahlen proportional anpassen, wenn die pc-Größe konstant bleiben soll.
- **Prüfung (CPU, `JAX_PLATFORMS=cpu`):** Für 1 / 5 / 10 / 50 / 100 cm⁻³ liefert die neue Regel bitgenau dieselben Werte (Box, Dauer, `explosion_radius_code`, `smoothing_cells`) wie das Manifest des 2,5-`t_sf`-Batches. Für 0,1 cm⁻³ ändert sich der Radius von 3,000 auf 7,431 pc, für 0,5 cm⁻³ von 3,000 auf 3,780 pc.
- **Vorbereitet, nicht gestartet:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/` mit n_H = 0,1 und 0,5 cm⁻³, 128³, `L = 4 R_sf` (Kim & Ostriker 2015), `2,5 t_sf` (390,29 / 161,05 kyr), 4 Zellen Radius, 2 Zellen Glättung, implizites Schure-CIE-Cooling, CFL 0,1, 120 Snapshots. Ein separater 1,25-`t_sf`-Batch wurde nicht vorbereitet, weil das 2,5-`t_sf`-Fenster den Zeitraum einschließt (bei halber Snapshot-Dichte) – **offen**, ob zusätzlich gewünscht.
- **Laufstatus zum Zeitpunkt des Eintrags:** Erster Batch (1,25 `t_sf`): alle 7 Fälle laut Manifest `complete`. 2,5-`t_sf`-Batch: 6 von 7 `complete`, 0,1 cm⁻³ läuft noch (Log ~47 %). Dieser Lauf (alte 3-pc-Regel) wird nicht abgebrochen und dient als Vergleich zum Einfluss des Einbringungsradius.
- **Nächste Schritte:** Nutzer startet den neuen Batch nach GPU-Freigabe; danach Schockradius-Zeitreihen alt/neu für 0,1 und 0,5 cm⁻³ vergleichen. Wahl 3 vs. 4 Zellen ggf. mit der Forschungsgruppe abstimmen.


## 2026-12-09 – Wiederholung 0,1 / 0,5 cm⁻³ mit 4-Zellen-Einbringung gestartet (Claude)

- **Freigabe:** Der Nutzer gab den Start der beiden vorbereiteten Läufe ausdrücklich frei und gab an, dass alle GPUs außer GPU 3 frei sind (GPU 3: laufender 0,1-cm⁻³-Fall des `..._2p5x`-Batches).
- **Start:** 09.12.2026, 14:47:59 UTC (15:47:59 MEZ), auf `compgpu1` mit `run_homogeneous_supernova_sweep run Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells`, losgelöst von der Chat-Sitzung per `setsid nohup` (kein Zellij-Pane). Runner-Ausgabe: `batch_runner.log` im Batchordner.
- **GPU-Zuteilung (`autocvd`):** n_H = 0,1 cm⁻³ → GPU 8, n_H = 0,5 cm⁻³ → GPU 9. Manifeststatus beider Fälle `running`.
- **Parameter:** wie im vorherigen Eintrag (128³, `L = 4 R_sf`, `2,5 t_sf`, Radius 4 Zellen, Glättung 2 Zellen, implizites Schure-CIE-Cooling, CFL 0,1, 120 Snapshots).
- **Erste Prüfung:** Beide Logs zeigen Initialisierung und erste Zeitschritte ohne Fehlermeldung. Laufzeit und Ergebnis: offen.
- **Nächster Schritt:** Status über Manifest und Einzellogs prüfen; Fälle nicht erneut starten. Nach Abschluss Schockradius-Zeitreihen alter (3 pc) und neuer (4 Zellen) Einbringung für 0,1 und 0,5 cm⁻³ vergleichen.

## 2026-12-09 – Alter 0,1-cm⁻³-Lauf (3-pc-Einbringung, 2,5 t_sf) abgebrochen; kein Neustart (Claude)

- **Befund:** Der Fall `nh0p1_schure` in `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x/` (GPU 3, Start 13:37 MEZ, Zellij `codex-chat`/`terminal_3`) endete um 16:30:36 MEZ bei 93 % (t = 0,018158 von 0,0195224 Codeeinheiten). Runner- und Simulationsprozess existierten nicht mehr, GPU 3 war leer, das Log endet ohne Traceback, eine Ausgabedatei `nh0p1_schure_supernova.npz` wurde nicht geschrieben. Das Manifest stand noch auf `running`, weil auch der Runner beendet war.
- **Interpretation (Annahme):** Externe Beendigung, vermutlich Schließen des Zellij-Panes bzw. Strg+C; die Ursache ist aus den Dateien nicht belegbar. Claude hat den Prozess nicht beendet.
- **Entscheidung des Nutzers:** Kein Neustart, da die Dichte 0,1 cm⁻³ ohnehin mit der neuen 4-Zellen-Einbringung in `..._2p5x_inj4cells` gerechnet wird.
- **Änderung:** Im Manifest Status des Falls auf `aborted` gesetzt, mit `finish_utc` (letzte Logänderung) und Diagnosetext; Log und übrige Dateien unverändert. Sicherung des vorherigen Manifests nur temporär im Scratch-Verzeichnis der Sitzung.
- **Folge:** Der 2,5-`t_sf`-Batch mit alter Einbringungsregel hat 6/7 gültige Fälle (0,5–100 cm⁻³). Ein Vergleich alter (3 pc) und neuer (4 Zellen) Einbringung bei 0,1 cm⁻³ ist nur bis 1,25 `t_sf` über den ersten Batch `sedov_scaled_shell_formation_20261209` möglich; bei 0,5 cm⁻³ über das volle 2,5-`t_sf`-Fenster.
- **Hinweis für künftige Läufe:** Lange Läufe losgelöst (`setsid nohup`) oder in einem Pane starten, das nicht versehentlich geschlossen wird.

## 2026-12-09 – Schockradius-GIFs aus den abgeschlossenen Läufen erstellt (Claude)

- **Ziel:** Radius-Zeit-GIFs im Stil von `sedov_shock_radii_scaled_completed6.gif` aus allen abgeschlossenen Läufen.
- **Methode:** Unverändertes `plot_homogeneous_shock_radii.py` (radiale 3D-Dichteprofile, Punkt = gemessene Schalenbildung, gestrichelt = analytische adiabatische Sedov–Taylor-Kurve), CPU (`JAX_PLATFORMS=cpu`, `MPLBACKEND=Agg`), keine GPU.
- **Ergebnisdateien (neu, nichts überschrieben):**
  - `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209/sedov_shock_radii_scaled.gif` – alle 7 Läufe (0,1–100 cm⁻³, 1,25 `t_sf`, alte Einbringungsregel).
  - `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x/sedov_shock_radii_scaled_completed6.gif` – 6 Läufe (0,5–100 cm⁻³, 2,5 `t_sf`). Der abgebrochene 0,1-Fall fehlt; da das Originalskript bei nicht abgeschlossenen Fällen abbricht, wurde ihm eine gefilterte Manifestkopie mit Symlinks auf die NPZ-Dateien aus einem temporären Verzeichnis übergeben (Batchmanifest unverändert).
- **Verworfener Ansatz:** Eine Erweiterung des Plotskripts (`--skip-incomplete`, `--log-axes`) wurde auf Wunsch des Nutzers zurückgenommen; das Skript ist wieder im Originalzustand. Ein dabei abgebrochener Plotlauf hinterließ eine leere 0-Byte-GIF-Datei, die vor dem neuen Lauf entfernt wurde.
- **Nächster Schritt:** Nutzer sichtet die GIFs. Nach Abschluss von `..._2p5x_inj4cells` können die 0,1- und 0,5-cm⁻³-Läufe mit 4-Zellen-Einbringung ergänzt werden.

## 2026-12-09 – Prüfung: Weicht die Schalenbildung wegen unterschiedlicher Definition von Kim & Ostriker (2015) ab? (Claude)

- **Ausgangsfrage:** Gemessene `t_sf` liegen bei ~50–65 %, `R_sf` bei ~75–85 % der Literaturwerte. Vermutung (Claude): andere Definition der Schalenbildung.
- **Quelle:** Kim & Ostriker (2015), ApJ 802, 99, arXiv:1410.1537 (ar5iv-Text, Abschnitte 1–5 gelesen). Numerische Definition (Abschn. 4.1): `t_sf` = Zeitpunkt des Maximums der Heißgasmasse; Heißgas `T > 2·10⁴ K` (Abschn. 3). Schalenradius = massengewichteter mittlerer Radius des Schalengases (`T < 2·10⁴ K`, `v_r > 1 km/s`). Gl. 7–8 sind die *analytischen* Abschätzungen (44 kyr n^-0,55; 22,6 pc n^-0,42); die *numerischen* 3D-Fits für homogenes Medium sind Gl. 22–23: `t_sf = 40 kyr n^-0,59`, `r_sf = 22,1 pc n^-0,43`. Kühlung dort: Sutherland & Dopita (CIE, solar) über 10⁴ K; Temperatur im Code `T = P/(1,1 n_H k_B)` (neutrale Formel, auch für ionisiertes Gas).
- **Ergebnis zur Zeitdefinition: Vermutung widerlegt.** `measure_homogeneous_shell_formation.py` verwendet dieselbe Definition (Maximum der Masse mit `T > 2·10⁴ K`).
- **Radius:** Unsere Messung nimmt die äußere Dichtekante (Schockfront), KO15 den massengewichteten Schalenradius. Unsere Definition sollte eher *größere* Werte liefern, erklärt die kleineren Radien also nicht. Die Radienabweichung folgt vollständig aus der früheren Schalenbildung: `R/R_lit ≈ (t/t_lit)^0,4` (Sedov–Taylor), z. B. bei 1 cm⁻³ 0,81 gegen 0,82.
- **Vergleich mit den numerischen KO15-Fits (Gl. 22–23), erster Batch:** `t/t_num` = 0,64 / 0,66 / 0,66 / 0,66 / 0,67 / 0,62 / 0,62 und `R/R_num` = 0,84 / 0,86 / 0,83 / 0,84 / 0,85 / 0,80 / 0,80 für 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³. Die Abweichung ist also ein nahezu dichteunabhängiger Faktor ≈ 0,65 in der Zeit.
- **Neue Vermutung (nicht geprüft):** Ein konstanter Faktor deutet auf eine Konventions- oder Kühlungsdifferenz hin. Astronomix berechnet die Temperatur vollionisiert mit `μ ≈ 0,6`, KO15 mit `T = P/(1,1 n_H k_B)` (entspricht `μ ≈ 1,27`). Bei gleichem `P/ρ` ist unsere Temperatur damit etwa halb so groß; im Bereich 10⁵–10⁷ K ist Λ(T) dort größer, die Kühlung also schneller. Zusätzlich unterscheiden sich die Kühltabellen (Schure 2009 gegen Sutherland & Dopita 1993). Auflösungseffekte lassen sich mit diesen Daten nicht abgrenzen, da Δx/R_sf für alle Dichten gleich ist.
- **Mögliche Prüfung (offen, Freigabe nötig):** Einzellauf bei einer Dichte mit KO15-Temperaturkonvention bzw. Vergleich der Kühlraten beider Tabellen bei gleichem `P/ρ`; Gitterstudie (z. B. 256³) bei einer Dichte. Bis dahin für die Boxdimensionierung entweder gemessene Werte (`--reference-manifest`) oder Literaturwerte bewusst wählen und begründen – **mit Forschungsgruppe abstimmen**.
- Keine Simulation und keine GPU verwendet.

## 2026-12-09 – Idee für später: Sedov–Taylor-Referenz mit Cooling; Befund zur Stufenform der Radiuskurven (Claude)

- **Vorgemerkt (Nutzer: „vielleicht in Zukunft“), nicht umgesetzt:** Referenzkurve für die radiative Phase. Optionen: (1) halbanalytisches Phasenmodell Sedov–Taylor → pressure-driven snowplow (R ∝ t^(2/7)) → momentum-conserving snowplow (R ∝ t^(1/4)), z. B. Fitformel nach Cioffi, McKee & Bertschinger (1988) – Koeffizienten vor Verwendung im Paper prüfen; (2) Dünnschalen-ODE mit Kühlung des heißen Inneren; (3) 1D-Kugelsimulation mit identischer Kühltabelle und Temperaturkonvention als Referenz, die auch die konstante Abweichung von ~0,65·t_sf gegenüber KO15 (Gl. 22) einordnen könnte. Ob `Supernovae_1D.py` Cooling unterstützt: offen.
- **Befund Stufenform (CPU-Auswertung der NPZ-Daten des 2,5-`t_sf`-Batches):** Die gespeicherten Schockradien sind exakt ganzzahlige Vielfache der Zellbreite (`shock_radii` gibt Zellkanten zurück). Bei 120 Snapshots gibt es pro Dichte nur 29–31 verschiedene Radiuswerte. Die Stufen stammen also aus der Messung, nicht aus der Darstellung; auch reine Punkte zeigen Plateaus. Messunsicherheit etwa ±Δx/2.
- **Lokale log-log-Steigungen (lineare Fits):** vor `t_sf` (nur R > 8 Δx) 0,36–0,40, nach 1,3 `t_sf` einheitlich 0,27 für 0,5–100 cm⁻³. Das ist nahe an Sedov–Taylor (0,4) bzw. PDS (2/7 ≈ 0,286). Bis 2,5 `t_sf` ist kein Abflachen zu einem Stallradius erkennbar (vorläufige Interpretation).
- **Nächster Schritt (Wunsch des Nutzers):** Darstellung nur als Punkte je Snapshot plus angepasste Kurve; Wahl der Fitfunktion offen (Vorschlag: geglättet gebrochenes Potenzgesetz).

## 2026-12-09 – Neues Skript: Schockradien als Punkte mit Fit eines gebrochenen Potenzgesetzes (Claude)

- **Ziel (Nutzer):** Statt stufiger Linien nur die Punkte der berechneten Snapshots zeigen und eine Kurve anpassen. `plot_homogeneous_shock_radii.py` bleibt unverändert.
- **Neue Datei:** `Praktikum_Datenzubereitung/fit_shock_radii.py`. Modell: `R(t) = A (t/t_b)^a1 [1 + (t/t_b)^s]^((a2−a1)/s)` mit fester Glättung `s = 5`; frei: `A`, `t_b`, `a1`, `a2`. Fit in log R mit `scipy.optimize.curve_fit`, Unsicherheit je Punkt `Δx/√12` (Standardabweichung der Rundung auf Zellkanten), `absolute_sigma=True`. Punkte unter 6 Zellen Radius werden nicht gefittet (betraf hier höchstens den ersten Punkt). Nur `complete`-Fälle mit Cooling; andere werden übersprungen. Ausgaben je Batch: GIF (gleiche Achsen, Farben und adiabatische Sedov–Taylor-Referenzen wie das bisherige GIF), PNG des Endbildes und JSON mit allen Fitparametern; keine Überschreibung (automatische Nummerierung).
- **Ausgeführt (CPU, keine GPU):** für `sedov_scaled_shell_formation_20261209` (7 Läufe) und `..._2p5x` (6 Läufe, 0,1 cm⁻³ `aborted` übersprungen). Ergebnisdateien jeweils `sedov_shock_radii_points_fit.gif/.png` und `sedov_shock_radii_points_fit_parameters.json` im Batchordner.
- **Ergebnisse 2,5 `t_sf` (0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³):** `t_b` = 30,0 / 24,0 / 9,72 / 6,24 / 2,40 / 1,58 kyr (gemessenes `t_sf`: 38,9 / 26,6 / 10,2 / 6,72 / 2,45 / 1,60 kyr); `a1` = 0,416 / 0,383 / 0,383 / 0,390 / 0,390 / 0,391 (±0,006–0,008); `a2` = 0,263 / 0,261 / 0,260 / 0,262 / 0,263 / 0,263 (±0,003); χ²_red = 1,0–1,6.
- **Ergebnisse 1,25 `t_sf` (0,1–100 cm⁻³):** `a1` = 0,383–0,389; `a2` = 0,220–0,235 (±0,01); `t_b` liegt 0–20 % über dem gemessenen `t_sf`; χ²_red = 1,2–1,6.
- **Vorsichtige Interpretation:** Die frühe Steigung liegt knapp unter Sedov–Taylor (0,4), die späte im 2,5-`t_sf`-Fenster einheitlich bei ≈ 0,26, etwas unter PDS (2/7 ≈ 0,286). Im kurzen 1,25-`t_sf`-Fenster ist `a2` schlechter bestimmt und kleiner (≈ 0,23), weil kaum Punkte nach dem Knick liegen; für die späte Phase ist der 2,5-`t_sf`-Batch maßgeblich. `t_b` ist ein Fitparameter des Übergangs und nicht identisch mit der Heißgasmassen-Definition von `t_sf`; bei 0,5 cm⁻³ (alte 3-pc-Einbringung = 3,2 Zellen) weicht er am stärksten ab. Die Parameterfehler unterschätzen vermutlich die wahre Unsicherheit, weil die Rundungsfehler benachbarter Punkte korreliert sind. Kein Abflachen zu einem Stallradius im Fenster erkennbar.
- **Nächste Schritte:** Nach Abschluss von `..._2p5x_inj4cells` das Skript auch dort anwenden und 0,1 / 0,5 cm⁻³ zwischen alter und neuer Einbringung vergleichen.

## 2026-12-09 – 4-Zellen-Wiederholungsläufe abgeschlossen; kombiniertes Punkte-Fit-GIF (Claude)

- **Laufstatus `..._2p5x_inj4cells`:** Beide Fälle `complete` (Returncode 0), Ende 17:01:34 MEZ (0,1 cm⁻³, GPU 8) und 17:01:47 MEZ (0,5 cm⁻³, GPU 9), Laufzeit je ≈ 1 h 14 min; Boxrand ungestört; Ergebnisprüfung bestanden.
- **Gemessene Schalenbildung (Heißgasmassen-Maximum):** 0,1 cm⁻³: `t_sf` = 100,86 kyr, `R_sf` = 50,16 pc (alte 3-pc-Einbringung im 1,25-`t_sf`-Batch: 99,20 kyr, 50,16 pc). 0,5 cm⁻³: 38,95 kyr, 24,57 pc (alt, 2,5 `t_sf`: 38,93 kyr, 24,57 pc). Die Umstellung der Einbringung auf 4 Zellen ändert die gemessene Schalenbildung damit kaum (≤ 2 % in der Zeit, Radius gleich auf Zellgenauigkeit). Vorläufig: Der Einbringungsradius ist für diese Größen unkritisch, solange er klein gegen `R_sf` bleibt.
- **Skriptänderung `fit_shock_radii.py`:** `--data-dir` akzeptiert mehrere Ordner; ein später genannter Ordner ersetzt Fälle gleicher Dichte (Herkunft, Einbringungsradius in pc und Zellen werden in der Parameterdatei gespeichert; Abbruch bei unterschiedlichen Explosionsenergien). Die Legende enthält jetzt die Fitformel `R(t) = A (t/t_b)^a1 [1 + (t/t_b)^s]^((a2−a1)/s), s = 5`, und steht unten rechts (sonst Überdeckung des Zeitstempels; ein erster Ausgabeversuch mit verdecktem Zeitstempel wurde gelöscht und neu erzeugt).
- **Kombiniertes GIF (Nutzerwunsch: neue Läufe ersetzen den alten):** Quelle `..._2p5x` (0,5–100 cm⁻³) mit Ersatz von 0,1 und 0,5 cm⁻³ durch `..._2p5x_inj4cells`. Dateien: `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells.gif`, `.png` und `_parameters.json`. Ältere GIFs und Ergebnisse wurden nicht verändert. **Hinweis:** 1–100 cm⁻³ stammen aus `..._2p5x`; sie waren bereits mit 4 Zellen / 2 Zellen Glättung gerechnet, das kombinierte Bild ist damit einheitlich nach der neuen Regel.
- **Fitergebnisse (0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³):** `t_b` = 79,4 / 35,0 / 24,0 / 9,72 / 6,24 / 2,40 / 1,58 kyr; `a1` = 0,392 / 0,383 / 0,383 / 0,383 / 0,390 / 0,390 / 0,391 (±0,006–0,007); `a2` = 0,264 / 0,262 / 0,261 / 0,260 / 0,262 / 0,263 / 0,263 (±0,003); χ²_red = 1,5–1,6. Mit 4-Zellen-Einbringung ist `a1` bei 0,5 cm⁻³ jetzt konsistent mit den übrigen Dichten (vorher 0,416). Bei 0,1 cm⁻³ liegt `t_b` ≈ 0,79 `t_sf` (übrige 0,9–1,0); Ursache offen (Fit-Übergangsparameter, nicht identisch mit der Heißgasdefinition).
- CPU-Auswertung, keine GPU.

## 2026-12-09 – Versionierung: Manifeste und Bilder der homogenen Läufe (Claude)

- **Entscheidung des Nutzers:** Claude committet und pusht künftig nach jedem abgeschlossenen Arbeitsschritt (Repository öffentlich auf GitHub). Große Simulationsdaten (NPZ, teils > 1 GB; GitHub-Grenze 100 MB) und themenfremde Dateien (ältere Pilotskripte, Setup-PDFs, SILCC-Paper, November-GIF-Ordner) werden auf Nutzerwunsch nicht versioniert.
- **Versioniert:** Für `sedov_homogeneous_nh_sweep_20261208`, `..._retry1`, `sedov_scaled_shell_formation_20261209`, `..._2p5x` und `..._2p5x_inj4cells` jeweils `manifest.json` sowie alle vorhandenen GIF/PNG-Bilder und Fitparameter-JSONs. NPZ-Dateien und Logs bleiben lokal.

## 2026-12-09 – PDF des letzten GIF-Bildes (Claude)

- **Ziel (Nutzer):** Der Plot am letzten Zeitschritt des kombinierten Punkte-Fit-GIFs als PDF.
- **Änderung `fit_shock_radii.py`:** Neue Option `--final-pdf-only` speichert nur das letzte Animationsbild (`t = max_time`, identisch mit dem letzten GIF-Frame) als Vektor-PDF; im Normalmodus wird das PDF zusätzlich zu GIF/PNG/JSON geschrieben. Ein Namensfehler (PDF erhielt das Suffix `_1`, weil der Name vom bereits vorhandenen GIF abgeleitet wurde) wurde behoben und die betroffene, gerade erzeugte Datei umbenannt.
- **Ergebnis:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells.pdf` (40 KB, t = 390,3 kyr; gleiche Daten und Fits wie das GIF). CPU, keine GPU.

## 2026-12-09 – Fitkurven bis 2 Myr extrapoliert (Claude)

- **Ziel (Nutzer):** Zusätzlicher Plot, in dem die Fitkurven des kombinierten 2,5-`t_sf`-Datensatzes (4-Zellen-Einbringung) bis t = 2 Myr weiterlaufen.
- **Änderung `fit_shock_radii.py`:** Option `--extrapolate-to-kyr`; die Fitkurve ist im Datenbereich durchgezogen, danach gepunktet („Fit extrapoliert (ohne Daten)“). Achsen und Sedov–Taylor-Referenzen reichen bis zur Extrapolationszeit. Kombinierbar mit `--final-pdf-only`.
- **Ergebnis:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells_extrap2Myr.pdf` (CPU, keine GPU). Gleiche Fitparameter wie im GIF.
- **Extrapolierte Werte bei 2 Myr (0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³):** 109,9 / 70,2 / 57,8 / 36,8 / 30,5 / 19,6 / 16,1 pc. Datenende 390 / 161 / 110 / 45 / 31 / 12,8 / 8,7 kyr, die Extrapolation reicht also um den Faktor 5 / 12 / 18 / 44 / 65 / 156 / 229 über die Daten hinaus.
- **Wichtige Einschränkung:** Die Extrapolation setzt voraus, dass die späte Steigung (≈ 0,26) bis 2 Myr gilt. Physikalisch ist ein Übergang zum impulserhaltenden Schneepflug (R ∝ t^(1/4)) und anschließend ein Abbremsen bis zur Schallgeschwindigkeit der Umgebung (Stallradius) zu erwarten; außerdem liegt die Box bei den meisten Dichten deutlich unter den extrapolierten Radien (Boxhalbe = 2 R_sf). Die Kurven sind daher keine Vorhersage des Stallradius, sondern eine Visualisierung des Fitverhaltens; für hohe Dichten besonders unsicher.

## 2026-12-09 – PNG-Version des 2-Myr-Plots (Claude)

- **Anlass:** Der Nutzer konnte das PDF nicht öffnen. Beide PDFs sind intakt (`%PDF-1.4` … `%%EOF`); vermutliche Ursache: VS Code zeigt PDFs ohne Erweiterung nicht an.
- **Änderung `fit_shock_radii.py`:** `--final-pdf-only` speichert das letzte Bild jetzt als PDF und PNG.
- **Ergebnis:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_2p5x_inj4cells/sedov_shock_radii_points_fit_2p5x_with_inj4cells_extrap2Myr.png`. Ein dabei doppelt erzeugtes PDF (`…_extrap2Myr_1.pdf`, bis auf 4 Bytes Zeitstempel identisch) wurde gelöscht. Das PNG des nicht extrapolierten Endbildes existierte bereits (`…_with_inj4cells.png`).

## 2026-12-09 – 2-Myr-Plot: Fitkurven durchgezogen (Claude)

- **Wunsch des Nutzers:** Fitkurven auch im extrapolierten Bereich als durchgezogene Linie.
- **Änderung `fit_shock_radii.py`:** Neue Option `--extrapolation-linestyle` (Standard `-`, durchgezogen; `:` ergibt die frühere gepunktete Darstellung mit eigenem Legendeneintrag). Da Daten- und Extrapolationsbereich nun gleich aussehen, nennt der Titel den Hinweis „nach dem letzten Punkt ohne Daten“; das Datenende ist an den Punkten erkennbar.
- **Ergebnis:** `…_with_inj4cells_extrap2Myr.pdf` und `.png` im Ordner `sedov_scaled_shell_formation_20261209_2p5x_inj4cells` neu erzeugt; die gepunktete Vorversion wurde ersetzt (in Git-Commits `25b71be`/`52f30f1` weiterhin abrufbar). Einschränkungen der Extrapolation wie im Eintrag „Fitkurven bis 2 Myr extrapoliert“.

## 2026-12-09 – Langer Batch bis 10 t_sf vorbereitet (nicht gestartet); Randkontakt-Behandlung (Claude)

- **Auftrag des Nutzers:** Neuer Batch `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x` für alle 7 Dichten (0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³), `L = 4 R_sf` (Literaturwerte Kim & Ostriker 2015, Gl. 7–8), 128³, Einbringung 4 Zellen, Glättung 2 Zellen, implizites Schure-CIE-Cooling, CFL 0,1, Endzeit 10 `t_sf`. Vorbereiten, **nicht starten**.
- **Annahme (Claude, offen zur Bestätigung):** `--num-snapshots 480` statt 120, damit der Snapshot-Abstand wie im 2,5-`t_sf`-Batch `t_sf/48` beträgt (mit 120 lägen vor der Schalenbildung nur ≈ 12 Punkte, Zeitauflösung von `t_sf` ≈ 8 %). Kosten gering (Diagnose-Callback, NPZ ≈ 4× größer, ≈ 35 MB je Fall). Für 120 den Ordner neu vorbereiten.
- **1. `prepare-scaled` (`run_homogeneous_supernova_sweep.py`):** Neue Option `--allow-boundary-contact`: Statt des Abbruchs bei analytischem Sedov–Taylor-Endradius + Δx ≥ L/2 wird je Dichte eine Warnung ausgegeben mit (a) Sedov–Taylor-Endradius und dessen Kontaktzeit (R ∝ t^(2/5)), (b) Endradius und Kontaktzeit aus der gemessenen späten Steigung, extrapoliert ab dem Endstand des einheitlichen 2,5-`t_sf`-Datensatzes (`R = R_ref (t/t_ref)^a2`, Werte aus `…_2p5x_with_inj4cells_parameters.json`, Option `--late-fit-parameters`). Diese Größen stehen auch im Manifest (`box_half_pc`, `sedov_contact_time_kyr`, `late_slope_radius_at_end_pc`, `late_slope_contact_time_kyr`, `late_slope_reference`). Ohne die Option ist die Prüfung unverändert (getestet: Abbruch bei 10 `t_sf`; 2,5-`t_sf`-Setups bitgleich zum bestehenden Manifest, keine neuen Felder). Zusätzlich `--num-snapshots` (Standard 120).
- **Abschätzung Randkontakt (10 `t_sf`):** Boxhälfte = 2 R_sf. Sedov–Taylor-Endradius ≈ 2,52 R_sf → adiabatisch Kontakt ab ≈ 5,4 `t_sf`. Mit gemessener später Steigung (≈ 0,26) Endradius ≈ 1,73 R_sf (= 86 % der Boxhälfte) → **kein Randkontakt bis 10 `t_sf` erwartet** (Kontakt erst ab ≈ 16–17 `t_sf`). Unsicher, da Extrapolation um Faktor 4 in der Zeit und Phasenübergänge nicht modelliert.
- **2. `fit_shock_radii.py`:** Neue Option `--cut-at-boundary-contact` (Schwelle `--boundary-tolerance`, Standard 0,01 = 1 %): Alle Snapshots ab dem ersten mit `max_relative_boundary_pressure_change` > Schwelle werden weder gefittet noch gezeigt. Je Dichte stehen `boundary_contact_status`, `boundary_contact_time_kyr`, `boundary_contact_snapshot_index`, `num_snapshots_removed_after_contact` in der Parameterdatei (auch ohne Schnitt wird der Kontakt erkannt und gespeichert). Im Plot markiert eine strichpunktierte senkrechte Linie in Fallfarbe den Kontakt; die x-Achse erhält 4 % Rand. Test mit synthetischem Kontakt ab Snapshot 80 (Scratch-Kopie, n_H = 1): 41 Snapshots verworfen, Kontakt bei 73,34 kyr gespeichert und markiert; Fall ohne Kontakt (n_H = 5) unverändert (t_b 9,72 kyr, a2 0,260). In allen bisherigen Läufen liegt die Randgröße konstant bei 2,15·10⁻⁶ (kein Kontakt).
- **3. Prüfung der Laufdiagnose (`measure_homogeneous_shell_formation.py`, `_validate_result`, `_supernova_is_usable`):** Randkontakt macht einen Lauf **nicht** ungültig; `valid` hängt nur von Endlichkeit, Positivität, monotonen Zeiten und erreichter Endzeit ab. Die NPZ-Datei (Schnitte, radiale Profile, Schockradien, Heißgasmasse, `max_relative_boundary_pressure_change`) wird immer vollständig gespeichert; das Manifest erhält nur `box_boundary_disturbed = true`. Die Schalenbildungsmessung wird nur verworfen (`status = boundary_disturbed`), wenn der erste Kontakt **vor oder am** Heißgasmassen-Maximum liegt – bei `L = 4 R_sf` physikalisch nicht zu erwarten (Kontakt erst ≫ `t_sf`). Daher keine Codeänderung nötig; die Daten bis zum Kontakt bleiben nutzbar und lassen sich mit `--cut-at-boundary-contact` sauber auswerten. Hinweis: Periodische Ränder – nach Kontakt läuft die Front in die Nachbarbox; Schockradien nach Kontakt sind nicht belastbar.
- **Manifest (Auszug):** Boxen 237,8 / 121,0 / 90,4 / 46,0 / 34,4 / 17,5 / 13,1 pc; Δx 1,858 / 0,945 / 0,706 / 0,359 / 0,269 / 0,137 / 0,102 pc; Endzeiten 1561,2 / 644,2 / 440,0 / 181,6 / 124,0 / 51,2 / 35,0 kyr; alle 7 `prepared`.
- **Laufzeitschätzung** aus den Logs der 2,5-`t_sf`-Läufe (≈ 4 460 Schritte in ≈ 1,25 h je Fall auf TITAN Xp; Zeitschritt am Ende fortgeschrieben mit dem gemessenen Trend dt ∝ t^k bzw. konstant als obere Grenze): 0,1: 3,3–3,7 h; 0,5: 8,3–9,3 h; 1: 6,5–7,4 h; 5: 5,6–6,8 h; 10: 6,1–7,5 h; 50: 4,6–6,5 h; 100: 2,9–4,2 h. Parallel auf 7 GPUs ≈ 9–10 h Gesamtdauer. Grobe Schätzung; Zeitschrittverhalten nach 2,5 `t_sf` unbekannt.
- **Startbefehl** (erst nach GPU-Freigabe durch den Nutzer; losgelöst, `autocvd` wählt die GPUs): siehe README-Abschnitt „Langer Batch bis 10 t_sf“.
- Keine Simulation und keine GPU verwendet.

## 2026-12-09 – 10-t_sf-Batch gestartet (Claude)

- **Freigabe:** Der Nutzer bestätigte 480 Snapshots (gleicher Snapshot-Abstand wie im 2,5-`t_sf`-Batch, geprüft: identisch für alle 7 Dichten, z. B. 3,2525 kyr bei 0,1 cm⁻³ und 0,0728 kyr bei 100 cm⁻³), meldete alle 10 GPUs auf `compgpu1` als frei und gab den parallelen Start frei. `nvidia-smi` zeigte vor dem Start alle GPUs ohne Last.
- **Start:** 2026-12-09T17:01:14 UTC auf `compgpu1`, losgelöst per `setsid nohup` (Runner-Ausgabe `batch_runner.log`), `run_homogeneous_supernova_sweep run Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_10x` ohne `--max-parallel` (Manifest: 7).
- **GPU-Zuteilung (`autocvd`):** 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³ → GPUs 3 / 4 / 5 / 6 / 7 / 8 / 9. Alle Fälle `running`; nach ≈ 75 s erste Zeitschritte in allen Logs, keine Fehlermeldungen, GPUs 3–9 bei 99–100 % Last und 2 493 MiB.
- **Erwartete Dauer:** ≈ 3–9 h je Fall, ≈ 9–10 h insgesamt (Schätzung aus dem vorherigen Eintrag).
- **Nächste Schritte:** Status über Manifest und Logs prüfen, nicht erneut starten. Nach Abschluss `fit_shock_radii --cut-at-boundary-contact` und Prüfung, ob Randkontakt auftrat.

## 2026-12-09 – Schalenbildung gegen die Dichte (Claude)

- **Ziel (Nutzer):** Die gemessenen Schalenbildungspunkte gegen die Dichte auftragen.
- **Neue Datei:** `Praktikum_Datenzubereitung/plot_shell_formation_vs_density.py`. Liest `shell_formation` (Maximum der Heißgasmasse, T > 2·10⁴ K) aus den Manifesten; mehrere `--data-dir`, spätere ersetzen Fälle gleicher Dichte. Fehlerbalken: Zeit = halber Snapshot-Abstand (aus `bracket_kyr`), Radius = Δx/2. Gewichteter Potenzgesetz-Fit `X = X_1 · n^b` in log-log (Fehler mit √χ²_red skaliert, falls > 1). Vergleich mit Kim & Ostriker (2015) analytisch (Gl. 7–8) und numerisch 3D homogen (Gl. 22–23). Ausgabe PDF, PNG und Parameter-JSON; CPU.
- **Datensatz:** einheitlich 4 Zellen Einbringung, 2,5 `t_sf`: `..._2p5x` (1–100 cm⁻³) + `..._2p5x_inj4cells` (0,1; 0,5 cm⁻³). Ausgaben `shell_formation_vs_density.pdf/.png/_parameters.json` in `sedov_scaled_shell_formation_20261209_2p5x_inj4cells/`. (Zwei Zwischenversionen mit unleserlicher Achsenbeschriftung wurden durch die endgültige ersetzt.)
- **Ergebnis:** `R_sf = (18,36 ± 0,15) pc · n^(−0,437 ± 0,003)`, χ²_red = 0,57; `t_sf = (26,0 ± 0,3) kyr · n^(−0,598 ± 0,005)`, χ²_red = 2,2. KO15 numerisch: 22,1 pc · n^−0,43 bzw. 40 kyr · n^−0,59; analytisch: 22,6 pc · n^−0,42 bzw. 44 kyr · n^−0,55.
- **Vorsichtige Interpretation:** Die Dichteabhängigkeit (Exponenten) stimmt mit den numerischen KO15-Fits innerhalb von ≈ 0,01 überein; die Vorfaktoren liegen konstant bei ≈ 0,83 (Radius) bzw. ≈ 0,65 (Zeit) der KO15-Werte (vgl. Eintrag zur Prüfung der Definition; vermutete Ursache Temperaturkonvention/Kühltabelle, ungeprüft). Die Fehler berücksichtigen nur die Snapshot-/Zellrundung, keine systematischen Effekte (Auflösung, Einbringung). Damit liegt eine geschlossene Beziehung R_sf(n) für die Boxdimensionierung vor (Wahl Literatur vs. Messung weiterhin mit Forschungsgruppe abzustimmen).

## 2026-12-09 – Schalenbildungsplot: Zeitfeld durch lineare Radiusdarstellung ersetzt (Claude)

- **Wunsch des Nutzers:** Die Schalenbildungszeit wird nicht benötigt. Statt des Zeitfeldes soll ein zweites Feld den Schalenbildungsradius gegen die Dichte mit linearen Achsen zeigen (Rückfrage geklärt: x-Achse Dichte n_H, nicht Druck).
- **Änderung `plot_shell_formation_vs_density.py`:** Links R_sf gegen n_H doppelt logarithmisch, rechts dasselbe mit linearen Achsen (x-Achse leicht links von 0 begonnen, damit der Punkt bei 0,1 cm⁻³ sichtbar ist). Fit und KO15-Kurven in beiden Feldern. Die Zeit wird weiterhin gefittet und in der Parameterdatei gespeichert, aber nicht mehr geplottet.
- **Ergebnis:** `shell_formation_vs_density.pdf/.png/_parameters.json` in `sedov_scaled_shell_formation_20261209_2p5x_inj4cells/` ersetzt (Vorversion mit Zeitfeld in Commit `2bbff83`). Fitwerte unverändert: `R_sf = (18,36 ± 0,15) pc · n^(−0,437 ± 0,003)`.

## 2026-12-09 – Schalenbildungsplot: Sedov–Taylor-Radius bei t_sf statt Messpunkten und Literatur (Claude)

- **Wunsch des Nutzers:** Die Kim-&-Ostriker-Kurven und die Messpunkte (Heißgasmassen-Maximum) werden nicht benötigt; stattdessen die Sedov–Taylor-Werte zum Zeitpunkt der Schalenbildung.
- **Änderung `plot_shell_formation_vs_density.py` (neu geschrieben):** Für jede Dichte `R_ST(t_sf) = β (E t_sf² / ρ₀)^(1/5)` mit gemessenem `t_sf`, `ρ₀ = 1,4 m_H n_H`, `γ = 5/3`, `E = 10⁵¹ erg` (β aus `sedov_analytic.sedov_energy_constant`, wie in den Radius-Zeit-Plots). Fehlerbalken aus halbem Snapshot-Abstand: ΔR/R = 0,4 Δt/t. Gewichteter Potenzgesetz-Fit an diese Punkte; links log-log, rechts linear. Literaturkurven entfernt. Der gemessene Schockradius bei `t_sf` steht nur noch in der Parameterdatei (`measured_shock_radius_pc`, `measured_to_sedov_ratio`).
- **Ergebnis:** `R_ST(t_sf) = 50,0 / 24,8 / 18,5 / 9,15 / 6,74 / 3,26 / 2,40 pc` für 0,1 / 0,5 / 1 / 5 / 10 / 50 / 100 cm⁻³; Fit `R = (18,34 ± 0,08) pc · n^(−0,439 ± 0,002)`, χ²_red = 2,2. Dateien `shell_formation_vs_density.pdf/.png/_parameters.json` in `sedov_scaled_shell_formation_20261209_2p5x_inj4cells/` ersetzt (Vorversion in Commit `b4d7db5`).
- **Befund:** Der gemessene Schockradius bei `t_sf` stimmt mit `R_ST(t_sf)` auf 0,8–2,3 % überein (Verhältnis 0,99–1,02), d. h. bis zur Schalenbildung folgt die Front praktisch exakt der adiabatischen Sedov–Taylor-Lösung. **Hinweis:** `R_ST(t_sf)` ist eine reine Funktion von `t_sf` und n_H; der Exponent folgt daher direkt aus dem `t_sf`-Fit: 0,4 · (−0,598) − 0,2 = −0,439.

## 2026-12-09 – Schalenbildungsplot: gemessen (durchgezogen) und Sedov–Taylor (gestrichelt) gemeinsam (Claude)

- **Klarstellung des Nutzers:** Gewünscht ist beides gleichzeitig: die gemessenen Schalenbildungsradien mit durchgezogener Fitlinie und die Sedov–Taylor-Radien bei `t_sf` gestrichelt (die vorige Version hatte die Messpunkte entfernt – Missverständnis).
- **Änderung `plot_shell_formation_vs_density.py`:** Zwei Datenreihen in beiden Feldern (log-log, linear): gemessener Schockradius bei `t_sf` (blau, gefüllte Kreise, Fehler Δx/2, Fit durchgezogen) und `R_ST(t_sf)` (orange, offene Quadrate, Fehler 0,4 Δt/t, Fit gestrichelt). Je ein Potenzgesetz-Fit; Parameterdatei enthält `fits.measured` und `fits.sedov`.
- **Ergebnis:** gemessen `R_sf = (18,36 ± 0,15) pc · n^(−0,437 ± 0,003)`; Sedov–Taylor `R_ST(t_sf) = (18,34 ± 0,08) pc · n^(−0,439 ± 0,002)`. Die Kurven liegen nahezu deckungsgleich (Punktabweichung ≤ 2,3 %). Dateien `shell_formation_vs_density.pdf/.png/_parameters.json` ersetzt (Vorversion in Commit `1c7822d`).

## 2026-12-09 – GPU-Ausstattung der Knoten compgpu1–14 erfasst (Claude)

- **Anlass:** Planung der Gitterstudie (64³ / 256³ / 512³); auf `compgpu1` (10 × TITAN Xp, 12 GB) passt 256³ vermutlich nicht, 512³ sicher nicht.
- **Methode:** Nur lesend `nvidia-smi --query-gpu=…` per SSH (BatchMode) auf jedem Knoten; keine Prozesse gestartet.
- **Ergebnis (Stand ≈ 19:30 MEZ, Belegung ändert sich laufend):**
  - `compgpu1`: 10 × TITAN Xp 12 GB (lokal; GPUs 3–9 durch den 10-`t_sf`-Batch belegt).
  - `compgpu2`, `compgpu13`: kein Zugang (SSH-Schlüssel abgelehnt).
  - `compgpu3`: 9 × TITAN Xp 12 GB, bis auf GPU 1 frei.
  - `compgpu4`, `compgpu5`, `compgpu6`: je 10 × RTX 2080 Ti 11 GB, teils belegt; auf `compgpu6` GPUs 6–9 frei.
  - `compgpu7`, `compgpu8`, `compgpu9`, `compgpu10`: je 8 × A100 40 GB, überwiegend stark belegt.
  - `compgpu11`: 4 × H100 ≈ 94 GB, stark belegt.
  - `compgpu12`: 8 × H200 ≈ 140 GB, stark belegt.
  - `compgpu14`: 7 sichtbare × A100 40 GB, stark belegt.
- **Folgerung (Schätzung, ungeprüft):** 256³ (hochgerechnet ≈ 15–20 GB) passt auf A100/H100/H200; 512³ (≈ 150 GB) höchstens grenzwertig auf einer H200, sonst nur mit Mehr-GPU-Rechnung. Laufzeit auf A100/H100/H200 dank höherer Speicherbandbreite grob 3× / 6× / 8× schneller als TITAN Xp (Hydro-Solver vermutlich speicherbandbreitenbegrenzt; nicht gemessen). Offen: Kompatibilität der `pde`-JAX-Installation mit H100/H200 und ob das Projektverzeichnis auf allen Knoten verfügbar ist.

## 2026-12-09 – 10-t_sf-Batch abgebrochen; 64³-Gitterstudie gestartet (Claude)

- **Entscheidung des Nutzers:** Der Stallradius wird vorerst nicht benötigt; die 10-`t_sf`-Läufe sind damit unnötig und werden abgebrochen und direkt durch 64³-Läufe der Gitterstudie ersetzt. Belegte GPUs dürfen nicht genutzt werden.
- **Abbruch:** 09.12.2026, 18:52:15 MEZ, `kill -TERM` an die Prozessgruppe des Runners (PGID 1059651, Start per `setsid`). Alle 7 Fälle standen bei 14,4–15,0 % (Laufzeit ≈ 51 min); keine Ausgabedateien. Manifest `sedov_scaled_shell_formation_20261209_10x/manifest.json`: Status `aborted` mit Zeit und letztem Logstand. Logs unverändert.
- **Korrektur zum vorigen Eintrag:** Die GPU-Übersicht der Knoten wurde gegen ≈ 18:45 MEZ erhoben, nicht „≈ 19:30 MEZ“.
- **64³-Batch:** `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid64`, alle 7 Dichten, `prepare-scaled --cells 64 --end-time-factor 1.5 --injection-cells 2 --smoothing-cells 1 --num-snapshots 72`. Geprüft gegen die 128³-Läufe (`..._2p5x` + `..._2p5x_inj4cells`): gleiche Boxen (L = 4 R_sf, Literatur), gleicher Einbringungsradius und gleiche Glättung in pc (7,43 / 3,78 / 2,83 / 1,44 / 1,07 / 0,55 / 0,41 pc bzw. halbe Werte), gleicher Snapshot-Abstand (`t_sf/48`). Δx doppelt so groß. Endzeit 1,5 `t_sf` (234,2 / 96,6 / 66,0 / 27,2 / 18,6 / 7,68 / 5,24 kyr) genügt, um das Heißgasmassen-Maximum einzuschließen (Annahme Claude; Vorschlag vom Nutzer angenommen).
- **Start:** ≈ 18:53 MEZ auf `compgpu1`, losgelöst per `setsid nohup`, `autocvd` → GPUs 3–9 (Dichtefolge). Nach 60 s alle Fälle bei 2,0–2,5 %, keine Fehler; je 459 MiB GPU-Speicher. Laufzeit damit ≈ 40 min (langsamer als die Skalierung erwarten ließ; bei kleinen Gittern dominiert vermutlich der Aufwand pro Schritt).
- **256³ auf TITAN Xp:** Ein 3-minütiger Speichertest auf einer freien GPU (0–2) wurde vorbereitet, aber nicht ausgeführt (Berechtigungsprüfung: GPU-Nutzung nicht ausdrücklich freigegeben). Schätzung aus 128³ (2,5 GB) und 64³ (0,46 GB): Speicher wächst ≈ 5,4× pro Verdopplung → 256³ ≈ 13–14 GB, also knapp über 12 GB; Ergebnis offen bis zum Test.

## 2026-12-09 – 64³-Gitterstudie abgeschlossen; Vergleich mit 128³ (Claude)

- **Status:** Alle 7 Fälle in `sedov_scaled_shell_formation_20261209_grid64` `complete` (Returncode 0), Ende 18:56 MEZ – Laufzeit ≈ 3 min statt der geschätzten ≈ 40 min (die Schätzung aus dem Fortschritt der ersten Minute war falsch, da der Zeitschritt im Verlauf stark wächst). Boxrand ungestört, Schalenbildung in allen Fällen `measured`. GPUs danach wieder frei.
- **Vergleich t_sf / R_sf, 64³ gegen 128³ (gleiche Box, gleiche Einbringung in pc, gleicher Snapshot-Abstand t_sf/48 ≈ 2 %):**
  - 0,1: 97,6 / 100,9 kyr (−3,2 %); 52,0 / 50,2 pc (+3,7 %)
  - 0,5: 34,9 / 39,0 kyr (−10,3 %); 24,6 / 24,6 pc (0 %)
  - 1: 23,9 / 26,6 kyr (−10,3 %); 18,4 / 18,4 pc (0 %)
  - 5: 8,33 / 10,2 kyr (−18,5 %); 8,62 / 9,34 pc (−7,7 %)
  - 10: 5,69 / 6,72 kyr (−15,3 %); 6,44 / 6,71 pc (−4,0 %)
  - 50: 2,03 / 2,45 kyr (−17,4 %); 3,28 / 3,28 pc (0 %)
  - 100: 1,38 / 1,60 kyr (−13,6 %); 2,45 / 2,45 pc (0 %)
- **Vorsichtige Interpretation:** Die Schalenbildungszeit hängt deutlich von der Auflösung ab: Bei 64³ bildet sich die Schale 3–18 % früher, weit mehr als der Snapshot-Abstand (≈ 2 %). 128³ ist damit gegenüber 64³ **nicht konvergiert**; ob 128³ gegenüber 256³ konvergiert ist, bleibt offen. Die Radien stimmen meist auf Zellgenauigkeit (Δx₆₄ = 2 Δx₁₂₈; mehrere identische Werte sind Folge der Rundung auf Zellkanten) – der Radius ist wegen R ∝ t^0,4 weniger empfindlich. Typische Erklärung (Hypothese, ungeprüft): Geringere Auflösung verbreitert die Schockfront numerisch, mischt heißes und kaltes Gas und beschleunigt so das Abkühlen. **Mögliche Folge:** Die konstante Abweichung t_sf ≈ 0,65·t_sf(KO15) könnte teilweise ein Auflösungseffekt sein – ein 256³-Test würde das zeigen (Speichertest auf TITAN Xp weiter offen).

## 2026-12-09 – Speichertest 256³ auf TITAN Xp: passt nicht (Claude)

- **Freigabe:** Der Nutzer gab den Speichertest ausdrücklich frei. Vor dem Test waren alle GPUs auf `compgpu1` leer; `autocvd` wählte GPU 9.
- **Test:** n_H = 1 cm⁻³, 256³, `L = 4 R_sf` (90,4 pc, Δx = 0,353 pc), Einbringung 8 Zellen / Glättung 4 Zellen (= 2,83 / 1,41 pc wie bei 128³), Endzeit 1,5 `t_sf`, 72 Snapshots, gleicher Aufruf wie im Runner (`measure_homogeneous_shell_formation.py`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`). Eingaben, Log und Ausgabe nur im temporären Scratch-Verzeichnis (danach gelöscht).
- **Ergebnis:** Abbruch nach ≈ 50 s mit `RESOURCE_EXHAUSTED: Out of memory while trying to allocate 10.12GiB … [executable_name='jit__time_integration']`; zu diesem Zeitpunkt waren ≈ 2,3 GB belegt. Der Gesamtbedarf liegt damit über ≈ 12,4 GB und übersteigt die 12 GB (12 288 MiB) der TITAN Xp (Hochrechnung vorher: ≈ 13–14 GB). **256³ läuft mit diesem Code nicht auf TITAN Xp** (und nicht auf RTX 2080 Ti, 11 GB). GPU danach wieder frei.
- **Optionen (offen):** (1) A100 40 GB / H100 / H200, sobald dort eine GPU frei ist (Projektpfad und `pde`-Environment auf dem Knoten vorher prüfen); (2) Speicherbedarf des Solvers reduzieren (nicht untersucht); (3) Gitterstudie vorerst auf 64³/128³ beschränken.

## 2026-12-09 – 256³-Gitterstudie: wartende Runner auf sieben A100/H100/H200-Knoten (Claude)

- **Auftrag des Nutzers:** Auf allen Knoten mit ausreichend GPU-Speicher je einen Lauf mit `autocvd` in die Warteschlange stellen; er startet automatisch, sobald dort eine GPU frei wird. Belegte GPUs dürfen nicht genutzt werden. **`compgpu13` ist bis 11.12.2026 reserviert – dort nichts starten** (dort ohnehin kein SSH-Zugang).
- **Prüfung vorab:** `autocvd` wertet eine GPU nur dann als frei, wenn **kein** Compute-Prozess auf ihr läuft (`nvidia-smi --query-compute-apps`); mit `timeout=None` wartet es unbegrenzt. Das `pde`-Environment und das Projektverzeichnis (NFS-Home) sind auf den Knoten verfügbar; JAX 0.12.0.1 importiert auch auf `compgpu11` (H100) und `compgpu12` (H200), Compute Capability 9.0, Treiber CUDA 13.2. GPU-Rechnung dort noch nicht getestet.
- **Codeänderung `run_homogeneous_supernova_sweep.py`:** `run --wait-for-gpu` wartet unbegrenzt (`autocvd(timeout=None, interval=30, progress=False)`) und meldet „Warte auf … freie GPU(s) auf <Host>“. Ohne Option unverändert (5 s Timeout).
- **Vorbereitung:** je Dichte ein eigener Unterordner mit eigenem Manifest (keine gleichzeitigen Schreibzugriffe mehrerer Knoten auf ein Manifest): `Praktikum_Datenzubereitung/sedov_scaled_shell_formation_20261209_grid256/nh{0p1,0p5,1,5,10,50,100}/`, jeweils `prepare-scaled --cells 256 --end-time-factor 1.5 --injection-cells 8 --smoothing-cells 4 --num-snapshots 72` (Einbringung/Glättung in pc wie 64³ und 128³, Snapshot-Abstand t_sf/48).
- **Zuordnung und Start (≈ 19:15–19:25 MEZ), losgelöst per `setsid`:** 0,1 → `compgpu7`, 0,5 → `compgpu8`, 1 → `compgpu9`, 5 → `compgpu10` (A100 40 GB); 10 → `compgpu11` (H100); 50 → `compgpu12` (H200); 100 → `compgpu14` (A100). Alle Manifeste `prepared`, alle Runner-Logs „Warte auf 1 freie GPU(s)“. Noch keine GPU belegt.
- **Startprobleme (behoben):** Der erste Startbefehl wurde vom Nutzer unterbrochen, nachdem die Runner für 0,1–5 cm⁻³ bereits liefen (die SSH-Verbindung kehrte wegen einer offen gebliebenen `bash`-Hülle nicht zurück; harmlos). Beim Nachstart für 10/50/100 cm⁻³ wurde die Ausgabe versehentlich doppelt nach `/dev/null` umgeleitet (leere `batch_runner.log`); diese drei noch wartenden Runner wurden beendet und mit `setsid -f` und korrekter Umleitung neu gestartet.
- **Erwartete Laufzeit nach GPU-Zuteilung (grob, ungeprüft):** 128³ bis 1,5 `t_sf` auf TITAN Xp < 1 h; 256³ ≈ 16× Aufwand; A100 ≈ 3×, H100/H200 ≈ 6–8× schneller als TITAN Xp → ≈ 3–5 h (A100) bzw. ≈ 2 h (H100/H200). Wann GPUs frei werden, ist nicht vorhersehbar.
- **Status prüfen:** Manifest je Unterordner (`prepared` = wartet, `running` mit `host`/`cuda_visible_devices`, `complete`), `batch_runner.log` und `nh*_schure.log`.

## 2026-12-09 – 256³: erste zwei Läufe gestartet; Warteschlange über mehrere Knoten mit `.claim` (Claude)

- **Gestartet (automatisch per `autocvd`):** n_H = 1 cm⁻³ auf `compgpu9` GPU 5 (A100) um 19:22:55 MEZ; n_H = 0,5 cm⁻³ auf `compgpu8` GPU 2 (A100) um 19:24:03 MEZ. Je ≈ 8,3 GB GPU-Speicher, 100 % Last; erste Zeitschritte ohne Fehler.
- **Vorgehen des Nutzers:** Sobald ein Lauf startet, wird auf demselben Knoten der nächste noch nicht gestartete Lauf in die Warteschlange gestellt; ein Lauf kann dann auf mehreren Knoten gleichzeitig warten. Es darf nie derselbe Lauf doppelt rechnen.
- **Absicherung im Code (`run --wait-for-gpu`, neu `run_waiting`):** Warten ohne Dateisperre; wer zuerst GPUs bekommt, legt `.claim` im Batchordner atomar an (`O_CREAT|O_EXCL`, NFS 4.2 auf `compnfs1`), erst dann Sperre und Start. Andere Runner beenden sich, sobald sie eine GPU finden und `.claim` sehen, bzw. sofort beim Start. Inhalt von `.claim`: Host, GPU, UTC-Zeit. Test mit zwei gleichzeitigen Runnern (Attrappen für `autocvd` und Simulation, Kopie im Scratch): genau einer übernimmt.
- **Umstellung:** Die fünf noch wartenden Runner (alter Code, hielten die Sperre während des Wartens) wurden beendet und mit dem neuen Code neu gestartet (Logs jetzt `runner_<Knoten>.log` je Fall). Zusätzlich in die Warteschlange: 0,1 cm⁻³ auf `compgpu9`, 5 cm⁻³ auf `compgpu8`.
- **Warteschlange danach:** 0,1 → compgpu7 + compgpu9; 5 → compgpu10 + compgpu8; 10 → compgpu11; 50 → compgpu12; 100 → compgpu14. Hintergrund-Wächter (Claude-Sitzung) prüft minütlich Manifeste und `.claim`; bei einem Start werden die übrigen Wartenden dieses Falls beendet und auf dem Knoten der nächste offene Fall eingereiht.

## 2026-12-09 – 256³: dritter Lauf gestartet (Claude)

- n_H = 0,1 cm⁻³ auf `compgpu9` GPU 6 (A100) um 19:33:36 MEZ übernommen (`.claim`). Der zweite Warteprozess für 0,1 auf `compgpu7` wurde beendet.
- Nachgereiht: 5 cm⁻³ zusätzlich auf `compgpu9` (wartet nun auf compgpu8, compgpu9, compgpu10); 10 cm⁻³ zusätzlich auf `compgpu7` (wartet nun auf compgpu7 und compgpu11).
- Läuft: 1 (compgpu9 GPU 5), 0,5 (compgpu8 GPU 2), 0,1 (compgpu9 GPU 6). Wartend: 5, 10, 50 (compgpu12), 100 (compgpu14).

## 2026-12-09 – 256³: vierter Lauf gestartet (Claude)

- n_H = 5 cm⁻³ auf `compgpu9` GPU 0 (A100) um 19:52:33 MEZ übernommen (`.claim`). Wartende für 5 auf `compgpu8` und `compgpu10` beendet.
- Nachgereiht: 10 auf `compgpu9` (wartet nun auf compgpu7, 9, 11); 50 auf `compgpu8` (wartet auf compgpu8, 12); 100 auf `compgpu10` (wartet auf compgpu10, 14).
- Fortschritt 19:53 MEZ: 0,5 → 26 %, 1 → 24,5 %, 0,1 → 14,5 % (≈ 30 min je 25 % → grob 2 h pro Lauf auf A100; Schätzung).

## 2026-12-09 – Codex-Chat in separater Zellij-Sitzung für ChatGPT Desktop vorbereitet

- **Ziel:** Einen Codex-Chat im Projekt über die ChatGPT-Desktop-App am Projektserver erreichbar und bedienbar machen.
- **Prüfung:** Projektregeln und `Praktikum_Datenzubereitung/README.md` gelesen; Git-Arbeitsbaum enthielt bereits umfangreiche ungetrackte Versuchsdaten, die unangetastet blieben. Installiert ist Codex CLI 0.175.0. Die offizielle Dokumentation beschreibt Desktop-Zugriff auf SSH-Projekte: ChatGPT Desktop verbindet sich in `Settings > Connections > SSH` mit dem Host und startet Codex dort per SSH. `codex remote-control start/pair` ist ein anderer Remote-Control-Pfad und nicht erforderlich für SSH-Projekte.
- **Änderung/Laufstatus:** Neue Zellij-Sitzung `codex-desktop-chat` angelegt. Darin läuft Codex interaktiv in `terminal_1`, Arbeitsverzeichnis `/export/home/bgschwen/supernovae-thesis`; der Startbildschirm wurde per `zellij action dump-screen` geprüft. Es wurde keine Simulation und kein GPU-Prozess gestartet.
- **Blockade/offener Schritt:** Der Versuch, `codex remote-control start` zu starten, wurde von der Sandbox wegen fehlenden Schreibzugriffs auf `/export/home/bgschwen/.codex/app-server-daemon/daemon.lock` abgewiesen. Dieser Daemon ist für die dokumentierte SSH-Projektverbindung ohnehin nicht nötig. Die Desktop-App muss den SSH-Host noch unter `Settings > Connections > SSH` hinzufügen und danach den Projektordner öffnen. Server-FQDN: `compgpu1.iwr.uni-heidelberg.de`; SSH-Benutzer laut bestehender Zellij-Sitzungsanzeige `pq`. Ob bestehende CLI-Sitzungen in der App angezeigt/fortsetzbar sind, ist noch nicht geprüft; gegebenenfalls wird die Desktop-App einen eigenen Chat auf demselben Projektserver öffnen.
- **Quelle:** [OpenAI-Dokumentation „Remote connections“](https://learn.chatgpt.com/docs/remote-connections), Abschnitt „Connect to an SSH host“.
- **Nächster Schritt:** Host in der Desktop-App hinzufügen, `/export/home/bgschwen/supernovae-thesis` als Remote-Projekt wählen und prüfen, ob der Nutzer in der App im Projekt chatten kann. Die Zellij-Sitzung bleibt separat verfügbar.

## 2026-12-14 – Codex Remote-Control Pairing versucht

- **Ziel:** Auf Nutzerwunsch `codex remote-control pair` ausführen, um den serverseitigen Chat mit der lokalen ChatGPT/Codex-App zu verbinden.
- **Versuch:** `codex remote-control start` wurde mit Nutzerfreigabe außerhalb der Sandbox ausgeführt. Ergebnis: Ein App-Server läuft bereits, wird aber nicht durch `codex app-server daemon` verwaltet; es wurde kein neuer Daemon gestartet. Danach wurde `codex remote-control pair --json` mit Nutzerfreigabe ausgeführt.
- **Ergebnis:** Der Pairing-Endpunkt antwortete mit HTTP 403 „Multi-factor authentication required“. Es wurde kein Pairing-Code erzeugt. Keine MFA-Daten oder Geheimnisse protokolliert.
- **Nächster Schritt/offen:** Der Nutzer muss die erforderliche MFA für die Codex-Anmeldung auf dem Server abschließen; danach Pairing erneut versuchen. Offen bleibt, ob Remote Control auf diesem Linux-Server die bestehende Konversation in der lokalen Desktop-App öffnen kann. Die unterstützte SSH-Projektverbindung bleibt ein separater Weg.

## 2026-12-09 – 256³: erster Lauf abgeschlossen (0,5 cm⁻³) (Claude)

- n_H = 0,5 cm⁻³ (`compgpu8` GPU 2) `complete` um ≈ 20:34 MEZ, Laufzeit ≈ 70 min, Returncode 0, Boxrand ungestört, Schalenbildung `measured`.
- Vorläufig (Endauswertung nach Abschluss aller 256³-Läufe): t_sf = 40,26 kyr, R_sf = 25,04 pc (128³: 38,93 kyr / 24,57 pc; 64³: 34,94 kyr / 24,57 pc). Änderung von t_sf: 64→128 +11,4 %, 128→256 +3,4 % – deutlich kleiner, Hinweis auf beginnende Konvergenz (nur ein Fall).
- Die frei gewordene GPU 2 auf `compgpu8` wurde sofort von einem anderen Nutzer belegt; der Warteprozess für 50 cm⁻³ auf `compgpu8` wartet weiter. Kein neuer Start.

## 2026-12-09 – 256³: 1 cm⁻³ abgeschlossen, 10 cm⁻³ gestartet (Claude)

- n_H = 1 cm⁻³ (`compgpu9` GPU 5) `complete` ≈ 20:36 MEZ (≈ 73 min), Returncode 0, Rand ungestört. Vorläufig t_sf = 27,50 kyr, R_sf = 18,72 pc (128³: 26,60 / 18,36; 64³: 23,87 / 18,36). t_sf: 64→128 +11,4 %, 128→256 +3,4 % – gleiches Muster wie bei 0,5 cm⁻³.
- Die frei gewordene GPU 5 auf `compgpu9` übernahm sofort der Warteprozess für n_H = 10 cm⁻³ (Start 20:36:14 MEZ). Wartende für 10 auf `compgpu7` und `compgpu11` beendet.
- Nachgereiht: 50 auf `compgpu9` und `compgpu11` (wartet nun auf compgpu8, 9, 11, 12); 100 auf `compgpu7` (wartet auf compgpu7, 10, 14).

## 2026-12-09 – 256³: 50 cm⁻³ gestartet (Claude)

- n_H = 50 cm⁻³ auf `compgpu8` GPU 5 (A100) um 20:42:44 MEZ übernommen (`.claim`). Wartende für 50 auf `compgpu9`, `compgpu11`, `compgpu12` beendet.
- Nachgereiht: 100 (letzter offener Fall) zusätzlich auf `compgpu8`, `compgpu9`, `compgpu11`, `compgpu12` – wartet damit auf allen sieben Knoten (compgpu7–12, 14).

## 2026-12-09 – 256³: alle sieben Läufe gestartet; 0,1 cm⁻³ abgeschlossen (Claude)

- n_H = 0,1 cm⁻³ (`compgpu9` GPU 6) `complete` ≈ 20:44 MEZ (≈ 71 min), Rand ungestört. Vorläufig t_sf = 97,58 kyr, R_sf = 49,23 pc (128³ aus `..._2p5x_inj4cells`: 100,86 / 50,16; 64³: 97,63 / 52,01). **Anders als bei 0,5 und 1 cm⁻³ nicht monoton** (t_sf 64→128 +3,3 %, 128→256 −3,3 %); Ursache offen – in der Endauswertung prüfen (Snapshot-Abstand t_sf/48 ≈ 2 %, Heißgasmassen-Maximum ggf. flach).
- Die frei gewordene GPU 6 übernahm sofort der Wartende für n_H = 100 cm⁻³ (Start 20:44:19 MEZ). Damit sind **alle sieben 256³-Fälle gestartet**. Übrige Wartende für 100 auf compgpu7, 8, 10, 11, 12, 14 beendet; auf keinem Knoten wartet mehr ein Runner (geprüft per `pgrep`).
- Läuft: 5 (compgpu9 GPU 0), 10 (compgpu9 GPU 5), 50 (compgpu8 GPU 5), 100 (compgpu9 GPU 6). Fertig: 0,1, 0,5, 1. Erwartetes Ende grob 22:15–22:30 MEZ (Schätzung aus ≈ 70 min pro Lauf; 5 cm⁻³ läuft langsamer, ≈ 1 % / 3 min).

## 2026-12-09 – 256³: 10 cm⁻³ abgeschlossen (Claude)

- n_H = 10 cm⁻³ (`compgpu9` GPU 5) `complete` 21:48 MEZ (≈ 72 min), Rand ungestört. Vorläufig t_sf = 7,49 kyr, R_sf = 6,98 pc (128³: 6,72 / 6,71; 64³: 5,69 / 6,44). t_sf: 64→128 +18 %, 128→256 **+11,5 %** – hier deutlich schwächere Konvergenz als bei 0,5 und 1 cm⁻³ (je +3,4 %).
- Korrektur zum vorigen Eintrag: Das dort genannte Ende 22:15–22:30 MEZ war zu früh geschätzt. Stand 21:48 MEZ: 5 → 69,5 %, 50 → 28,5 %, 100 → 79 %; Ende grob 22:15 (100), 22:30 (5) und ≈ 0:30 MEZ (50) (Hochrechnung).

## 2026-12-09 – 256³: 100 cm⁻³ abgeschlossen (Claude)

- n_H = 100 cm⁻³ (`compgpu9` GPU 6) `complete` 22:00 MEZ (≈ 75 min), Rand ungestört. Vorläufig t_sf = 1,893 kyr, R_sf = 2,55 pc (128³: 1,602 / 2,45; 64³: 1,384 / 2,45). t_sf: 64→128 +15,8 %, 128→256 **+18,2 %** – **keine Konvergenz erkennbar**, die Änderung wächst sogar.
- Zwischenbild (vorläufig, 5 von 7): 0,5 und 1 cm⁻³ konvergieren (+11 % → +3 %), 0,1 nicht monoton (±3 %), 10 und 100 cm⁻³ nicht konvergiert (+18 → +12 %, +16 → +18 %). Hypothese (ungeprüft): Bei hohen Dichten ist die Kühlzone hinter dem Schock im Verhältnis zu Δx = R_sf/64 schlechter aufgelöst, oder die Einbringung (Radius R_sf/8, vor Schalenbildung im Verhältnis zur Kühlzeit) beeinflusst den Zeitpunkt. In der Endauswertung prüfen.
- Läuft noch: 5 (77 %), 50 (42 %).

## 2026-12-09 – 256³-Gitterstudie abgeschlossen (alle 7 Dichten) (Claude)

- n_H = 50 cm⁻³ (`compgpu8` GPU 5) `complete` 22:32:29 MEZ, n_H = 5 cm⁻³ (`compgpu9` GPU 0) `complete` 22:32:51 MEZ; beide Returncode 0, Rand ungestört, Schalenbildung `measured`. Damit alle 7 256³-Fälle fertig, keine Runner mehr aktiv.
- **Vergleich t_sf [kyr] 64³ / 128³ / 256³ (Änderung 64→128, 128→256) und R_sf [pc]:**
  - 0,1: 97,63 / 100,86 / 97,58 (+3,3 %, −3,3 %); R 52,01 / 50,16 / 49,23
  - 0,5: 34,94 / 38,95 / 40,26 (+11,5 %, +3,4 %); R 24,57 / 24,57 / 25,04
  - 1: 23,87 / 26,60 / 27,50 (+11,4 %, +3,4 %); R 18,36 / 18,36 / 18,72
  - 5: 8,33 / 10,22 / 10,97 (+22,7 %, +7,3 %); R 8,62 / 9,34 / 9,34
  - 10: 5,69 / 6,72 / 7,49 (+18,1 %, +11,5 %); R 6,44 / 6,71 / 6,98
  - 50: 2,03 / 2,45 / 2,88 (+21,0 %, +17,4 %); R 3,28 / 3,28 / 3,48
  - 100: 1,38 / 1,60 / 1,89 (+15,7 %, +18,2 %); R 2,45 / 2,45 / 2,55
- **Vorsichtige Interpretation:** t_sf konvergiert bei 0,5–5 cm⁻³ (Änderung 128→256 ≤ 7 %), bei 10–100 cm⁻³ nicht (12–18 %, bei 50/100 kaum kleiner als 64→128). Bei 0,1 schwankt t_sf um ±3 % ohne Trend. Obwohl Δx/R_sf bei allen Dichten gleich ist, hängt die Konvergenz also von der Dichte ab → die Auflösungsanforderung ist nicht allein über R_sf skalierbar (Hypothese: Kühllänge hinter dem Schock gegen Δx). R_sf ändert sich 128→256 um ≤ 6 % (meist ≈ 1 Zelle bei 128³). Endauswertung (Konvergenz, R(t) gegen Sedov-Taylor) folgt wie vereinbart.

## 2026-12-09 – Endauswertung der Gitterstudie 64³ / 128³ / 256³ (Claude)

- **Auftrag des Nutzers:** Konvergenzauswertung nach Abschluss von 256³, mit Plots; alle Auflösungen gemeinsam darstellen. Nur CPU.
- **Neues Skript:** `Praktikum_Datenzubereitung/plot_grid_convergence.py` (liest die Diagnose-NPZ der drei Auflösungen; 128³ = `..._2p5x`, für 0,1/0,5 ersetzt durch `..._2p5x_inj4cells`; prüft Gitterzahl und Vollständigkeit). Aufruf: `python -m Praktikum_Datenzubereitung.plot_grid_convergence` (Standardausgabe `Praktikum_Datenzubereitung/grid_convergence_20261209/`).
- **Ausgaben** (je PNG + PDF, plus `grid_convergence_summary.json`):
  - `grid_convergence_tsf_rsf`: t_sf und R_sf gegen n_H je Auflösung (Fehler: Nachbarsnapshots bzw. Δx/2) und relative Änderung bei Verfeinerung.
  - `grid_convergence_hot_mass`: Heißgasmasse M(T > 2·10⁴ K) gegen t/t_sf(256³), ein Feld pro Dichte.
  - `grid_convergence_radius_vs_sedov`: R(t)/R_ST(t) gegen t/t_sf(256³) (β = 1,15167, ρ₀ = 1,4 m_H n_H, E aus Metadaten, erst ab R ≥ 6 Δx).
- **Ergebnisse:**
  1. **R(t) in der Sedov-Phase konvergiert gegen Sedov-Taylor, für alle Dichten gleich.** Mittleres R/R_ST über 0,5–1 t_sf: 64³ ≈ 1,04–1,05, 128³ ≈ 1,02–1,03, 256³ ≈ 1,01. Der Überschuss halbiert sich mit Δx (erste Ordnung) und entspricht etwa einem Messversatz von ≈ ½–1 Zelle durch die Definition des Schockradius als äußere Dichtekante (Interpretation). Nach t_sf fällt R unter R_ST (Strahlungsverluste), bei allen Auflösungen gleich.
  2. **t_sf konvergiert nur bei niedrigen Dichten.** Änderung 128→256: 0,5/1 cm⁻³ +3,4 %, 5 cm⁻³ +7,3 %, 10 +11,5 %, 50 +17,4 %, 100 +18,2 %. Die Heißgasmassen-Kurven zeigen die Ursache in den Daten: Bei hohen Dichten erreicht das grobe Gitter ein **niedrigeres Maximum früher** (100 cm⁻³: ≈ 200 / 215 / 250 M☉ bei 64³ / 128³ / 256³), bei 0,5–1 cm⁻³ liegen die Maxima nahezu gleich. Die Abkühlung ist also auflösungsabhängig zu früh – konsistent mit numerischer Überkühlung durch die verschmierte Schockfront/Kontaktfläche (Hypothese; die Ursache für die Dichteabhängigkeit ist nicht geprüft).
  3. **0,1 cm⁻³:** Das Maximum der Heißgasmasse ist flach (t_sf 64³/256³ bei 1,0, 128³ bei 1,03 t_sf(256³) = ein Snapshot). Die ±3 %-Schwankung ist innerhalb der Snapshot-Auflösung und kein Trend.
  4. **R_sf** ändert sich 128→256 um ≤ 6 % (≈ eine 128³-Zelle); da R ∝ t^0,4 und die Sedov-Phase konvergiert ist, ist R_sf weit weniger empfindlich als t_sf.
- **Folgerung (vorsichtig, zur Abstimmung):** Für die Boxwahl (L = 4 R_sf) genügt 128³ bei allen Dichten, denn R(t) und R_sf sind bis auf ≈ 2–6 % konvergiert. Für eine genaue Schalenbildungs**zeit** bei n_H ≳ 10 cm⁻³ reicht auch 256³ (R_sf/64 pro Zelle) nicht; die Auflösungsanforderung ist dichteabhängig und nicht allein über R_sf skalierbar. Die Ergebnisse gelten für homogenes Medium, eine Explosionsenergie und dieselbe Einbringung in pc.
- **Offener Prüfpunkt (nicht untersucht):** Ob die Temperatur- und Dichtekonvention der Kühlrate im Originalcode (Tabelle in `k_B T/m_p`, Rate ∝ (ρ/m_p)²; μ-Korrektur in den Cooling-Parametern vorhanden) zum konstanten Faktor ≈ 0,65 gegenüber Kim & Ostriker beiträgt – vor einer Aussage den Code im Detail prüfen.

## 2026-12-10 – Schalenbildungsradius gegen die Dichte mit allen Auflösungen (Claude)

- **Auftrag des Nutzers:** Plot „Schalenbildungsradius gegen die Dichte“ (log-log und linear, wie `shell_formation_vs_density.pdf` aus 128³) mit allen Auflösungen.
- **Umsetzung:** `plot_grid_convergence.py` um `plot_radius_vs_density` ergänzt (verwendet `power_law_fit` aus `plot_shell_formation_vs_density.py`; gleiche Fehlerdefinitionen). Ausgabe `Praktikum_Datenzubereitung/grid_convergence_20261209/grid_convergence_radius_vs_density.{pdf,png}`, Fits in `grid_convergence_summary.json` (`radius_vs_density`).
- **Fits R = R₁ n_H^b (gemessen / Sedov–Taylor bei t_sf):**
  - 64³: 18,30 pc · n^(−0,443 ± 0,006) / 17,57 pc · n^(−0,448 ± 0,002)
  - 128³: 18,36 pc · n^(−0,437 ± 0,003) / 18,35 pc · n^(−0,439 ± 0,002) (wie bisher)
  - 256³: 18,57 pc · n^(−0,428 ± 0,002) / 18,64 pc · n^(−0,428 ± 0,002)
- **Interpretation (vorsichtig):** Bei 1 cm⁻³ ändert sich R₁ zwischen den Gittern nur um ≈ 1–2 %. Der Exponent wird mit steigender Auflösung flacher (−0,443 → −0,437 → −0,428), weil sich t_sf bei hohen Dichten stärker verschiebt (siehe Gitterstudie). Bei 256³ stimmen gemessener und Sedov–Taylor-Radius praktisch exakt überein; bei 64³ liegt R_ST(t_sf) ≈ 4 % unter dem gemessenen Radius (zu frühes t_sf + Messversatz der Schockkante).

## 2026-12-10 – Kernergebnis: Annäherung an Sedov–Taylor mit steigender Auflösung (Claude)

Auf Wunsch des Nutzers ausdrücklich als zentrales Ergebnis der Gitterstudie festgehalten:

- **Die Simulationen nähern sich mit steigender Auflösung systematisch der analytischen Sedov–Taylor-Lösung an.** Belege (Daten: `Praktikum_Datenzubereitung/grid_convergence_20261209/grid_convergence_summary.json`, Plots `grid_convergence_radius_vs_sedov` und `grid_convergence_radius_vs_density`):
  1. **Zeitverlauf R(t)/R_ST(t), Mittel über 0,5–1 t_sf (Sedov-Phase), alle 7 Dichten:** 64³: 1,040–1,047 (Mittel 1,043); 128³: 1,019–1,027 (1,022); 256³: 1,008–1,013 (1,010). Die Abweichung halbiert sich bei jeder Gitterverdopplung (≈ 4,3 % → 2,2 % → 1,0 %, also Konvergenz erster Ordnung in Δx) und hängt nicht von der Dichte ab. Extrapoliert gegen Δx → 0 geht sie gegen ≈ 0.
  2. **Radius bei Schalenbildung R_sf / R_ST(t_sf):** 64³: 1,022–1,084; 128³: 0,991–1,022; 256³: 0,992–1,001.
  3. **Dichtefits:** Gemessener und Sedov–Taylor-Fit fallen mit steigender Auflösung zusammen: 64³ 18,30 n^−0,443 gegen 17,57 n^−0,448; 128³ 18,36 n^−0,437 gegen 18,35 n^−0,439; 256³ 18,57 n^−0,428 gegen 18,64 n^−0,428.
- **Einordnung:** Das bestätigt, dass Solver, Energieeinbringung und Schockradius-Messung in der adiabatischen Phase korrekt arbeiten und Sedov–Taylor (wie physikalisch erwartet) der Grenzfall unendlicher Auflösung ist. Der verbleibende Überschuss bei endlichem Δx ist mit dem Messversatz der Schockkante (≈ ½–1 Zelle nach außen) verträglich (Interpretation). Gilt nur bis t_sf: Danach weicht R(t) physikalisch durch Cooling ab; die Schalenbildungs**zeit** selbst ist kein Sedov–Taylor-Ergebnis und konvergiert bei n_H ≳ 10 cm⁻³ noch nicht (siehe Eintrag 09.12.2026).

## 2026-12-10 – Profilvergleich 128³ / 256³ gegen Sedov–Taylor bei 0,1 cm⁻³ (Claude)

- **Auftrag des Nutzers:** Wiederholung von `sedov_1d128_3d128_comparison.gif` für die Schalenbildungsläufe: 256³ und 128³ jeweils mit der analytischen Sedov–Taylor-Lösung, n_H = 0,1 cm⁻³, GIF bis 1,25 t_sf und PNG bei t_sf.
- **Neues Skript:** `Praktikum_Datenzubereitung/plot_sedov_resolution_comparison.py`. Je Auflösung eine Zeile (Dichte n_H, Radialgeschwindigkeit, P/k_B gegen r in pc). Grau: Zellen der Mittelebene (die Diagnose-NPZ enthalten nur diesen Schnitt, nicht das ganze 3D-Feld), farbig: Mittel in radialen Ringen der Breite Δx, grün gestrichelt: adiabatische Sedov–Taylor-Lösung aus `sedov_analytic.py` (E = 10⁵¹ erg, ρ₀ = 1,4 m_H n_H, Umgebungsdruck aus dem Anfangszustand P/k_B = 2295 K cm⁻³), grün gepunktet: analytischer Schockradius.
- **Daten:** 128³ `sedov_scaled_shell_formation_20261209_2p5x_inj4cells/nh0p1_schure_supernova.npz`, 256³ `sedov_scaled_shell_formation_20261209_grid256/nh0p1/nh0p1_schure_supernova.npz`. Gleicher Snapshot-Abstand (≈ 3,26 kyr); maßgeblich ist t_sf = 97,6 kyr (256³). GIF: 38 Bilder bis 120,3 kyr = 1,23 t_sf (letzter Snapshot ≤ 1,25 t_sf), feste Achsen. PNG/PDF bei t = 97,6 kyr (Achsen an diesen Zeitpunkt angepasst). Hinweis: Die 128³-Schalenbildung wurde einen Snapshot später gemessen (100,9 kyr).
- **Ausgaben:** `Praktikum_Datenzubereitung/grid_convergence_20261209/sedov_profiles_nh0p1_128_256.gif`, `..._tsf.png`, `..._tsf.pdf`.
- **Beobachtungen (vorsichtig):** Bei t_sf liegen die Schockfronten beider Auflösungen auf dem analytischen Schockradius (≈ 49 pc); 256³ hat die schärfere Front (≈ 1–2 Zellen) und eine höhere Dichtespitze. Abweichungen, die bei beiden Auflösungen gleich auftreten und daher nicht durch die Auflösung bedingt sind: (1) Der Druck direkt hinter dem Schock bleibt ≈ Faktor 2 unter dem analytischen Sprung (Cooling-Verluste um t_sf; adiabatisches Sedov–Taylor kennt keine); (2) im Inneren (r ≲ 20 pc) bleibt die Dichte bei ≈ 3·10⁻³ cm⁻³ statt gegen 0 zu gehen (endlicher Einbringungsradius 7,4 pc statt Punktexplosion). Bei 1,23 t_sf hat sich eine dichte, kalte Schale gebildet, die bereits hinter dem analytischen Schockradius zurückbleibt.

## 2026-12-10 – Genauere Analyse der Auflösungsabhängigkeit von t_sf (Claude)

- **Auftrag des Nutzers:** genauer analysieren, wie sich t_sf mit der Auflösung ändert. Nur vorhandene Daten (CPU).
- **Neues Skript:** `Praktikum_Datenzubereitung/analyze_tsf_convergence.py` (nutzt `load_runs` aus `plot_grid_convergence.py`). Drei Zeitmarken aus der Heißgasmasse: `argmax` (bisherige Definition), `parabel` (Scheitel der Parabel durch Maximum und Nachbarn, zwischen Snapshots aufgelöst), `abfall50` (Zeitpunkt nach dem Maximum, an dem M auf 50 % fällt); außerdem M_peak. Je Dichte und Größe: Änderungen 64→128→256, beobachtete Konvergenzordnung p = ln(Δ₁/Δ₂)/ln 2, Richardson-Extrapolation (nur bei gleichsinnigen Änderungen und p > 0) und lineare Extrapolation (p = 1). Ausgaben: `grid_convergence_20261209/tsf_convergence_tsf_vs_dx.{png,pdf}`, `tsf_convergence_markers.{png,pdf}`, `tsf_convergence.json`.
- **Ergebnisse (Parabel-t_sf [kyr] 64³ / 128³ / 256³; p; Extrapolation Richardson bzw. p = 1):**
  - 0,1: 96,9 / 99,7 / 99,2 – **konvergiert** (128→256 −0,5 %). Die ±3 %-Schwankung der Snapshot-Definition war ein Rasterartefakt.
  - 0,5: 35,3 / 39,2 / 40,0; p ≈ 2,1; t_∞ ≈ 40,3–40,9 → 256³ innerhalb ≈ 1–2 %, 128³ ≈ 3–4 % zu früh.
  - 1: 24,1 / 26,4 / 27,3; p ≈ 1,2; t_∞ ≈ 28,1–28,3 → 256³ ≈ 3 %, 128³ ≈ 7 % zu früh.
  - 5: 8,45 / 10,17 / 10,98; p ≈ 1,1; t_∞ ≈ 11,7–11,8 → 256³ ≈ 7 %, 128³ ≈ 14 % zu früh.
  - 10: 5,72 / 6,71 / 7,39; p ≈ 0,55 – nicht im asymptotischen Bereich; t_∞ unsicher (8,1–8,9).
  - 50: 2,07 / 2,49 / 2,86; p ≈ 0,2 – keine Konvergenz erkennbar.
  - 100: 1,38 / 1,62 / 1,89; Änderung wächst nicht ab (p < 0) – keine Konvergenz; 256³ ist nur eine untere Schranke.
  - **M_peak** verhält sich gleich: 0,5/1 cm⁻³ ≤ 1,4 % Änderung 128→256, 10–100 cm⁻³ 8–16 %. Das grobe Gitter verliert also mehr heißes Gas – konsistent mit numerischer Überkühlung. 0,1 cm⁻³: M_peak sinkt 128→256 um 6 % (offen).
  - **`abfall50`** ist bei 0,1–1 cm⁻³ nicht monoton (64³ > 128³ < 256³) und eignet sich nicht als robustere Definition; bei hohen Dichten steigt er wie t_sf mit der Auflösung.
- **Dichteabhängigkeit, Hypothese (ungeprüft):** Die Sedov–Taylor-Schocktemperatur bei t_sf (T_s = 3/16 μ m_H v_s², v_s = 0,4 R_sf/t_sf, μ = 0,61) steigt mit n_H: 5,4·10⁵ K (0,1), 9,8·10⁵ K (1), 1,8·10⁶ K (10), 3,9·10⁶ K (100). Bei niedriger Dichte kühlt das frisch geschockte Gas nahe dem Maximum der Kühlkurve (≈ 10⁵–10⁶ K) ohnehin physikalisch stark. Bei hoher Dichte ist es heißer (schwächere Kühlung), und numerisch an Kontaktfläche und Schale gemischtes Gas mittlerer Temperatur kühlt dann verhältnismäßig stärker → Überkühlung mit größerem Gewicht, schlechtere Konvergenz. Ein Test wäre die Temperaturverteilung der Zellen um t_sf je Auflösung (aus den gespeicherten Mittelebenen möglich).
- **Folgerung:** Mit Δx = R_sf/64 ist t_sf bei 0,1–1 cm⁻³ auf ≈ 1–3 % und bei 5 cm⁻³ auf ≈ 7 % bestimmt; bei 10–100 cm⁻³ ist der Fehler unbekannt und beträgt mindestens 15–20 %. **Vorschlag (nicht gestartet, braucht GPU-Freigabe):** 384³ für 10/50/100 cm⁻³ (≈ 3,4× Speicher von 256³ ≈ 28 GB, passt auf A100 40 GB, Laufzeit grob 4–5 h), um die Konvergenzordnung bei hohen Dichten zu klären; dazu feinere Snapshots um t_sf.

## 2026-12-10 – Veranschaulichung der Parabel-Bestimmung von t_sf (Claude)

- Auf Nutzerwunsch Plot `Praktikum_Datenzubereitung/grid_convergence_20261209/tsf_parabola_fit.{png,pdf}`: je Dichte die Heißgasmasse um das Maximum (alle Auflösungen), das Snapshot-Maximum (gefüllt, gepunktete Linie), die Parabel durch Maximum und beide Nachbarn und deren Scheitel (gestrichelt) = Parabel-t_sf aus `analyze_tsf_convergence.py`. Einmalig per Inline-Skript mit denselben Formeln erzeugt.
- Sichtbar: Bei 0,1 cm⁻³ ist das Maximum (v. a. 64³ und 256³) ein flaches Plateau – deshalb verschob die Snapshot-Definition t_sf dort um einen Snapshot; bei hohen Dichten verschiebt sich das ganze Maximum mit der Auflösung zu späteren Zeiten und höheren Massen, weit mehr als der Snapshot-Abstand.

## 2026-12-10 – Zwei Auflösungseffekte im Plot R_sf gegen n_H (Beobachtung des Nutzers, Claude)

Beim Betrachten von `grid_convergence_20261209/grid_convergence_radius_vs_density.pdf` beobachtete der Nutzer: (a) R_sf wächst bei fester Dichte mit der Auflösung, stärker bei hohen Dichten; (b) der gemessene R_sf nähert sich mit steigender Auflösung der Sedov–Taylor-Kurve der jeweils selben Auflösung. Beides ist mit den Daten konsistent und hat getrennte Ursachen:

1. **Annäherung an Sedov–Taylor (b):** Abstand gemessen ↔ R_ST(eigenes t_sf) bei 1 cm⁻³: 64³ ≈ 4 % (18,30 n^−0,443 vs. 17,57 n^−0,448), 128³ < 0,1 % (18,36 n^−0,437 vs. 18,35 n^−0,439), 256³ ≈ 0,4 % mit gleicher Steigung (18,57 n^−0,428 vs. 18,64 n^−0,428). Gleiche Aussage wie R/R_ST in der Sedov-Phase (1,043 → 1,022 → 1,010): schärfere Schockfront, kleinerer Messversatz der Schockkante (≈ 1 Zelle).
2. **Gemeinsame Verschiebung nach oben (a):** R_ST(t_sf) hängt nur über t_sf von der Auflösung ab. Da t_sf mit der Auflösung wächst und R ∝ t^0,4, gilt ΔR/R ≈ 0,4 Δt/t. Prüfung 128³ → 256³ (Δt/t aus Parabel-t_sf → erwartet / gemessen ΔR/R): 0,1: −0,5 % → −0,2 / −1,9 %; 0,5: +2,3 → +0,9 / +1,9 %; 1: +3,7 → +1,5 / +1,9 %; 5: +8,0 → +3,2 / 0 %; 10: +10,1 → +4,0 / +4,0 %; 50: +14,7 → +5,9 / +6,2 %; 100: +16,7 → +6,7 / +4,2 %. Übereinstimmung innerhalb der Zellrundung (Δx₁₂₈ ≈ 3 % von R_sf). Deshalb wird der Dichteexponent flacher (−0,443 → −0,437 → −0,428).

**Folgerung:** Die Dynamik bis zur Schalenbildung ist bei 256³ Sedov–Taylor-konform; die verbleibende Unsicherheit von R_sf stammt nur aus t_sf (abgeschwächt mit Faktor 0,4): ≈ 1–3 % bis 5 cm⁻³, bei 10–100 cm⁻³ vermutlich noch ≳ 5–8 % Zuwachs bei weiterer Verfeinerung (Schätzung). Für L = 4 R_sf unkritisch.

## 2026-12-10 – Schockradius zur gleichen Zeit bei allen Auflösungen (Claude)

- **Frage des Nutzers:** Dehnen sich die Blasen bei höherer Auflösung schneller aus? Auftrag: bei gleicher Zeit t vergleichen, wie weit sich die Blase ausgebreitet hat.
- **Vorgehen:** Für jede Dichte Schockradius (äußere Dichtekante, auf Δx gerundet) beim Snapshot nächst t = 0,25 / 0,5 / 0,75 / 1,0 · t_sf(256³); die Snapshot-Zeiten der drei Gitter stimmen überein (Abstand t_sf,Lit/48), Abweichung ≤ ½ Abstand. Einmaliges Inline-Skript; Ausgabe `grid_convergence_20261209/radius_same_time.{png,pdf}` (R(t) aller Auflösungen + Sedov–Taylor, t_sf je Auflösung gepunktet) und `radius_same_time.json` (Tabelle).
- **Ergebnis:** Zur gleichen Zeit stimmen die Radien aller Auflösungen auf ≤ 1 Zelle des 64³-Gitters überein, oft exakt; das grobe Gitter liegt eher leicht **darüber** (Messversatz der Schockkante), alle liegen auf Sedov–Taylor. Beispiel 100 cm⁻³ bei t = 1,42 kyr: 2,45 / 2,35 / 2,30 pc (R_ST 2,28); bei t = 1,89 kyr: 2,65 / 2,55 / 2,55 pc (R_ST 2,56). 1 cm⁻³ bei t = 27,5 kyr: 19,78 / 19,07 / 18,72 pc (R_ST 18,77).
- **Folgerung:** Die Blasen dehnen sich bei höherer Auflösung **nicht schneller** aus. Der größere R_sf im feinen Gitter kommt allein daher, dass die Schalenbildung dort später einsetzt (das grobe Gitter kühlt numerisch zu früh), sodass der Radius auf derselben Wachstumskurve später abgelesen wird.

## 2026-12-10 – Zeitversatz-Fit R(t) = R_ST(t + t₀) je Auflösung (Claude)

- **Idee des Nutzers:** Im groben Gitter ist der Radius zur gleichen Zeit etwas größer und die Geschwindigkeit etwas kleiner – als ob die Zeit dort „schneller vorankommt“ als im feinen Gitter.
- **Test:** Fit von R(t) (0,3 t_sf(256³) bis zur eigenen Schalenbildung, R ≥ 6 Δx, kleinste Quadrate) mit Sedov–Taylor und einem konstanten Zeitversatz t₀: R(t) = R_ST(t + t₀). Einmaliges Inline-Skript (scipy `minimize_scalar`).
- **Ergebnis t₀ [kyr] 64³ / 128³ / 256³ (in % von t_sf(256³)):** 0,1: 6,18 / 3,54 / 1,76 (6,3 / 3,6 / 1,8 %); 0,5: 2,73 / 1,36 / 0,68 (6,8 / 3,4 / 1,7 %); 1: 1,87 / 0,93 / 0,46 (6,8 / 3,4 / 1,7 %); 5: 0,74 / 0,41 / 0,20; 10: 0,51 / 0,28 / 0,14; 50: 0,20 / 0,12 / 0,05; 100: 0,12 / 0,08 / 0,04 (je ≈ 6,5–7 / 3,5–4 / 1,8 %).
- **Interpretation (vorsichtig):**
  1. Die Beschreibung als Zeitversatz passt: Das grobe Gitter liegt auf der Sedov–Taylor-Kurve um t₀ ≈ 7 % t_sf „voraus“ (größerer Radius, kleinere Geschwindigkeit). t₀ halbiert sich mit jeder Gitterverdopplung (∝ Δx) und ist **dichteunabhängig**.
  2. Es ist ein **konstanter Versatz**, keine schneller laufende Uhr: Das Verhältnis R/R_ST des groben Gitters nimmt mit der Zeit ab (vgl. `grid_convergence_radius_vs_sedov`), wie es ein fester Vorsprung erwartet; eine schnellere Uhr würde den Vorsprung wachsen lassen.
  3. Ursache offen: Ein konstanter Messversatz der Schockkante von ≈ ½–1 Zelle erzeugt im Fit genau einen t₀ ∝ Δx; ein echter dynamischer Vorsprung (z. B. aus der Einbringung) ist mit diesen Daten nicht davon zu trennen. Die Geschwindigkeitsunterschiede (2–4 %) sind nicht dichteübergreifend gleichsinnig und liegen im Rauschen.
  4. **Der Versatz erklärt die frühere Schalenbildung nur zum kleinen Teil:** Δt₀(64³ − 256³) gegen Δt_sf(256³ − 64³, Parabel): 0,5: 2,06 vs. 4,75 kyr (43 %); 1: 1,40 vs. 3,24 (43 %); 5: 0,54 vs. 2,54 (21 %); 10: 0,37 vs. 1,67 (22 %); 50: 0,15 vs. 0,79 (19 %); 100: 0,09 vs. 0,51 (17 %); 0,1: 4,42 vs. 2,31 (t_sf verschiebt sich dort kaum). Weil t₀ dichteunabhängig ist, die t_sf-Verschiebung aber mit der Dichte wächst, muss der größere Teil – vor allem bei hohen Dichten – aus der Kühlung kommen (numerische Überkühlung im groben Gitter), nicht aus der Ausbreitung.

## 2026-12-10 – Plot t_sf gegen die Auflösung (Claude)

- Auf Nutzerwunsch: `Praktikum_Datenzubereitung/grid_convergence_20261209/tsf_vs_resolution.{png,pdf}` – x: Auflösung 64³ / 128³ / 256³, y: t_sf (Parabelscheitel der Heißgasmasse, aus `tsf_convergence.json`), jede Dichte als eigene Messreihe; links absolut (log), rechts normiert auf 256³; Fehler ± halber Snapshot-Abstand. Einmaliges Inline-Skript.
- Bild: Bei 0,1 cm⁻³ flach (innerhalb der Fehler), bei 0,5–1 cm⁻³ abflachend, bei 5–100 cm⁻³ von 128³ auf 256³ noch ähnlich steil wie von 64³ auf 128³ (normiert 64³: 0,72–0,77; 128³: 0,86–0,93).

## 2026-12-10 – Plot: Änderung von t_sf gegen die Dichte (Claude)

- Auf Nutzerwunsch `Praktikum_Datenzubereitung/grid_convergence_20261209/tsf_change_vs_density.{png,pdf}`: relative Änderung von t_sf (Parabelscheitel) bei Gitterverdopplung (64³→128³ und 128³→256³) gegen n_H (log), Werte beschriftet; Fehler aus dem halben Snapshot-Abstand beider Gitter fortgepflanzt (konservativ, ≈ ±2,5–4 %). Einmaliges Inline-Skript.
- Bild: 128³→256³ steigt monoton und nahezu linear in log n_H (≈ 3,4 % + 5,9 %·log₁₀ n_H, Residuen ≤ 1 %); 64³→128³ liegt durchgehend höher (≈ 3 % bei 0,1, ≈ 9–11 % bei 0,5–1, ≈ 17–20 % ab 5 cm⁻³). Ab 5 cm⁻³ nähern sich beide Kurven an, bei 100 cm⁻³ fallen sie zusammen – dort verkleinert die Verfeinerung den Effekt nicht mehr.
- Korrektur zum vorigen Punkt: Der lineare Fit lautet Δt_sf/t_sf(128³→256³) ≈ 4,4 % + 5,9 %·log₁₀(n_H / cm⁻³) (nicht 3,4 %); Residuen −0,7 bis +1,0 %.

## 2026-12-10 – Lineare Fits an die t_sf-Änderung gegen log n_H (Claude)

- Auf Nutzerwunsch je eine Gerade an beide Messreihen in `tsf_change_vs_density.{png,pdf}` (Plot vom selben Tag ersetzt, nur Fits ergänzt). Modell Δt_sf/t_sf = a + b·log₁₀(n_H/cm⁻³), gewichtet mit den fortgepflanzten Snapshot-Fehlern, Parameterfehler mit √χ²_red skaliert falls > 1. Werte in `tsf_change_vs_density_fits.json`.
- **Ergebnis:** 64³→128³: a = (10,6 ± 1,3) %, b = (5,9 ± 1,2) %/Dekade, χ²_red = 1,07. 128³→256³: a = (4,4 ± 1,1) %, b = (5,8 ± 1,1) %/Dekade, χ²_red = 0,07 (Fehler konservativ überschätzt).
- **Interpretation (vorsichtig):** Beide Geraden haben **dieselbe Steigung** (≈ 5,8–5,9 % pro Dekade); die Verfeinerung senkt nur den Achsenabschnitt (bei 1 cm⁻³ von 10,6 auf 4,4 %, Faktor ≈ 2,4). Der dichteunabhängige Anteil der Auflösungsabhängigkeit konvergiert also, der dichteabhängige Anteil (≈ 6 % pro Dekade) wird durch die Verdopplung 128³→256³ nicht kleiner. Deshalb liegen bei hohen Dichten beide Änderungen ähnlich hoch (keine Konvergenz), bei niedrigen Dichten fällt die zweite Änderung auf ≈ 0. Nur drei Gitter und sieben Dichten; die lineare Form in log n_H ist eine empirische Beschreibung.

## 2026-12-10 – Gesamtbild in NOTIZEN.md überarbeitet (Hinweis des Nutzers) (Claude)

- Der Nutzer wies darauf hin, dass (a) „das grobe Gitter kühlt numerisch zu früh“ eine Vermutung ist und (b) die Auflösungen bereits **vor** dem Cooling einen Zeitversatz zeigen (grobes Gitter größer und langsamer). Beides trifft zu.
- Korrektur: Das Gesamtbild in `NOTIZEN.md` unterscheidet jetzt gemessen [M] und Vermutung [V], enthält den Zeitversatz t₀ (Fit R = R_ST(t + t₀), Eintrag vom selben Tag) als eigenen Punkt und ersetzt die vereinfachte Aussage ΔR/R ≈ 0,4 Δt/t durch R_sf = R_ST(t_sf + t₀) mit zwei gegenläufigen Effekten. Der Vorsprung erklärt 17–43 % der t_sf-Verschiebung; der Rest bleibt ungeklärt (Hypothese: numerische Überkühlung).
- Offener Test, um Messversatz und echten Vorsprung zu trennen: Schockradius mit Unterzellgenauigkeit aus dem radialen Dichteprofil (z. B. Halbwertsstelle des Dichtesprungs) bestimmen und t₀ erneut fitten. Nur CPU.

## 2026-12-10 – Herkunft des Zeitversatzes t₀: Messartefakt der Schockfront, kein dynamischer Vorsprung (Claude)

- **Auftrag des Nutzers:** genauer untersuchen, ob das grobe Gitter dynamisch vorausläuft oder die Schockkante nur systematisch zu weit außen gemessen wird.
- **Neues Skript:** `Praktikum_Datenzubereitung/analyze_time_offset.py`. Für fünf Messgrößen Q wird Q(t) = Q_ST(t + t₀) gefittet (ln Q, Fenster 0,3–0,8 t_sf(256³), nur vor der eigenen Schalenbildung; adiabatische Sedov–Taylor-Referenz aus `sedov_analytic.py`, Umgebungsdruck aus dem Anfangszustand): `R_kante` (bisherige Diagnose, steilster Abfall, ganze Δx), `R_halb` (Halbwertsstelle des Dichtesprungs außerhalb des Schalenmaximums, unterzellgenau interpoliert), `R_masse` (massengewichteter mittlerer Radius des 3D-Radialprofils bis 1,25 R_ST, Referenz mit gleichem r_cut), `P_innen` (volumengewichteter Druck der Mittelebene, r < 0,4 R_ST), `p_radial` (radialer Impuls ∫4πr²ρv_r dr aus Ringmitteln der Mittelebene). Ausgaben `grid_convergence_20261209/time_offset_origin.{png,pdf,json}`.
- Fehler beim Entwickeln: Die analytische Impulsreferenz war zunächst nur bis 0,87 R_ST integriert (Faktor ≈ 5,5 zu klein, Fit an der Grenze); korrigiert vor der Auswertung.
- **Ergebnis t₀ in % von t_sf(256³), 64³ / 128³ / 256³ (für alle Dichten nahezu gleich, Beispiel 1 cm⁻³):**
  - R_kante: 6,2 / 3,6 / 1,9 – halbiert sich mit Δx.
  - R_halb: 6,9 / 3,2 / 1,7 – gleicher Versatz auch bei unterzellgenauer Messung.
  - R_masse: 1,9 / 1,1 / 1,2 – **kein systematischer Vorsprung** (Unterschied 64³–256³ ≈ 0,7 % statt ≈ 4–5 %). Gemessenes Verhältnis 64³/256³ = +0,26 %; ein echter Vorsprung wie bei R_kante würde +0,56 % ergeben (Empfindlichkeit geprüft).
  - p_radial: 1,4 / 2,2 / 1,5 – **kein Vorsprung**, nicht monoton (ein echter Vorsprung von 4,3 % t würde +2,6 % Impuls im groben Gitter bedeuten; gemessen 64³/256³ = +0,1 %).
  - P_innen: 4,4 / 1,6 / 1,0 – Trend vorhanden, aber im Zeitverlauf (unten im Plot) ein früher Druckmangel des 64³-Gitters (Q/Q_ST ≈ 0,76 bei 8 kyr, steigt auf ≈ 0,95), also ein abklingender Effekt der Anfangsphase (Einbringung mit nur 2 Zellen Radius), kein gleichmäßiger Vorsprung.
- **Interpretation (vorsichtig):** Nur Größen, die die **Lage der Schockfront** messen (Kante, Halbwert), zeigen den Versatz ∝ Δx. Die **Massenverteilung** und der **Impuls** der Blase – also die Dynamik – laufen im groben Gitter nicht voraus. Der Versatz ist damit überwiegend eine Eigenschaft der numerisch verschmierten Front (die Front reicht im groben Gitter weiter nach außen, die Spitze wird abgeflacht, sodass auch die Halbwertsstelle nach außen rückt), kein dynamischer Vorsprung. Rest-Unsicherheit: ein echter Vorsprung ≲ 1 % t_sf bei 64³ ist mit R_masse nicht auszuschließen.
- **Revision früherer Aussagen:** Der Eintrag „Zeitversatz erklärt 17–43 % der t_sf-Verschiebung“ (Fit an R_kante) ist zu revidieren: Da die Dynamik nicht vorausläuft, erklärt ein Vorsprung praktisch **nichts** an der früheren Schalenbildung; diese muss nahezu vollständig andere Ursachen haben (Hypothese weiterhin: numerische Überkühlung). Ebenso ist der zu große gemessene R (R/R_ST 1,04 → 1,02 → 1,01) als Messversatz der Front einzuordnen.

## 2026-12-10 – Prüfung: Rundung auf Zellränder als Ursache des scheinbaren Vorsprungs? (Claude)

- **Idee des Nutzers:** Die Front liegt irgendwo innerhalb einer Zelle, gemessen wird aber der Zellrand; der Rundungsfehler ist im groben Gitter größer (bis zu einer großen Zelle) und täuscht so einen Vorsprung ∝ Δx vor.
- **Test:** Abweichung vom Sedov–Taylor-Radius in Zelleinheiten, gemittelt über 0,3–0,8 t_sf (Funktionen aus `analyze_time_offset.py`, Inline-Auswertung), für die gerundete Kantenmessung und die unterzellgenau interpolierte Halbwertsstelle.
- **Ergebnis (1 cm⁻³; 0,1 und 100 cm⁻³ gleich):** (R_kante − R_ST)/Δx = +0,50 ± 0,28 / +0,60 ± 0,28 / +0,66 ± 0,30 (64³ / 128³ / 256³); (R_halb − R_ST)/Δx = +0,56 ± 0,12 / +0,53 ± 0,08 / +0,57 ± 0,10; (R_kante − R_halb)/Δx = −0,06 / +0,07 / +0,09 (Streuung ±0,22–0,29).
- **Interpretation:** (1) Die Rundung existiert: Sie erzeugt die Sägezahn-Sprünge der Kantenmessung (Streuung ≈ ±0,3 Zellen), verschiebt aber **im Mittel nicht** nach außen – die Kante wird auf die nächstliegende Bin-Grenze gesetzt, gemittelt gleich der interpolierten Messung. (2) Beide Messungen liegen systematisch ≈ **0,55 Zellen** außerhalb von Sedov–Taylor, und zwar in Zellen konstant für alle Auflösungen und Dichten. Ein fester Versatz in Zellen ist in pc ∝ Δx und erscheint im Zeitfit als Vorsprung des groben Gitters. Ursache ist demnach die Lage der numerisch verschmierten Front (≈ ½ Zelle nach außen), nicht die Rundung. Kernaussage des Nutzers bestätigt: Der scheinbare Vorsprung ist ein Messeffekt in der Größenordnung einer Zelle, keine Dynamik.

## 2026-12-10 – Extrapolation des Radius auf Δx → 0 (Vorschlag des Nutzers weitergedacht) (Claude)

- **Vorschlag des Nutzers:** eine Funktion an die diskreten Punkte fitten, um das Diskretisierungsproblem zu lösen. Einordnung: Ein Fit über die **Zeit** mittelt die Rundungssprünge (±0,3 Zellen) heraus, nicht aber den festen Versatz von ≈ 0,55 Zellen, der in jedem Punkt steckt (der Zeitversatz-Fit war bereits ein solcher Kurvenfit). Weil der Versatz in Zellen konstant ist, gilt R_gemessen ≈ R_wahr + c·Δx; ein Fit über die **Auflösung** mit Extrapolation Δx → 0 entfernt ihn.
- **Umsetzung:** Mittleres R/R_ST über 0,3–0,8 t_sf(256³) je Auflösung (aus `analyze_time_offset.py`), Gerade in Δx/R_sf = 1/16, 1/32, 1/64, Achsenabschnitt = Wert bei Δx → 0. Ergebnis `grid_convergence_20261209/radius_extrapolation_dx0.json`.
- **Ergebnis:** Halbwertsradius extrapoliert auf R/R_ST = 0,997–1,000 für alle sieben Dichten (64³: 1,055–1,060; 128³: 1,026–1,027; 256³: 1,014–1,015). Kantenradius extrapoliert auf 1,004–1,007.
- **Interpretation:** Bei unendlicher Auflösung stimmt der gemessene Schockradius vor der Schalenbildung auf ≤ 0,3 % (Halbwert) bzw. ≤ 0,7 % (Kante) mit der analytischen Sedov–Taylor-Lösung überein. Der gesamte Überschuss bei endlicher Auflösung ist der zellgebundene Frontversatz. Bestätigt zugleich, dass Energie, Einbringung und Solver die Sedov–Taylor-Dynamik korrekt wiedergeben.
- Plot dazu auf Nutzerwunsch: `grid_convergence_20261209/radius_extrapolation_dx0.{png,pdf}` (R/R_ST gegen Δx/R_sf je Dichte, Geradenfit, ★ = Extrapolation Δx → 0; links Halbwert, rechts Kante). Einmaliges Inline-Skript aus `radius_extrapolation_dx0.json`.

## 2026-12-11 – Grenzfall Δx → 0 im Plot R_sf gegen n_H (Claude)

- **Auftrag des Nutzers:** die analytische Sedov–Taylor-Lösung für Δx → 0 in den doppelt logarithmischen Plot einfügen.
- **Umsetzung:** `plot_grid_convergence.py`, Funktion `plot_radius_vs_density`: Da die Simulation bei Δx → 0 Sedov–Taylor folgt (Extrapolation vom 10.12.), ist R_sf,∞ = R_ST(t_sf,∞). t_sf je Gitter = Parabelscheitel der Heißgasmasse (`time_markers` aus `analyze_tsf_convergence.py`), t_sf,∞ = t₂₅₆ + (t₂₅₆ − t₁₂₈) (erste Ordnung); Fehler = Größe der Extrapolation |t₂₅₆ − t₁₂₈| (mind. halber Snapshot-Abstand), ΔR/R = 0,4 Δt/t. Schwarze Sterne mit gepunktetem Potenzgesetz-Fit in `grid_convergence_radius_vs_density.{png,pdf}`; Werte unter `radius_vs_density.points.dx0` bzw. `fits.dx0` in `grid_convergence_summary.json`.
- **Ergebnis:** R_sf,∞ = (18,92 ± 0,12) pc · n_H^(−0,419 ± 0,003). Einzelwerte (t_sf,∞ / R): 0,1: 98,7 kyr / 49,6 pc; 0,5: 40,9 / 25,3; 1: 28,3 / 19,0; 5: 11,8 / 9,7; 10: 8,07 / 7,25; 50: 3,23 / 3,64; 100: 2,16 / 2,70 pc. Gegenüber 128³ (18,36 n^−0,437) +3 % bei 1 cm⁻³ und ≈ +10 % bei 100 cm⁻³.
- **Einschränkung:** Bei 10–100 cm⁻³ ist t_sf nicht im asymptotischen Bereich (Änderung pro Verdopplung wird nicht kleiner); die Extrapolation erster Ordnung ist dort eher eine **untere Schätzung**, R_sf,∞ könnte noch etwas größer sein. Bei 0,1–5 cm⁻³ belastbar.
- Nachtrag 11.12.2026: Auf Nutzerwunsch Sterne und Fehlerbalken der Δx → 0-Werte aus `grid_convergence_radius_vs_density.{png,pdf}` entfernt; die analytische Lösung ist nur noch als schwarze gestrichelte Linie (Potenzgesetz-Fit, Formel in der Legende) eingezeichnet. Zahlenwerte unverändert in `grid_convergence_summary.json`.

## 2026-12-11 – Plot der verwendeten Kühlfunktion (Claude)

- **Auftrag des Nutzers:** Kühlrate gegen Temperatur mit der verwendeten Kühlfunktion, wenn möglich für die verschiedenen Dichten.
- **Prüfung des Codes (Originalbaum `.venv/mach-sweep-original/astronomix-fd-riemann`):** `dtemperature_dt` rechnet dT/dt = −(γ−1) ρ μ/(μ_e μ_H) Λ(T), d. h. Kühlrate pro Volumen n_e n_H Λ(T) mit n_e = ρ/(μ_e m_p), n_H = ρ/(μ_H m_p), T = μ m_p P/(k_B ρ); X = 0,76, Z = 0,02 (Standard `CoolingParams`) → μ = 0,590, μ_e = 1,136, μ_H = 1,316. Tabelle Schure et al. (2009) von 10^3,8 bis 10^8,16 K, Floor 10⁴ K. Damit ist der offene Prüfpunkt „Kühlkonvention“ teilweise geklärt: Die μ-Korrektur ist physikalisch üblich umgesetzt. **Kleine Inkonsistenz (offen):** Unsere Skalierung nutzt μ = 0,61 und ρ = 1,4 m_H n_H, der Kühlcode dagegen μ = 0,590 und n_H = X ρ/m_p ≈ 1,06 n_H(Skalierung) → Kühlrate ≈ 13 % höher und Temperatur ≈ 3 % niedriger als in unserer Skalierung angenommen. Für den KO15-Faktor 0,65 allein nicht ausreichend, aber zu berücksichtigen.
- **Neues Skript:** `Praktikum_Datenzubereitung/plot_cooling_function.py` (liest die Tabelle direkt aus dem Originalcode). Ausgabe `grid_convergence_20261209/cooling_function.{png,pdf,json}`: (1) Λ(T), Maximum bei 9,1·10⁴ K, starke Kühlung 10⁵–10⁶ K; (2) n_e n_H Λ für die sieben Dichten; (3) Kühlzeit t_cool = (3/2) n k_B T/(n_e n_H Λ) für die sieben Dichten, dazu frisch geschocktes Gas bei t_sf (T_s = 3/16 μ m_p v_s², v_s = 0,4 R_sf/t_sf aus 256³, Dichte 4 n_H) und t_sf.
- **Ergebnis Schockgas bei t_sf (T_s; t_cool; t_sf):** 0,1: 5,2·10⁵ K; 52,8 kyr; 97,6 kyr. 1: 9,5·10⁵ K; 16,9; 27,5. 10: 1,8·10⁶ K; 4,4; 7,5. 50: 3,0·10⁶ K; 4,1; 2,9. 100: 3,7·10⁶ K; 3,0; 1,9 kyr. Bei 0,1–10 cm⁻³ ist t_cool des frischen Schockgases ≈ 0,5–0,6 t_sf (physikalische Kühlung wirksam); bei 50–100 cm⁻³ ist es **länger** als t_sf (≈ 1,4–1,6 t_sf).
- **Interpretation (vorsichtig):** Bei hohen Dichten kann das frisch geschockte Gas allein die Schalenbildung zum gemessenen Zeitpunkt kaum erklären; Gas mittlerer Temperatur (10⁵–10⁶ K, z. B. älteres Schockgas oder numerisch gemischtes Gas an Front und Kontaktfläche) trägt relativ mehr bei. Das passt zur Hypothese, dass numerisches Overcooling bei hohen Dichten stärker wirkt. Abschätzung beruht auf Sedov–Taylor-Schockgeschwindigkeit und Kompression 4; kein direkter Nachweis.
- Nachtrag 11.12.2026: Auf Nutzerwunsch Temperaturachse von `cooling_function.{png,pdf}` auf 10²–10¹² K erweitert (`plot_cooling_function.py --t-range`, Standard jetzt 10² 10¹²). Außerhalb der Tabelle (T < 10^3,8 K und T > 10^8,16 ≈ 1,4·10⁸ K) liefert astronomix Λ = 0 (`_evaluate_piecewise_power_law`); diese Bereiche sind grau markiert, keine Werte extrapoliert. Hinweis: Das frisch eingebrachte Explosionsgas ist anfangs heißer als 1,4·10⁸ K (Abschätzung ≈ 10⁹ K bei 1 cm⁻³ und R_inj = R_sf/8) und kühlt im Code dort gar nicht; physikalisch wäre die Kühlung bei diesen Temperaturen (Bremsstrahlung) ohnehin schwach – vermutlich vernachlässigbar, nicht geprüft.

## 2026-12-11 – 128³ gegenüber dem Grenzfall Δx → 0 (Claude)

- Frage des Nutzers: Wie weit liegt 128³ von der Lösung für Δx → 0 entfernt? Vergleich Parabel-t_sf (128³) mit t_sf,∞ (Extrapolation erster Ordnung, Eintrag 11.12.) und gemessenem R_sf (128³) mit R_ST(t_sf,∞):
  - t_sf 128³ gegen ∞: 0,1: +0,9 %; 0,5: −4,3 %; 1: −6,9 %; 5: −13,8 %; 10: −16,8 %; 50: −22,8 %; 100: −25,0 %.
  - R_sf 128³ gegen ∞: 0,1: +1,1 %; 0,5: −2,8 %; 1: −3,3 %; 5: −3,7 %; 10: −7,4 %; 50: −10,0 %; 100: −9,2 % (gemessener Radius enthält zusätzlich den Frontversatz von ≈ +0,55 Zellen ≈ +1,7 %).
- Bei 10–100 cm⁻³ sind die ∞-Werte untere Schätzungen (t_sf dort nicht konvergiert) → die Abweichungen von 128³ sind dort eher noch größer.
- Nachtrag 11.12.2026: Auf Nutzerwunsch wieder der Tabellenbereich (10^3,8–10^8,16 K) als Standard für `cooling_function.{png,pdf}`; der erweiterte Bereich bleibt über `--t-range 1e2 1e12` möglich. Feststellung (Λ = 0 außerhalb der Tabelle) bleibt gültig.

## 2026-12-11 – Erklärung der Turbulenz-Forcierung; versehentliche GPU-Initialisierung (Claude)

- **Vorfall (ohne Freigabe):** Beim Nachschlagen des Paketpfads führte Claude auf `compgpu1` `python -c "import astronomix ..."` **ohne** `JAX_PLATFORMS=cpu` aus. JAX initialisierte dabei kurz die CUDA-Geräte des Knotens (Warnungen `CUDA_ERROR_TOO_MANY_PEERS`); es wurde nichts gerechnet, der Prozess endete nach wenigen Sekunden, kein Restprozess (geprüft mit `pgrep`). Verstoß gegen die GPU-Freigaberegel; künftig Paketpfade nur per `find` bzw. Python-Aufrufe nur mit `JAX_PLATFORMS=cpu`.
- **Frage des Nutzers:** Antriebsskala der Turbulenz in Box- oder pc-Einheiten konstant halten? Wie funktioniert die Turbulenz?
- **Geprüfter Code:** Die Mach-Kalibrierung (`run_turbgen_cfl_repeats.py`, Overlay-`anfangsmedium.py`) nutzt den TurbGen-Port `astronomix/_modules/_turbulence_driving` (Federrath et al. 2010/2022): Beschleunigungsfeld als Summe von Fourier-Moden mit Wellenzahlen k_min = 2 bis k_max = 6 **in Einheiten von 2π/L** (also Boxeinheiten, Wellenlängen L/2 bis L/6), Ornstein-Uhlenbeck-Zeitkorrelation mit Turnover-Zeit T = L/(k_driving · v) (k_driving = 0,6, v = Zielgeschwindigkeit), rein solenoidal (Gewicht 1), 10 Muster pro Turnover, Amplitude automatisch auf die Zielgeschwindigkeit geregelt. (Die ältere `legacy_ou`-Variante im installierten astronomix nutzt dagegen eine physikalische Wellenzahl k_f = 4 bei L = 1, Spektrum ∝ k⁶ e^(−8k/k_pk).)
- **Einordnung (Vorschlag, offen zur Abstimmung):** Bei L = 4 R_sf(n) reicht die Box von ≈ 10 pc (100 cm⁻³) bis ≈ 200 pc (0,1 cm⁻³). Eine in pc feste Antriebsskala (z. B. 50 pc) passt in die kleinen Boxen nicht hinein; Antrieb in Boxeinheiten (k = 2–6) hält das Verhältnis Antriebsskala/R_sf für alle Dichten gleich (0,7–2 R_sf) und ist mit der „gleich großen Explosion“-Idee konsistent. Offen bleibt, ob die Machzahl je Dichte konstant oder über eine Larson-Beziehung (σ ∝ ℓ^0,5) skaliert wird.

## 2026-12-11 – Literatursuche zu den Fragen an den Gruppenleiter (Claude)

- Fragenliste des Nutzers (Box 3/4 R_sf, 256³→128³ gegen Overcooling, Box-Dichte, Endzeit, Machzahlen, Datenumfang, Felder) mit Literaturhinweisen in `NOTIZEN.md` („Fragen an den Gruppenleiter“) abgelegt. Geprüfte Quellen: Kim & Ostriker 2015 (arXiv:1410.1537, über Suchzusammenfassung), Hirashima et al. 2023 (arXiv:2311.08460, Volltext durch Hilfsagent gelesen: 64³-Voxel, 60 pc, Ausgabe 0,1 Myr nach Explosion, Felder ρ, T, v mit log-Normierung, 100 Testfälle, Trainingsumfang/Dichten/Machzahlen nicht angegeben), Hirashima et al. 2025 (ApJ 987, 86, arXiv:2410.23346, nur Abstract), Martizzi et al. 2015, Zhang & Chevalier 2019, Haid et al. 2016 (nur Abstracts/Suchzusammenfassungen). Aussagen aus Suchzusammenfassungen sind vor Zitieren in der Arbeit im Volltext zu prüfen.

## 2026-12-14 – Speicherplatz: alte Mach-Kalibrierungsdaten gelöscht (Claude)

- **Ausgangslage:** Home-Verzeichnis (NFS-Quota 100 GB) zu 93 % belegt (7,2 GB frei).
- **Analyse:** Größte Posten waren die Medien-Snapshots der Mach-Sweeps. Laut Manifest nutzt der aktuelle 20er-Mach-Sweep (`supernova_20_valid_machsweep_projectplot_gifs_20261120`) als Anfangszustände 17 Medien aus `mach_turbgen_solenoidal_implicit_cfl1_t2_20261119` (25 GB) und 3 aus `mach_turbgen_solenoidal_implicit_cfl0p1_t2_20261119_retry3` (3,8 GB). Diese bleiben erhalten.
- **Auf ausdrückliche Nutzeranweisung gelöscht:**
  - `Praktikum_Datenzubereitung/mach_calibration_snapshots_compgpu13_retry3/` (~15 GB): Kalibrierung vom 11.11.2026 (alte Forcierung, `forcing_amplitude` 3/9/15, 12 Medien mit je 32 Snapshots) samt Unterordner `supernova_phase2_10valid/` (alte 10er-Supernova-Serie, Ende 17.11.). Ergebnisse dieser Serie sind nur noch über die früheren Protokolleinträge nachvollziehbar.
  - `Praktikum_Datenzubereitung/mach_calibration/` (~0,3 GB): erste Kalibrierung vom 10.11.2026 (Amplituden 3/6/9).
  - Außerhalb des Projekts: alte Codex-CLI-Versionen in `~/.codex/packages/standalone/releases/` (außer 0.174.0/0.175.0), ~3,5 GB.
- Kein Manifest der aktuellen Mach- oder Sedov-Batches verwies auf die gelöschten Ordner (geprüft per Suche in allen `*.json`).
- **Ergebnis:** 25 GB frei (76 % belegt).
- **Offen:** Die aktuellen Medien-NPZ speichern alle 33 Snapshots (`states`, je ~1,27 GB). Eine Reduktion auf den Endzustand (`primitive_state`) würde ~27 GB sparen, aber die Zeitentwicklung verwerfen – Nutzerentscheidung ausstehend. pip-/micromamba-Cache (~7 GB) noch nicht geleert.

## 2026-12-14 – Zuordnung dv → Machzahl aus dem 20er-Mach-Sweep (Claude)

- **Ziel (Nutzer):** Für die Trainingsdaten pro Lauf Dichte und Ziel-Machzahl (ggf. k) vorgeben; dafür aus dem Sweep vom 19.11. ablesen, welches dv welche Machzahl liefert.
- **Neues Skript:** `Praktikum_Datenzubereitung/analyze_mach_calibration.py` (nur CPU). Liest die Snapshot-NPZ der 20 Läufe (`mach_turbgen_solenoidal_implicit_cfl1_t2_20261119`, die drei 100-cm⁻³-Läufe dv 2/2,5/3 aus `..._cfl0p1_..._retry3`), berechnet die Machzahl-Zeitreihen (räumliches Mittel der lokalen Machzahl wie in der Sweep-Tabelle, dazu massengewichtet) und mittelt über t = 1,5–2 (Codezeit). Ausgabe in `mach_mapping_20261214/`: `mach_mapping.{png,pdf,json}`, Zwischenspeicher `mach_timeseries.json`.
- **Skalierungsannahme [V, aus den Codeeinheiten abgeleitet]:** v₀ = √(p₀/ρ₀) hängt nur von T_ref = 10⁴ K und μ ab, die Zeiteinheit ist L/v₀. Ohne Kühlung ist das Medium in Codeeinheiten für jede Box gleich; die Kühlung geht über t_cool/t_cross ∝ 1/(n_H·L) ein. Bei gleichem k (Boxeinheiten) und dv sollte die Machzahl daher nur von n_H·L abhängen. Sweep: n_H·L = 10/100/1000/10⁴ pc cm⁻³ (alle Boxen 100 pc); neue Boxen L = 4 R_sf (256³-Fit): n_H·L ≈ 20 (0,1) … 1035 (100 cm⁻³), also innerhalb des Sweeps. Nicht durch einen Lauf in einer anderen Boxgröße bestätigt.
- **Ergebnis (Fit M = a·dv^b je n_H·L, Interpolation in log n_H·L):** benötigtes dv für M = 0,25/0,5/1/2/3: 0,1 cm⁻³: 0,42/0,74/1,31/2,32/3,24; 1: 0,44/0,78/1,36/2,40/3,33; 10: 0,46/0,84/1,53/2,78/3,95; 100: 0,49/0,93/1,79/3,43/5,02 (vollständig im JSON). dv < 1 und dv > 3 liegen außerhalb des gemessenen Bereichs (Extrapolation des Fits).
- **Auffälligkeit (offen):** Bei n_H·L ≥ 1000 (10 und 100 cm⁻³ im Sweep) springt die Machzahl im **letzten** gespeicherten Zustand (t = 2, = `primitive_state`, also SN-Startzustand) um +10–30 % gegenüber den Snapshots davor (z. B. 100 cm⁻³, dv 2,5: 1,37 → 1,76); der Median von P/ρ fällt von 2,17 auf 1,20 (nh10, dv 1,5), Maximum von 3,4 auf 1,5. Bei n_H·L = 10–100 kaum Effekt. `primitive_state` ist identisch mit dem letzten Snapshot. Laut `_time_loop.py` werden Zwischen- und Endzustand gleich aufgezeichnet (Zustand nach einem vollständigen Schritt); Kühlung läuft im Schritt vor der Hydro-Entwicklung. Ursache **nicht geklärt**. Folgen: (1) Die End-Machzahlen der Sweep-Tabelle (KONTEXT) sind bei 10/100 cm⁻³ höher als das stationäre Mittel; (2) die damaligen SN-Läufe starteten von diesen Endzuständen. Vor den Trainingsdaten klären (z. B. kurzer CPU/GPU-Test mit dichter Ausgabe um t_end, Endzustand gegen den Zustand einen Schritt vorher). Für die neuen Boxen betrifft es vor allem 50/100 cm⁻³ (n_H·L ≈ 700–1000).
- **Weitere Beobachtung:** Bei n_H·L ≥ 1000 und dv = 1 sinkt die Machzahl über die ganze Laufzeit langsam (nicht ganz stationär).

## 2026-12-14 – Ursache des Machzahl-Sprungs im Endzustand: Floor-„Revert“ der Kühlung (Claude)

- **Ausgangslage:** Sprung der Machzahl im letzten gespeicherten Zustand bei n_H·L ≥ 1000 (Eintrag oben). Der Nutzer hatte einen GPU-Kurztest mit `autocvd` freigegeben; er wurde **nicht gestartet**, weil die Ursache vorher ohne GPU geklärt werden konnte.
- **Befund aus den vorhandenen Daten:** Im Log von `nh10p0_dv1p5` ist der letzte Schritt nur dt = 3,4·10⁻⁵ lang (Kürzung auf t_end, sonst dt ≈ 5·10⁻⁴); in genau diesem Schritt fällt die innere Energie von 3,30 auf 1,80 (Codeeinheiten), bei 0,1 cm⁻³ bleibt sie gleich (1,29).
- **Ursache im Code** (`astronomix/_modules/_cooling/_cooling.py`, Originalbaum): Nach dem impliziten Kühlschritt gilt `CoolingParams.clamp_to_floor = False` (Standard, von unseren Skripten nicht gesetzt). Dann wird für jede Zelle, deren Update unter den Floor (10⁴ K) fallen würde, **das gesamte Update verworfen** („Revert“) – die Zelle kühlt in diesem Schritt gar nicht. Die Docstring nennt das „non-monotone in dt“ und empfiehlt Klemmen auf den Floor nur zusammen mit Crush-Kontrolle (`max_cooling_fraction` oder `resolution_limiter_alpha`).
- **CPU-Einzelzelltest** (`mach_mapping_20261214/cooling_revert_test.py`, nur CPU): Zelle bei T ≈ 2,1 bzw. 3,3 T_floor, 100-pc-Box. Bei 10 cm⁻³: dt = 3,4·10⁻⁵ → T sinkt auf 52 % bzw. 36 %; dt = 5·10⁻⁴ und 2,6·10⁻³ → implizit 42 %/38 % bzw. 28 %/25 %, also unter dem Floor → **Revert, keine Kühlung (100 %)**. Bei 0,1 cm⁻³ kein Revert. Das erklärt den Sprung vollständig: In normalen Schritten bleibt das Medium bei hohen n_H·L künstlich warm, im verkürzten letzten Schritt kühlt es plötzlich.
- **Folgen:**
  1. Media bei n_H·L ≳ 1000: Kühlung des warmen Gases weitgehend unterdrückt; die Machzahl-Zeitreihe gilt für zu warmes Gas, der gespeicherte Endzustand ist teilweise gekühlt (Artefakt des kurzen Schlussschritts). Betrifft die 10- und 100-cm⁻³-Media des Sweeps und damit deren SN-Läufe.
  2. **Auch die Sedov-/Schalenbildungsläufe** (Gitterstudie) nutzen denselben Standard. Wo das dichte Schalengas in einem Schritt unter den Floor fallen würde, wird nicht gekühlt; da dt ∝ Δx, hängt das von der Auflösung ab. Ob und wie stark das t_sf und die Nichtkonvergenz bei hohen Dichten beeinflusst, ist **offen** [V] – nicht geprüft.
  3. Die dv→Machzahl-Zuordnung für 50/100 cm⁻³ ist vorläufig.
- **Vorschlag (offen, mit Nutzer/Gruppenleiter abzustimmen):** Für die Trainingsdaten `clamp_to_floor=True` zusammen mit `max_cooling_fraction` (z. B. 0,3) oder dem Kühl-Auflösungsbegrenzer testen; Vergleichslauf Revert gegen Klemmen für ein Medium (10 cm⁻³, 100 pc) und einen Sedov-Fall (z. B. 100 cm⁻³, 128³). Dafür ist eine Skriptoption nötig (die Overlay-Skripte setzen die Parameter nicht) und eine neue GPU-Freigabe.

## 2026-12-14 – Start Vergleichstest Floor-Behandlung der Kühlung (Claude)

- **Freigabe:** Nutzer am 14.12.2026: „Du kannst die runs auch selber starten, solange die gpus nicht belegt sind“; GPU-Auswahl über `autocvd` (nur freie GPUs).
- **Code (Originaldateien des Overlays unverändert):**
  - `measure_homogeneous_shell_formation.py`: optionale Umgebungsvariablen `ASTRO_COOLING_CLAMP_TO_FLOOR` und `ASTRO_COOLING_MAX_FRACTION` ersetzen beim Start `clamp_to_floor`/`max_cooling_fraction` der Schure-Kühlung; ohne Variablen unverändertes Verhalten. Die verwendeten Werte stehen neu in den Metadaten (`cooling_clamp_to_floor`, `cooling_max_cooling_fraction`). Hinweis: Der SHA256 dieses Diagnoseskripts ändert sich damit gegenüber älteren Manifesten.
  - Neu `medium_cooling_variant.py`: startet das Overlay-`anfangsmedium.py` mit denselben Umgebungsvariablen; Sidecar `<output>.cooling_override.json`.
  - CPU-Prüfung: In beiden Pfaden liefert der Cooling-Builder `clamp_to_floor=True`, `max_cooling_fraction=0.3`.
- **Läufe** (`Praktikum_Datenzubereitung/cooling_floor_test_20261214/`, Launcher `run_cooling_floor_test.py`, Status in `manifest.json`), alle mit `clamp_to_floor=True`, `max_cooling_fraction=0.3`, sonst identische Eingaben/Argumente wie die Referenzläufe mit Revert:
  - `sedov_nh100_128_clamp` (Referenz `sedov_scaled_shell_formation_20261209_2p5x/nh100_schure`, 128³, ≈ 75 min erwartet) – GPU 7
  - `sedov_nh100_64_clamp` (Referenz `..._grid64/nh100_schure`, 64³, wenige Minuten) – GPU 8
  - `medium_nh10_dv1p5_clamp` (Referenz `mach_turbgen_solenoidal_implicit_cfl1_t2_20261119/nh10p0_dv1p5`, Box 100 pc, mit Snapshots ≈ 1,2 GB) – GPU 9
  - Host `compgpu1` (TITAN Xp), gestartet 14.12.2026 per `setsid nohup` (kein Zellij-Pane). Nicht erneut starten; Manifest prüfen.
- **Zweck:** Prüfen, ob Klemmen statt Revert (a) den Machzahl-Sprung beseitigt und das Medium kühler/stationär macht, (b) t_sf bei 100 cm⁻³ verschiebt und die 64³/128³-Abweichung verkleinert.

## 2026-12-14 – Ergebnis Vergleichstest Floor-Behandlung (Claude)

- Alle drei Läufe fertig (Manifest `Praktikum_Datenzubereitung/cooling_floor_test_20261214/manifest.json`, GPUs 7/8/9 auf compgpu1): 64³ ≈ 3 min, Medium ≈ 53 min, 128³ ≈ 76 min. Auswertung `Praktikum_Datenzubereitung/cooling_floor_test_20261214/compare_cooling_floor.py` → `cooling_floor_medium.{png,pdf}`, `cooling_floor_summary.json`.
- **Sedov 100 cm⁻³ (Gitterstudie):** Klemmen + 30-%-Kappe ändert bis t_sf praktisch nichts: Heißgasmasse bis t_sf max. 3·10⁻⁵ (64³) bzw. 5·10⁻⁶ (128³) relativ; t_sf 1,384/1,602 kyr (argmax) und M_hot,max 199,6/215,6 M☉ wie mit Revert. Danach ≤ 6 % (64³) bzw. ≤ 1,3 % (128³). → Die Revert-Einstellung erklärt die t_sf-Nichtkonvergenz der Gitterstudie **nicht**; die Ergebnisse der Gitterstudie bleiben gültig.
- **Medium 10 cm⁻³, dv 1,5, Box 100 pc (n·L = 1000):** stark verschieden.
  - Machzahl (t = 1,5–1,95): Revert 0,75 ± 0,01, Klemmen **1,22 ± 0,02**; Endwert Revert 0,96 (Sprung), Klemmen 1,17 (kein Sprung).
  - Median P/ρ: Revert 2,14 (Gas ≈ 2·10⁴ K, ungekühlt), Klemmen 0,80; σ(ln ρ): 0,22 gegen **0,46** (doppelte Dichteschwankung).
  - **Neue Auffälligkeit (Klemmen):** 92 % des Volumens bzw. 88 % der Masse liegen im Endzustand **unter** dem Floor (P/ρ < 1,03), Minimum P/ρ = 0,17 (≈ 1700 K). Ursache [V]: adiabatische Expansion kühlt Gas unter 10⁴ K, und weder Floor (wirkt nur auf Zellen oberhalb) noch Heizung (`heating_rate` = 0) bringen es zurück; unterhalb 10^3,8 K kühlt die Tabelle nicht. Physikalisch für ein 10⁴-K-Modell fragwürdig.
- **Folgerungen:** (1) Für die Trainingsdaten (Medium + SN) ist die Floor-Behandlung entscheidend, für die reine Schalenbildung im homogenen Medium nicht. (2) Mit Klemmen entsteht ein nahezu isothermes Medium mit höherer Machzahl bei gleichem dv → die dv→Machzahl-Zuordnung muss für hohe n·L neu kalibriert werden. (3) Offen: Gas unter dem Floor zusätzlich auf 10⁴ K anheben (z. B. konstante Heizung oder harter Temperaturboden) – mit Gruppenleiter abstimmen.

## 2026-12-14 – Datensatzgröße bei Hirashima et al. (Claude)

- Korrektur zum Eintrag vom 11.12.2026 („Trainingsumfang nicht angegeben“ galt nur für das Workshop-Paper arXiv:2311.08460): Hirashima et al. 2025 (ApJ, arXiv:2410.23346, HTML v2 durch Hilfsagent gelesen): „Our dataset includes 400 simulations using 300 for training and 100 for testing.“ Variiert wurde offenbar nur der Turbulenz-Seed (Wolke 10⁶ M☉, Radius 60 pc fest); Eingabe 64³ Voxel / 60 pc, Vorhersage 0,1 Myr. Hirashima et al. 2023 (MNRAS, arXiv:2302.00026, HTML v3): 300 Simulationen mit verschiedenen Seeds, 48-fache Augmentation (Spiegelungen × Achsentausch), 32³ Voxel / 60 pc. Validierungsanteil in beiden nicht angegeben. Vor Zitat im PDF prüfen.

## 2026-12-14 – Entscheidung Professor: 256³ ab n_H ≥ 10 cm⁻³, auf 128³ heruntergerechnet (Nutzer)

- **Entscheidung (laut Nutzer, nach Gespräch mit dem Professor):** Trainingsdaten für Dichten **n_H ≥ 10 cm⁻³** werden mit **256³** simuliert und anschließend auf **128³** heruntergerechnet, um das numerische Overcooling bei hohen Dichten zu verringern. Für n_H < 10 cm⁻³ gilt implizit weiter 128³ (nicht ausdrücklich bestätigt – offen).
- **Grundlage:** Gitterstudie – t_sf bei 128³ gegenüber 256³ zu früh um ≈ 9 / 13 / 14 % (10 / 50 / 100 cm⁻³), gegenüber 5 cm⁻³ ≈ 7 %.
- **Offene Umsetzungspunkte (Vorschläge Claude):**
  - Herunterrechnen konservativ: je 2×2×2 Zellen Masse, Impuls und Gesamtenergie summieren/mitteln und daraus ρ, v, P berechnen (nicht P und v direkt mitteln) → Masse, Impuls, Energie exakt erhalten.
  - Auch das turbulente Medium bei 256³ erzeugen (konsistenter Anfangszustand), Emulator-Eingabe = heruntergerechnetes Medium.
  - Hardware: 256³ passt nicht auf TITAN Xp (OOM 10,1 GiB am 09.12.); A100/H100/H200 nötig. SN-Lauf 256³ ≈ 70 min (A100); Mediumlauf 256³ nicht gemessen.
  - Speicher: nur die heruntergerechneten 128³-Zustände dauerhaft speichern (≈ 42 MB), 256³ (≈ 335 MB/Zustand) nur für wenige Kontrollfälle.
  - Auch 256³ ist bei 10–100 cm⁻³ nicht konvergiert (gegenüber Δx → 0 noch ≈ 9–14 % zu früh, untere Schätzung) – Overcooling wird verringert, nicht beseitigt.
  - Unabhängig davon offen: Floor-Behandlung der Kühlung (Klemmen + harter Boden) vor den Trainingsdaten festlegen.

## 2026-12-14 – Antworten des Professors zum Trainingsdatensatz (Nutzer)

- **Festlegungen (laut Nutzer):** Box **L = 4 R_sf**; Endzeit der Supernova **10 t_sf**; Antriebsskala **k fest** (bisher k = 2–6); Felder wie bisher (ρ, P, v_x, v_y, v_z); Auflösung 128³ für n_H < 10 cm⁻³, 256³ für n_H ≥ 10 cm⁻³ (auf 128³ heruntergerechnet; in den Testläufen zusätzlich als 256³ gespeichert).
- **Geplante Testläufe (Nutzer):** n_H = 0,1 und 100 cm⁻³ × M = 0,5 und 2; bei 100 cm⁻³ zusätzlich mit Klemmen + Kappe + Boden; zusätzlich die vier 100-cm⁻³-Läufe auch in 128³ zum Vergleich → 10 Läufe (Medium + SN).
- **Hinweis Claude [Abschätzung]:** Nach der Schalenbildung wächst R ≈ R_sf·(t/t_sf)^0,25–0,29 → bei 10 t_sf R ≈ 1,8–1,95 R_sf, die halbe Box ist 2 R_sf. Der Schock erreicht damit bis 10 t_sf voraussichtlich den Rand der periodischen Box (in turbulentem Medium in dünnen Kanälen früher). Vor den Trainingsdaten prüfen (z. B. homogener 64³-Lauf bis 10 t_sf, wenige Minuten).

## 2026-12-14 – CPU-Funktionstest harter Temperaturboden (Claude)

- `cooling_variants.py` (neu): Klemmen/Kappe über `ASTRO_COOLING_CLAMP_TO_FLOOR`/`ASTRO_COOLING_MAX_FRACTION`, harter Boden über `ASTRO_TEMPERATURE_FLOOR=1` (Einhängepunkt `SimulationConfig.per_step_update`: zu Schrittbeginn P ≥ P(ρ, T_floor) mit den Molekulargewichten der Kühlung). Genutzt von `measure_homogeneous_shell_formation.py` (Metadaten `cooling_variant`) und `medium_cooling_variant.py`.
- **Test (nur CPU, `JAX_PLATFORMS=cpu`):** Medium 32³, 10 cm⁻³, Box 100 pc, dv 1,5, t_end 0,6, Klemmen + Kappe 0,3, ohne/mit Boden. Ergebnis Endzustand: ohne Boden P/ρ min 0,29, Median 0,95, 72 % der Zellen unter dem Floor; **mit Boden P/ρ min 1,014, Median 1,034** (= Floor; 10⁴ K mit μ der Kühlung = 0,590 entspricht P/ρ = 1,034 in unserer Skalierung mit μ = 0,61), Rest knapp unter dem Floor nur aus dem letzten Schritt. Beide Läufe ohne Fehler. Testdateien nur im Job-Temp-Verzeichnis (nicht aufbewahrt).
- Nebenbefund bestätigt: Floor der Kühlung (10⁴ K, μ = 0,590) liegt 3,4 % über P/ρ = 1 der Skalierung (10⁴ K, μ = 0,61).

## 2026-12-19 – 64³-Test: Passt die Blase bis 10 t_sf in die Box L = 4 R_sf? (Claude)

- **Nutzerangaben 19.12.2026:** compgpu13 wieder nutzbar; 50 gespeicherte Zeitpunkte pro SN; ab n_H ≥ 10 cm⁻³ 256³ statt 128³; kurzer 64³-Test freigegeben.
- **Setup:** `Praktikum_Datenzubereitung/sedov_box_test_10tsf_20261219/` mit `reference_256fit.json` (R_sf = 18,57 pc·n^−0,428, t_sf = 27,04 kyr·n^−0,573 aus dem 256³-Fit; nur Eingabe für `prepare-scaled --reference-manifest`). `prepare-scaled --densities 0.1 100 --cells 64 --end-time-factor 10 --injection-cells 2 --smoothing-cells 1 --allow-boundary-contact --num-snapshots 200` (2/1 Zellen bei 64³ = 4/2 Zellen bei 128³ in pc). Boxen: 0,1 cm⁻³ L = 199,0 pc, t_end = 1012 kyr; 100 cm⁻³ L = 10,35 pc, t_end = 19,3 kyr.
- **Vorabschätzung des Skripts** (späte Steigung aus dem 2,5-t_sf-Fit): Randkontakt ≈ 1217 kyr (12,0 t_sf) bzw. 23,6 kyr (12,2 t_sf).
- **Zwei Varianten:** `revert/` (astronomix-Standard) auf GPUs 8/9, `floor/` (Klemmen + Kappe 0,3 + harter Boden, Umgebungsvariablen) auf GPUs 6/7; compgpu1, `autocvd`, gestartet 19.12.2026 per `setsid nohup`. Kühlvariante in den Logs bestätigt. Status in den Manifesten.

## 2026-12-19 – Ergebnis 64³-Test bis 10 t_sf in L = 4 R_sf (Claude)

- Alle vier Läufe gültig, je ≈ 8–9 min auf TITAN Xp (compgpu1, GPUs 6–9).
- **Frontradius** (steilster Dichteabfall, R/R_sf bei 1 / 2 / 5 / 8 / 10 t_sf): 0,1 cm⁻³: 1,00 / 1,19 / 1,56 / 1,81 / **1,94**; 100 cm⁻³: 1,00 / 1,19 / 1,50 / 1,75 / **1,88**. Halbe Box = 2 R_sf. Revert und Klemmen+Kappe+Boden liefern identische Fronten.
- **Randkontakt** (3D-Diagnose `max_relative_boundary_pressure_change` > 1 %, Revert): 0,1 cm⁻³ ab **≈ 9,1 t_sf** (bis 34 % Druckänderung an den Flächenmitten am Ende); 100 cm⁻³ nicht erreicht (max. 0,1 %). In der Variante mit Boden ist diese Diagnose verfälscht (siehe unten); die Mittelebene zeigt dort Störung ab 9,9 t_sf bei 0,1 cm⁻³.
- **Folgerung:** L = 4 R_sf reicht im homogenen Medium bei 0,1 cm⁻³ nur bis ≈ 9 t_sf; im turbulenten Medium (schnellere Kanäle) ist früherer Kontakt zu erwarten. Optionen (mit Professor abstimmen): Box 5 R_sf (halbe Box 2,5 R_sf; Δx = R_sf/25,6 bei 128³), Endzeit ≈ 8 t_sf, oder Randkontakt der periodischen Box in Kauf nehmen.
- **Neuer Befund Boden:** Der harte Boden nutzt die Floor-Temperatur der Kühlung (10⁴ K mit μ = 0,590 → P/ρ = 1,034), das ruhende Umgebungsgas der Skalierung hat aber P/ρ = 1 (10⁴ K mit μ = 0,61). Der Boden hebt die ganze Umgebung daher sofort um 3,4 % an (dadurch auch die Randdiagnose relativ zu P = 1 verfälscht). Vor den Trainingsdaten vereinheitlichen (z. B. Boden auf P/ρ = 1 der Skalierung oder Umgebungsdruck auf den Floor setzen) – offen.

## 2026-12-19 – Speicherorte für große Daten (Claude)

- Geprüft (nur lesend): `/export/scratch` 7,2 TB, ≈ 7,2 TB frei, eigenes Verzeichnis `/export/scratch/bgschwen` (leer); `/export/data` 1,8 TB, ≈ 1,1 TB frei, `/export/data/bgschwen` enthält 33 GB `pdemu` (Kopie des NeurIPS-2026-RealPDE-Datensatzes, projektfremd; davon 16 GB redundante `.tar.gz`). Beide Laufwerke geteilt; Quota und Backup-/Löschregeln nicht ermittelt (offen, bei IT erfragen). Home: ≈ 24 GB frei.
- **Nutzerentscheidung:** `pdemu` vorerst unverändert lassen; erst bei Platzbedarf über das Löschen (zuerst der Archive) entscheiden.
- Vorschlag (offen): Test- und Trainingsdaten auf `/export/scratch/bgschwen`, geprüfte Endfassung ggf. nach `/export/data/bgschwen`; im Repository nur Manifeste/Logs/kleine Auswertungen.
- **Nutzerentscheidung (19.12.2026, ersetzt den Vorschlag oben):** Alle neuen großen Daten (Test- und Trainingsläufe) direkt unter `/export/data/bgschwen` speichern, nicht auf scratch; Unnötiges wird später dort gelöscht. Angelegt: `/export/data/bgschwen/supernovae-thesis/` (leer). Bestehende Ergebnisse im Home bleiben, wo sie sind (nicht verschoben). Hinweis: Backup-Regeln für `/export/data` nicht bekannt.

## 2026-12-19 – Code für die 12 Testläufe und den 64³-Randtest vorbereitet (Claude, nichts gestartet)

- **Nutzerfestlegungen (19.12.2026):** 12 Testläufe (0,1 cm⁻³: M 0,5/2 × Revert/KKB, 128³; 100 cm⁻³: M 0,5/2 × Revert/KKB × 256³/128³), KKB = Klemmen + Kappe 0,3 + harter Boden; Medium mit CFL 1 auch bei 256³ (bei ungültigem Lauf Einzelwiederholung mit CFL 0,1); Medien mit Snapshots für GIFs (33); SN 50 Zeitpunkte bis 10 t_sf; Speicherort `/export/data/bgschwen/supernovae-thesis/`; `compgpu13` wieder nutzbar. Vor dem Start keine Läufe ohne ausdrückliche Freigabe.
- **Neu/geändert:**
  - `run_training_test.py` (neu): `prepare <dir>` legt je Fall ein Verzeichnis mit Befehlen im Manifest an (Box/t_sf aus 256³-Fit, dv aus `mach_mapping_20261214/mach_mapping.json`, Einbringung 4/2 Zellen bei 128³ bzw. 8/4 bei 256³, SN-Dauer 10 t_sf); `run <dir> --cells 128|256` belegt freie GPUs über autocvd (prüft GPU-Speicher: ≥ 11 GB für 128³, ≥ 39 GB für 256³), claimt Fälle per `.claim` und führt Medium → SN aus; Status je Fall in `status.json`.
  - `measure_homogeneous_shell_formation.py`: neue Optionen `--full-state-dir`, `--full-state-every` (werden vor dem Original-Parser entfernt); speichert vollständige 3D-Zustände (float32, `.npy`) plus `index.json` mit Zeiten. Mit 200 Diagnosezeitpunkten und jedem 4. Zustand → 51 Zustände (Start nach Einbringung bis 10 t_sf).
  - `run_homogeneous_supernova_sweep.py prepare-scaled`: neue Option `--reference-fit R_A R_B T_A T_B` (Box/Zeit aus Potenzgesetz-Fit).
- **Prüfungen (nur CPU):** `prepare` in ein Scratch-Verzeichnis: L = 199,0 pc / 10,35 pc, Δx = 1,555 / 0,0404 (256³) / 0,0808 pc (128³), dv 0,74/2,32 (0,1) und 0,93/3,43 (100), SN-Ende 1012 kyr bzw. 19,32 kyr. Gesamte Kette Medium → SN im Kleinformat (32³, kurze Zeiten, KKB) fehlerfrei; Zustände bei Index 0/4/8 inkl. Endzeit gespeichert; Boden wirkt in der SN-Phase (min P/ρ = 1,034). `prepare-scaled --reference-fit 18.57 -0.428 27.04 -0.573 --cells 64 --end-time-factor 10` liefert dieselben Boxen.
- **Bekannte Eigenheiten:** Das Diagnoseskript bewertet den Rand über |P − 1| an den Boxflächen; im turbulenten Medium ist das immer > 1 % → `shell_formation.status` dort meist „boundary_disturbed“ (nur Diagnose, kein Abbruch). Bei 100 cm⁻³, M = 2 liegt dv = 3,43 außerhalb des kalibrierten Bereichs (dv ≤ 3).
- **Speicherabschätzung:** 128³-Fall ≈ 1,4 GB Medium-Snapshots + 51 × 42 MB ≈ 3,5 GB; 256³-Fall ≈ 11 GB + 51 × 335 MB ≈ 28 GB → 12 Fälle ≈ 140 GB.

## 2026-12-19 – 64³-Randtest bis 10 t_sf (Claude, mit Nutzerfreigabe)

- **Freigabe:** Nutzer 19.12.2026 („Führe 1. den Testrun durch“). Host `compgpu14`, GPUs 1 und 2 (autocvd, vorher frei), wenige Minuten. Daten: `/export/data/bgschwen/supernovae-thesis/homogeneous_10tsf_64_20261219/`; Manifest-Kopie, Plot und Zusammenfassung im Repo unter `Praktikum_Datenzubereitung/homogeneous_10tsf_64_20261219/` (`boundary_test_10tsf.{png,pdf,json}`).
- **Setup:** homogen, Schure-Kühlung (Standard/Revert), 64³, Box L = 4 R_sf aus dem 256³-Fit (199,0 pc bzw. 10,35 pc), Einbringung 2/1 Zellen, Ende 10 t_sf (1012 bzw. 19,3 kyr), 200 Diagnosezeitpunkte; `prepare-scaled --reference-fit 18.57 -0.428 27.04 -0.573 --allow-boundary-contact`.
- **Ergebnis:** Schockradius (Kugelmittel, Δx-Raster) bei 2/5/10 t_sf: 1,19/1,56/**1,94** R_sf (0,1 cm⁻³) und 1,19/1,50/**1,88** R_sf (100 cm⁻³); Boxhälfte = 2 R_sf. Bei 0,1 cm⁻³ steigt der Druck an den Boxflächen ab **9,05 t_sf** um > 1 % (bis 34 % bei 10 t_sf) → Schock erreicht den Rand kurz vor Ende. Bei 100 cm⁻³ keine Randstörung (max. 0,06 %).
- **Interpretation (vorsichtig):** Im homogenen Fall passt 10 t_sf bei 4 R_sf gerade noch (100 cm⁻³) bzw. nicht ganz (0,1 cm⁻³, letzte ≈ 10 %). Im turbulenten Medium laufen Teile der Front in dünnen Kanälen voraus → Randkontakt dort früher zu erwarten. 64³ ist grob (Δx = R_sf/16); Radius auf ≈ 1 Zelle genau. Optionen zur Abstimmung: Box 5 R_sf (Boxhälfte 2,5 R_sf; Δx bei 128³ = R_sf/25,6) oder Endzeit ≈ 8 t_sf, oder Randkontakt am Ende in Kauf nehmen.

## 2026-12-19 – Start der 12 Testläufe (Claude, mit Nutzerfreigabe)

- **Freigabe:** Nutzer 19.12.2026: zuerst die 12 Testläufe, danach Entscheidung Box 5 R_sf oder Endzeit 8 t_sf. GPUs nur frei (autocvd), Läufe auf mehreren Knoten.
- **Vorbereitung:** `run_training_test prepare /export/data/bgschwen/supernovae-thesis/training_test_20261219` (Manifest dort; je Fall Verzeichnis mit `status.json`, `.claim`, Logs).
- **Verteilung (Start ≈ 14:15 MEZ, Runner per `setsid -f nohup`, SSH mit `HostKeyAlias`):**
  - 256³: `nh100_M0p5_revert_256`, `nh100_M2_revert_256` → compgpu11 GPU 2/3 (H100 95 GB); `nh100_M0p5_kkb_256`, `nh100_M2_kkb_256` → compgpu14 GPU 1/2 (A100 40 GB)
  - 128³: vier 0,1-cm⁻³-Fälle → compgpu10 GPU 4–7; `nh100_M0p5_revert_128`, `nh100_M2_revert_128` → compgpu8 GPU 2/7; `nh100_M0p5_kkb_128` → compgpu7 GPU 3 (alle A100 40 GB)
  - `nh100_M2_kkb_128`: keine weitere GPU frei; Warteschleife (aus der Claude-Sitzung, alle ≈ 2 min Startversuch auf compgpu14/10/8/7/9/11) startet ihn auf der ersten freien GPU.
  - compgpu1: alle TITAN Xp teilbelegt; compgpu13: kein SSH-Zugang (Schlüssel abgelehnt).
- **Anlauf geprüft:** Nach ≈ 1 min alle 11 Medien ohne Fehler, Fortschritt 3,5–75 %.
- Nachtrag: `nh100_M2_kkb_128` wurde von der Warteschleife auf **compgpu9 GPU 3** gestartet (14:08 UTC, autocvd stufte die GPU als frei ein; vorher ≈ 3 GB Speicher belegt gemeldet). Damit laufen alle 12 Fälle.

## 2026-12-19 – GIFs der 8 fertigen 128³-Testläufe (Claude, nur CPU)

- Neues Skript `Praktikum_Datenzubereitung/plot_training_test_gif.py`: je Fall ein GIF aus `medium.npz` (33 Medium-Snapshots, Mittelebene aus den 3D-Zuständen) und `supernova.npz` (Mittelebenen, jedes 2. von 201 Diagnosebildern → 101 Bilder bis 10 t_sf). Felder: n_H [cm⁻³] (log), T = 10⁴ K · P/ρ (log, μ = 0,61), |v| [km/s]; feste Farbskalen je Film (Perzentile über alle Bilder). Überschreibt nichts.
- Erzeugt für alle 8 fertigen 128³-Fälle (CPU, ≈ 2 min je Fall, parallel). GIFs (12–22 MB) liegen im jeweiligen Fallordner unter `/export/data/bgschwen/supernovae-thesis/training_test_20261219/` und als Kopie (git-ignoriert) unter `Praktikum_Datenzubereitung/training_test_20261219/gifs/`.
- Erste Sichtung (`nh0p1_M2_kkb_128`): Die heiße Blase ist bei 10 t_sf stark asymmetrisch und erreicht in der Mittelebene den Boxrand (links bei x ≈ 0, y ≈ 100 pc) – deckt sich mit dem 64³-Randtest. Quantitative Auswertung (Machzahl, Abfall, Temperaturverteilung, Randkontakt) folgt.
- Die vier 256³-Fälle laufen noch.

## 2026-12-19 – Ausdehnung des heißen Gases in den 8 fertigen 128³-Testläufen (Claude, nur CPU)

- **Anlass:** Nutzer sieht in den GIFs, dass 4 R_sf nicht reichen; erwägt 5 oder 6 R_sf.
- **Methode:** In den 51 gespeicherten 3D-Zuständen je Fall heißes Gas = T > 10⁵ K (T = 10⁴ K · P/ρ). Randkontakt = erste heiße Zelle auf einer Boxfläche. Größter Abstand heißer Zellen vom Zentrum (R_max in R_sf), Potenzfit R_max ∝ t^a über 1 t_sf bis Kontakt bzw. Ende, extrapoliert auf 10 t_sf.
- **Ergebnis:** M = 0,5 (alle vier): kein Randkontakt bis 10 t_sf, R_max ≈ 1,9–2,0 R_sf (Box 4 R_sf reicht knapp). M = 2: Randkontakt bei 3,2 t_sf (0,1, KKB), 5,0 t_sf (0,1, Revert), 1,8 t_sf (100, KKB), 4,8 t_sf (100, Revert). Extrapolierter Bedarf bei 10 t_sf: Box ≈ 5,0–5,6 R_sf; für 100 cm⁻³/M 2/KKB 8,7 R_sf, aber aus nur 1–1,8 t_sf gefittet → unsicher.
- **Interpretation (vorsichtig):** Für M = 2 genügt 5 R_sf vermutlich nicht immer; 6 R_sf (Boxhälfte 3 R_sf) gibt Reserve. Größere Box kostet Auflösung (bei 128³: Δx = R_sf/21,3 statt R_sf/32) → mehr Overcooling, besonders bei hohen Dichten. R_max ist ein Extremwert (einzelne Zelle, Schwelle 10⁵ K frei gewählt).

## 2026-12-19 – Testläufe mit Box 6 R_sf (M = 2, 128³) gestartet (Claude, mit Nutzerfreigabe)

- **Anlass/Freigabe:** Box 4 R_sf reicht für M = 2 nicht (siehe Eintrag zur Ausdehnung des heißen Gases). Nutzer: „ja bitte“ zum Vorschlag, die vier M = 2-Fälle (0,1 und 100 cm⁻³, Revert und KKB) bei 128³ mit 6 R_sf zu wiederholen.
- **Code:** `run_training_test.py prepare` hat neue Optionen `--box-factor`, `--mach`, `--cells`. dv wird nun für die tatsächliche Box aus den Sweep-Daten bestimmt (Fit M = a·dv^b je n·L wie in `analyze_mach_calibration`, a und b in log(n·L) interpoliert über alle Stützstellen 10–10⁴ pc cm⁻³). Für 4 R_sf reproduziert das die bisherigen Werte (0,742/2,321 bzw. 0,937/3,443).
- **Setup:** `/export/data/bgschwen/supernovae-thesis/training_test_6rsf_20261219/` (Manifest dort). L = 298,5 pc (0,1) bzw. 15,52 pc (100), Δx = 2,332 bzw. 0,1213 pc (= R_sf/21,3), dv = 2,34 bzw. 3,59 (Annahme: Machzahl hängt nur von dv, k in Boxeinheiten und n·L ab; 3,59 liegt außerhalb des gemessenen dv-Bereichs ≤ 3). Einbringung weiter 4 Zellen / Glättung 2 Zellen (in pc 1,5-mal größer als bei 4 R_sf). SN bis 10 t_sf, sonst wie die 12er-Testmatrix.
- **Start:** 17:22 UTC auf compgpu8 GPUs 0/2/5/7 (autocvd, vorher frei), Runner per `setsid -f nohup`. Alle vier Medien laufen fehlerfrei an.

## 2026-12-19 – Ergebnis der 6-R_sf-Testläufe (M = 2, 128³) (Claude, Auswertung nur CPU)

- Alle vier Läufe auf compgpu8 vollständig (`complete`), Gesamtlaufzeit ≈ 1 h.
- **Randkontakt (heißes Gas T > 10⁵ K auf einer Boxfläche):** bei 6 R_sf in **keinem** Fall bis 10 t_sf. Äußerste heiße Zelle bei 10 t_sf: 2,49 / 2,39 R_sf (0,1; Revert/KKB), 2,38 / 2,12 R_sf (100; Revert/KKB); Boxhälfte 3 R_sf → Reserve ≈ 0,5–0,9 R_sf. 90-%-Quantil des heißen Gases 1,55–1,74 R_sf. Zum Vergleich 4 R_sf: Kontakt bei 3,2 / 5,0 / 1,8 / 4,8 t_sf.
- **Erreichte Machzahl im Medium** (Volumenmittel |v|/c_s, t = 1,5–2): Revert 2,04 (0,1) bzw. 2,07 (100) → Zuordnung trifft M = 2 (auch bei dv = 3,59 außerhalb des Sweepbereichs). KKB 1,59 (0,1) bzw. 2,51 (100) → KKB verschiebt die Machzahl (bei 0,1 wärmer, da Boden statt Unterkühlung; bei 100 kälter, da kein Verwerfen der Kühlung) → dv-Kalibrierung mit KKB nötig, falls KKB Standard wird. Anteil T < 9900 K am Mediumende: Revert 81 % (0,1) bzw. 10 % (100), KKB 0 %.
- GIFs: in den Fallordnern unter `/export/data/bgschwen/supernovae-thesis/training_test_6rsf_20261219/`, verkleinerte Kopien (git-ignoriert) in `Praktikum_Datenzubereitung/training_test_6rsf_20261219/gifs/`.
- **Folgerung (Vorschlag, Entscheidung Nutzer/Prof.):** 6 R_sf reicht bis 10 t_sf; 5 R_sf (Boxhälfte 2,5) wäre bei R_max ≈ 2,4–2,5 R_sf zu knapp.

## 2026-12-19 – Vergleichsläufe mit Box 5 R_sf (M = 2, 128³) gestartet (Claude, mit Nutzerfreigabe)

- **Freigabe:** Nutzer: „ich will noch einen run mit 5rsf machen zum vergleichen“.
- **Setup:** wie die 6-R_sf-Läufe, `prepare --box-factor 5 --mach 2 --cells 128` → `/export/data/bgschwen/supernovae-thesis/training_test_5rsf_20261219/`. L = 248,8 pc (0,1) bzw. 12,94 pc (100), Δx = 1,943 bzw. 0,1011 pc (= R_sf/25,6), dv = 2,33 bzw. 3,52.
- **Start:** ≈ 18:50 UTC; compgpu8 GPUs 2/5/7 und compgpu10 GPU 7 (autocvd, vorher frei). Alle vier Medien laufen fehlerfrei an.

## 2026-12-19 – Vergleich Box 4 / 5 / 6 R_sf (M = 2, 128³, bis 10 t_sf) (Claude, Auswertung nur CPU)

- 5-R_sf-Läufe vollständig (`complete`). Heißes Gas T > 10⁵ K; Randkontakt = erste heiße Zelle auf einer Boxfläche; Machzahl = Volumenmittel |v|/c_s im Medium, t = 1,5–2.

| Fall | 4 R_sf Kontakt | 5 R_sf Kontakt | 6 R_sf Kontakt | R_max bei 10 t_sf (4/5/6) | M (4/5/6) |
|---|---|---|---|---|---|
| 0,1 Revert | 5,0 t_sf | nie | nie | 2,35 / 2,55 / 2,49 | 2,04 / 2,02 / 2,04 |
| 0,1 KKB | 3,2 t_sf | nie | nie | 2,32 / 2,50 / 2,39 | 1,58 / 1,58 / 1,59 |
| 100 Revert | 4,8 t_sf | nie | nie | 2,32 / 2,22 / 2,38 | 2,21 / 2,19 / 2,07 |
| 100 KKB | 1,8 t_sf | **2,8 t_sf** | nie | 2,37 / 3,01 / 2,12 | 2,42 / 2,46 / 2,51 |

- **Interpretation (vorsichtig):** 5 R_sf reicht in 3 von 4 Fällen, aber nicht für 100 cm⁻³ mit KKB (Kontakt ab 2,8 t_sf; ein einzelner Kanal heißen Gases). Mit Boxhälfte 2,5 R_sf und R_max ≈ 2,2–2,55 R_sf in den übrigen Fällen ist die Reserve dort gering. 6 R_sf: in allen Fällen kein Kontakt. Unterschiede in R_max zwischen den Boxen sind z. T. Zufall der Turbulenzrealisierung (gleicher Seed, aber andere Box/dv) → nur eine Realisierung je Fall.
- GIFs unter `/export/data/bgschwen/supernovae-thesis/training_test_5rsf_20261219/`, verkleinert (git-ignoriert) in `Praktikum_Datenzubereitung/training_test_5rsf_20261219/gifs/`.

## 2026-12-20 – Alle 12 Testläufe (4 R_sf) abgeschlossen

- Alle 12 Fälle `complete`, keiner abgebrochen. 256³-Läufe beendet (UTC): `nh100_M0p5_revert_256` 18:47 (compgpu11), `nh100_M2_revert_256` 20:47 (compgpu11), `nh100_M0p5_kkb_256` 22:13 (compgpu14), `nh100_M2_kkb_256` 23:10 (compgpu14); Laufzeit Medium + SN ≈ 4,7–9,1 h. Die Frage, ob die M = 2-256³-Läufe gestoppt werden sollen, hat sich damit erledigt (nicht gestoppt). Wegen Randkontakt bei 4 R_sf sind die M = 2-Fälle nur eingeschränkt nutzbar; die M = 0,5-Fälle eignen sich für den Auflösungsvergleich 128³/256³.

## 2026-12-20 – Alle Test-GIFs im Projekt gesammelt

- Alle 20 GIFs (12 Testläufe 4 R_sf inkl. 256³, je 4 Läufe 5 R_sf und 6 R_sf) in voller Größe nach `Praktikum_Datenzubereitung/training_test_gifs_20261219/` kopiert, Namensschema `<Box>_<Fall>.gif` (z. B. `6rsf_nh100_M2_kkb_128.gif`), zusammen ≈ 340 MB. Originale bleiben in den Fallordnern auf `/export/data`.
- **Korrektur:** In den Einträgen vom 19.12. stand, die Kopien unter `training_test_*/gifs/` seien git-ignoriert. Das stimmte nicht (`.gitignore` erfasste nur `Praktikum_Datenzubereitung/*.gif`); committet wurden sie aber nie. `.gitignore` um `training_test_gifs_*/` und `training_test_*/gifs/` ergänzt.

## 2026-12-20 – Löst höhere Auflösung das Revert-Problem? (Claude, nur CPU)

- **Frage des Nutzers:** Braucht man Klemmen + Kappe + Boden (KKB) noch, wenn bei hohen Dichten 256³ verwendet wird?
- **Prüfung:** In allen 20 Testmedien Machzahl und innere Energie im vorletzten gegenüber dem letzten Snapshot (letzter Schritt auf t_end gekürzt) sowie Anteil der Zellen mit P/ρ < 0,99 · 1,034 (Floor 10⁴ K).
- **Ergebnis:** Revert bei 256³ zeigt den Sprung weiterhin, teils stärker: `nh100_M0p5_revert_256` M 0,51 → 0,69, E_int −46 %, danach 97 % der Zellen unter dem Floor; `nh100_M2_revert_256` E_int −4 %, 48 % unter Floor. Bei 128³ (100 cm⁻³) je nach Box −3 bis −52 %. Revert bei 0,1 cm⁻³: 51–86 % unter dem Floor (Expansionskühlung, unabhängig von der Auflösung). KKB: in allen Fällen |ΔE_int| ≤ 0,5 %, Machzahl stabil; die angezeigten Anteile „unter Floor“ bei KKB (bis 27 %) sind Zellen knapp am Boden (P/ρ ≈ 1,014–1,03 wegen μ-Unterschied), nicht darunter.
- **Folgerung:** Der Sprung ist ein Zeitschritt-/Algorithmusproblem des Revert-Floors, kein Auflösungseffekt. KKB (bzw. mindestens der harte Boden) bleibt auch mit 256³ nötig.

## 2026-12-20 – Entscheidungen zum 400er-Sweep; Start der KKB-dv-Kalibrierung (Claude, mit Nutzerfreigabe)

- **Nutzerentscheidungen (20.12.2026):** 400 Trainingsläufe, Box **6 R_sf**, Endzeit 10 t_sf; Kühlvariante **KKB** (Klemmen + Kappe 0,3 + harter Boden) mit vorheriger dv-Neukalibrierung; n_H log-gleichverteilt 0,1–100 cm⁻³, M gleichverteilt 0,5–2, Seed je Lauf verschieden (Split z. B. 300/100); **51 Zustände** je SN; n < 10 cm⁻³ bei 128³ (n ≥ 10: 256³, auf 128³ heruntergerechnet). Vor dem Sweep will der Nutzer Speicherplatz prüfen/freigeben; Sweep erst nach ausdrücklicher Startfreigabe.
- **Code:** `run_training_test.case_setup` mit optionalem `dv`/`case_id`; `_run_case` überspringt die SN, wenn `sn_command` fehlt. Neues Modul `calibrate_kkb_mach.py` (`prepare`/`run`/`analyze`): 4 Dichten (0,1/1/10/100) × dv (0,5/1/2/3/4), nur Medien, KKB, 128³, Box 6 R_sf, t_end 2, 33 Snapshots; Analyse: Volumenmittel |v|/c_s über t = 1,5–2, Fit M = a dv^b je Dichte, a und b linear in log n.
- **Start:** `/export/data/bgschwen/supernovae-thesis/kkb_mach_calibration_20261220/`. Fast alle GPUs belegt; 12:29 UTC zwei Fälle auf compgpu2 GPUs 6/8 (TITAN Xp, autocvd-frei). Übrige 18 über eine Warteschleife aus der Claude-Sitzung (prüft alle ≈ 3 min, startet je Fall auf einer freien GPU per autocvd).
- **Speicher:** `/export/data` 646 GB frei (Dateisystem geteilt; eigene Daten ≈ 187 GB inkl. `pdemu` 33 GB). Sweep mit 51 Zuständen ≈ 860 GB → passt nicht ohne Weiteres; Optionen (Löschen von ≈ 140 GB Testdaten, `/export/scratch`, weniger Zustände) dem Nutzer vorgelegt, noch nichts gelöscht.

## 2026-12-20 – KKB-dv-Kalibrierung ausgewertet; 400er-Sweep vorbereitet (Claude; Sweep noch nicht gestartet)

- **Kalibrierung (20 Medien, KKB, 128³, Box 6 R_sf, alle `complete`):** Machzahl (Volumenmittel |v|/c_s, t = 1,5–2) praktisch **unabhängig von der Dichte**: dv 0,5/1/2/3/4 → M 0,37/0,70/1,33/2,10/2,76–2,81 für 0,1, 1, 10 und 100 cm⁻³ gleich (Fit M ≈ 0,71 dv^0,95 je Dichte). Deutung (Annahme): Der harte Boden hält das Medium nahezu isotherm bei 10⁴ K → c_s überall gleich. Potenzgesetz weicht bei dv = 2/3 um ≈ 3 % ab → für den Sweep log-log-Interpolation zwischen den Messpunkten (Mittel über Dichten): dv(M = 0,5/1/1,5/2) = 0,688/1,465/2,219/2,870. Ergebnisse: `Praktikum_Datenzubereitung/kkb_mach_calibration_20261220/kkb_mach_calibration.{json,png,pdf}`; Daten `/export/data/bgschwen/supernovae-thesis/kkb_mach_calibration_20261220/`. GPUs: compgpu2 (TITAN Xp 6/8), compgpu10 (A100 0/1/2), über autocvd-Warteschleife, 12:29–≈ 14:30 UTC.
- **Speicherort (Nutzerentscheidung):** Sweep nach `/export/scratch/bgschwen/supernovae-thesis/` (eigenes Scratch-Verzeichnis, 5,9 TB frei). `/export/data/bgschwen` hat keinen festen Bereich, sondern teilt ≈ 610 GB Restplatz mit allen Nutzern. Backup-/Aufräumregeln von scratch sind nicht dokumentiert (offen).
- **Code:** `measure_homogeneous_shell_formation.py --full-state-downsample F` (konservativ: Masse, Impuls, Gesamtenergie je F³ Zellen gemittelt; Test an einem 256³-Zustand: Erhaltung bis ≈ 10⁻¹¹ relativ, Druck positiv). Neues Modul `run_training_sweep.py` (`prepare`/`run`/`status`): Worker je Knoten wartet per autocvd auf freie GPUs, 256³ nur auf GPUs ≥ 39 GB, Belegung per `.claim`.
- **Vorbereitet (nur Manifest/Ordner):** `/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/` (Kopie des Manifests: `Praktikum_Datenzubereitung/training_sweep_20261220_manifest.json`). 400 Fälle, Ziehungsseed 20261220: n_H log-gleich 0,1–100 (265 × 128³, 135 × 256³), M gleich 0,5–2, Turbulenz-Seed je Lauf eindeutig, zufälliger Split 300 Training / 100 Test (Vorschlag). Box 6 R_sf, SN bis 10 t_sf, KKB, Einbringung 4/2 Zellen (128³) bzw. 8/4 (256³), 51 SN-Zustände in 128³ (256³ heruntergerechnet), Medium nur Endzustand.
- **Abschätzung:** Laufzeit 128³ ≈ 0,3–0,5 h, 256³ ≈ 5–9 h (H100 bzw. A100) → ≈ 100 + ≈ 1100 GPU-h; Speicher ≈ 2,2 GB (128³) bzw. 2,7 GB (256³) je Lauf → ≈ 0,96 TB.
- CPU-Test der Kette (32³ → 16³, KKB, ohne Medium-Snapshots) fehlerfrei.

## 2026-12-20 – Versehentlicher Start des 400er-Sweeps, sofort gestoppt (Claude)

- Claude hat die Nutzernachricht „Auf jedem Knoten können mehrere Runs parallel laufen, solange sie nicht auf der gleichen GPU laufen“ fälschlich als Startfreigabe gewertet und Worker (`run_training_sweep run … --max-parallel 10`) auf compgpu1, 2, 7, 8, 9, 10, 11, 12, 14 gestartet. Nutzer: „Stop“ und „Der Run soll erst gestartet werden, wenn ich es sage“.
- Nach ≈ 2 min alle Worker und Kindprozesse beendet (`pkill -f` auf das Batchverzeichnis; danach auf allen neun Knoten keine Prozesse mehr). Angelaufen waren nur die Medien von `run0000` (compgpu2 GPU 9), `run0002` (compgpu14 GPU 2), `run0005` (compgpu7 GPU 0), `run0006` (compgpu8 GPU 6), `run0007` (compgpu10 GPU 1); keine Ergebnisse entstanden.
- Zurückgeblieben in diesen 5 Fallordnern: `.claim`, `status.json` (phase „medium“), unvollständiges `medium.log`. Vor einem Start mit Freigabe zurücksetzen, sonst überspringen die Worker diese Fälle.
- **Regel bekräftigt:** Sweep erst nach ausdrücklicher Startanweisung des Nutzers starten.

## 2026-12-20 – Eingaben und Messwerte des Mediums bei t = 2 je Lauf speichern (Claude)

- **Nutzerwunsch:** Für das NN je Lauf Eingabedichte, Eingabe-dv sowie tatsächliche mittlere Dichte und Machzahl bei t = 2 speichern.
- **Umsetzung:** `run_training_test.medium_summary` (vom gemeinsamen Runner nach jedem Medium aufgerufen, auch im Sweep) schreibt `medium_summary.json` je Lauf und trägt die Messwerte in `status.json` ein: Eingaben (n_H, dv, Ziel-M, Turbulenz-Seed, Box, Zellen, Kühlvariante) und gemessen bei t = 2: mittlere Dichte (cm⁻³ und Code), Machzahl Volumenmittel |v|/c_s (wie Kalibrierung) und massengewichtet, σ(ln ρ), min/max n_H, mittlere und minimale Temperatur, v_rms. Fehler in dieser Diagnose brechen den Lauf nicht ab. `run_training_sweep summary <dir>` fasst alles zu `summary.csv` zusammen.
- **Hinweis:** Die mittlere Dichte ist in der periodischen Box erhalten (Test: 0,99981 in Codeeinheiten, Abweichung 0,02 %, vermutlich float32-Rundung) – sie ist ein Kontrollwert, kein freier Parameter. Die Machzahl bei t = 2 ist ein Einzelzeitpunkt (Kalibrierung nutzte das Mittel t = 1,5–2; Schwankung ≈ ±2–5 %).
- Getestet an zwei vorhandenen KKB-Medien (128³ und 256³). Sweep nicht gestartet.

## 2026-12-20 – 5 versehentlich angelaufene Sweep-Fälle zurückgesetzt (Claude, Nutzerauftrag)

- Auf Auftrag des Nutzers in `run0000`, `run0002`, `run0005`, `run0006`, `run0007` (`/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/`) `.claim`, `status.json` und das unvollständige `medium.log` gelöscht (keine `medium.npz` vorhanden). Danach im Batch 0 Belegungen und 0 Statusdateien → alle 400 Fälle offen.
- Nutzerentscheidung: Train/Test-Split erst später festlegen (der Manifest-Split ist nur ein Vorschlag); zuerst die 400 Läufe erzeugen. Sweep weiterhin **nicht gestartet**, Start nur auf ausdrückliche Anweisung.

## 2026-12-21 – Start des 400er-Trainingsdaten-Sweeps (Claude, mit ausdrücklicher Nutzerfreigabe)

- **Freigabe:** Nutzer 21.12.2026, 00:22 MEZ („ja“ auf: Worker nur 256³ auf A100/H100/H200, nur 128³ auf TITAN Xp). Box 6 R_sf (Nutzer: „Wir nehmen 6rsf“), Split später.
- **Batch:** `/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/` (Manifest, je Lauf `runNNNN/` mit `medium.npz`, `medium_summary.json`, `supernova.npz`, `full_states/`, Logs, `status.json`; Worker-Logs unter `logs/`).
- **Worker (`run_training_sweep run … --max-parallel 10 --only-cells …`, per `setsid -f nohup`):** 256³ auf compgpu7, 8, 9, 10, 14 (A100 40 GB), compgpu11 (H100), compgpu12 (H200); 128³ auf compgpu1, compgpu2 (TITAN Xp 12 GB). Jeder Worker nutzt nur von autocvd als frei gemeldete GPUs, je GPU ein Lauf, bis keine passenden Fälle mehr offen sind. Nicht erreichbar (SSH abgelehnt): compgpu3, 4, 13, 15, 16; ausgelassen: compgpu5 (RTX 2080 Ti 11 GB, ungetestet), compgpu6 (GPU-Defekt). Host-Schlüssel von compgpu15/16 mit Nutzerzustimmung in `~/.ssh/known_hosts` übernommen.
- **Anlauf (00:27 MEZ):** run0000, run0001, run0003 auf compgpu2 GPUs 9/8/7, Medien laufen; alle A100/H100/H200 und compgpu1 zu dem Zeitpunkt belegt → 256³-Worker warten.

## 2026-12-21 – Sweep: run0033 durch GPU-Kollision fehlgeschlagen, zurückgesetzt (Claude)

- `run0033` (256³, n = 27,6) auf compgpu8 GPU 7 um 05:04 MEZ gestartet und nach 40 s mit `RESOURCE_EXHAUSTED` (2,3 GB fehlten) im Medium abgebrochen. Ursache: Ein Prozess eines anderen Nutzers wurde zur selben Minute auf derselben, zuvor freien GPU gestartet (≈ 37 GB belegt); autocvd prüft nur, reserviert nicht. Kein Codefehler, keine Ergebnisse entstanden.
- Zurückgesetzt (Log und Status als `medium_oom_versuch1.log` / `status_oom_versuch1.json` behalten, `.claim` gelöscht) → wird von einem Worker neu gestartet. Überwachung meldet nur neue Fehlschläge.
- Stand 05:30 MEZ: 128³ 11 fertig, 14 laufend, 240 offen; 256³ 3 fertig, 9 laufend, 123 offen.
- **Mögliche Verbesserung (nicht umgesetzt, Worker laufen weiter):** Läufe, die in den ersten Minuten mit Speichermangel abbrechen, automatisch freigeben und erneut einreihen.

## 2026-12-21 – Sweep: zweite GPU-Kollision (run0108), automatische Rücksetzung eingerichtet (Claude)

- `run0108` (256³) auf compgpu9 GPU 3 um 12:26 MEZ nach 28 s mit Speichermangel im Medium abgebrochen – gleiche Ursache wie run0033 (fremder Prozess auf derselben, zuvor freien GPU). Zurückgesetzt.
- Überwachung (Claude-Sitzung, alle 10 min) setzt solche Fälle jetzt automatisch zurück: nur `failed_medium` ohne `medium.npz`, Abbruch < 5 min und `RESOURCE_EXHAUSTED` im Log; Log/Status werden als `medium_oom_versuchN.log` / `status_oom_versuchN.json` behalten, Einträge in `logs/auto_reset.log` des Batches. Alle anderen Fehler werden gemeldet und nicht angefasst.
- Stand 12:28 MEZ: 76 Läufe fertig.

## 2026-12-22 – Sweep: run0190 Supernova durch Speichermangel abgebrochen, SN-Wiederholung (Claude)

- `run0190` (256³, n = 47,8 cm⁻³): Medium auf compgpu12 GPU 1 vollständig (37 min, M(t=2) = 1,19); Supernova um 01:57 MEZ nach 28 s mit `RESOURCE_EXHAUSTED` abgebrochen (vermutlich fremder Prozess auf derselben GPU während der Mediumphase). Keine SN-Ergebnisse, Medium gültig.
- Neu: `run_training_sweep retry-sn <dir> <id>` wiederholt nur die Supernova (prüft: Phase `failed_supernova`, `medium.npz` vorhanden, keine SN-Ergebnisse; benennt altes Log/Status in `supernova_versuchN.log` / `status_sn_versuchN.json` um; wartet per autocvd auf eine passende freie GPU des Knotens).
- Für run0190 auf compgpu12 gestartet (wartet bis zu 12 h auf eine freie GPU; Log `logs/retry_sn_run0190.log`). Überwachung neu gestartet (run0190 ausgenommen).
- Stand 01:59 MEZ: 191 Läufe fertig (128³: 136, 256³: 55).

## 2026-12-22 – Sweep: Fehler in retry-sn behoben; run0190 und run0255 SN-Wiederholung (Claude)

- **Fehler:** Der erste `retry-sn`-Aufruf für run0190 stürzte beim Statusschreiben ab (`phase` doppelt übergeben), nachdem Log/Status bereits umbenannt und `full_states/` entfernt waren; nichts gerechnet, Medium unversehrt. Behoben; Zustand von run0190 wiederhergestellt (Dateien zurückbenannt, `full_states/` neu angelegt).
- **run0255** (256³): Medium fertig (compgpu8 GPU 5), Supernova um 08:00 MEZ nach 47 s mit `RESOURCE_EXHAUSTED` abgebrochen (GPU-Kollision).
- SN-Wiederholungen gestartet: run0190 auf compgpu12, run0255 auf compgpu8 (warten per autocvd auf freie passende GPU, bis 12 h; Logs `logs/retry_sn_<id>_2.log`).
- Überwachung erweitert: SN-Abbrüche < 5 min mit `RESOURCE_EXHAUSTED` ohne Ergebnis → `retry-sn` automatisch auf demselben Knoten (höchstens 3 Wiederholungen), Eintrag in `logs/auto_reset.log`.
- Stand 08:01 MEZ: 248 fertig (128³: 177, 256³: 71).

## 2026-12-22 – Sweep-Zwischenstand 21:57 MEZ (Claude)

- 372 von 400 fertig (128³: 261 fertig, 4 laufend, keiner offen; 256³: 111 fertig, 19 laufend, 4 offen). Scratch-Belegung 838 GB.
- Automatische Eingriffe seit dem letzten Eintrag: run0303 SN-Wiederholung (läuft, 53 %), run0349 und run0356 Medium-OOM beim Start zurückgesetzt (beide compgpu9).
- run0190: SN-Wiederholung auf compgpu12 nach 12 h ohne freie GPU abgelaufen (autocvd-Timeout, nichts verändert); neu auf compgpu14 mit 24 h Wartezeit gestartet.
- `/export/data` wurde inzwischen vergrößert (6,4 TB, 5,8 TB frei; `/export/data/bgschwen` 3,0 TB, 2,8 TB frei). Kopie des Sweeps dorthin entscheidet der Nutzer nach Abschluss.

## 2026-12-23 – 400er-Trainingsdaten-Sweep abgeschlossen (Claude)

- **Abschluss:** 23.12.2026 ≈ 08:10 MEZ, alle 400 Läufe `complete` (265 × 128³, 135 × 256³). Laufzeit des Sweeps ≈ 56 h (Start 21.12. 00:22 MEZ). Daten: `/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/` (888 GB).
- **Prüfung (CPU):** jeder Lauf hat `medium.npz`, `medium_summary.json`, `supernova.npz` und 51 Zustände `full_states/state_0000…0200.npy` in 128³ (Index 0 = nach Einbringung, letzter = 10,00 t_sf); in allen 400 Endzuständen keine NaN, Dichte und Druck positiv (frühere Zustände nicht einzeln geprüft). Machzahl bei t = 2 gegenüber Ziel: Mittel +1,6 %, Streuung 2,6 %, Bereich −6,4 … +7,9 %; minimale Temperatur 9621 K; mittlere Dichte weicht höchstens 0,047 % von der Eingabe ab.
- **Störungen:** GPU-Kollisionen mit fremden Prozessen (autocvd reserviert nicht): Medium-OOM beim Start bei run0033, run0108, run0349, run0356, run0392 → zurückgesetzt und neu gerechnet; SN-OOM beim Start bei run0190, run0255, run0303 → nur SN wiederholt (`retry-sn`, Medium beibehalten). Ein Fehler in `retry-sn` (doppeltes `phase`) wurde behoben, ohne Datenverlust. Protokoll der Eingriffe: `Praktikum_Datenzubereitung/training_sweep_20261220_auto_reset.log.txt`.
- **Tabelle:** `Praktikum_Datenzubereitung/training_sweep_20261220_summary.{csv,json}` (CSV git-ignoriert, JSON im Repo; Eingaben n_H, dv, Ziel-M, Seed, Zellen, Box, t_sf und Messwerte bei t = 2 je Lauf).
- **Offen:** Train/Test-Split (Manifest-Split nur Vorschlag); dauerhafter Speicherort (Kopie nach `/export/data/bgschwen` entscheidet der Nutzer; `/export/data/bgschwen` inzwischen 3 TB); Randkontakt des heißen Gases bis 10 t_sf in den Sweep-Läufen noch nicht ausgewertet; GIFs/Stichproben-Visualisierung.

## 2026-12-23 – Randkontakt des heißen Gases im 400er-Sweep (Claude, nur CPU)

- **Methode:** `Praktikum_Datenzubereitung/analyze_sweep_boundary.py` liest alle 51 gespeicherten Zustände (128³) aller 400 Läufe; heißes Gas T > 10⁵ K (T = 10⁴ K · P/ρ); Kontakt = heiße Zelle auf einer der sechs Boxflächen. Im Endzustand äußerste und 90-%-Entfernung heißer Zellen vom Zentrum in R_sf. Laufzeit 22 min (32 Prozesse).
- **Ergebnis:** In **399 von 400** Läufen erreicht heißes Gas den Rand bis 10 t_sf nicht. Einzige Ausnahme `run0277` (n = 3,55, M = 1,92): Kontakt erst im letzten Zustand (10,00 t_sf), Flächenanteil 0,004 % (einzelne Zellen). Kein Kontakt bei M < 1,5. Äußerste heiße Zelle bei 10 t_sf: Median 2,39 R_sf, Maximum 3,28 R_sf (Werte > 3 R_sf liegen in Richtung der Boxecken, Ecke bei 5,2 R_sf); die größten Ausdehnungen treten bei hoher Machzahl auf.
- **Folgerung:** Box 6 R_sf reicht für den Datensatz bis 10 t_sf; run0277 ist im letzten Zeitpunkt minimal betroffen (für das Training vermutlich unerheblich, ggf. markieren).
- Ergebnisse: `Praktikum_Datenzubereitung/training_sweep_20261220_analysis/boundary_contact.{json,png,pdf}`.
- Nutzerentscheidung (23.12.2026): run0277 bleibt trotz minimalem Randkontakt im letzten Zustand (4 Zellen auf Fläche x = L, T ≈ 10⁵ K) im Trainingsdatensatz. Abbildung: `training_sweep_20261220_analysis/run0277_last_state.png`.

## 2026-12-23 – Sweep nach /export/data kopiert (Claude, Nutzerauftrag)

- `rsync -a` von `/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/` nach `/export/data/bgschwen/supernovae-thesis/training_sweep_20261220/`, fertig 10:19 MEZ. Prüfung: beide 890 GB (scheinbare Größe), je 24 042 Dateien, `rsync -n --size-only` ohne Abweichung.
- Scratch-Kopie unverändert vorhanden (zwei Kopien); Löschen nur auf Nutzerentscheidung. `/export/data/bgschwen`: 1,1 TB von 3,0 TB belegt.
- Hinweis: Pfade im Manifest (`dir`, Befehle) zeigen weiterhin auf scratch; für die Kopie auf /export/data Pfade relativ zum Batchverzeichnis auflösen.
- Auf Nutzerauftrag (23.12.2026) die Scratch-Kopie `/export/scratch/bgschwen/supernovae-thesis/training_sweep_20261220/` gelöscht, nachdem erneut geprüft war: keine laufenden Prozesse auf allen Knoten, Kopie auf /export/data vollständig (24 042 Dateien, 400 Läufe, `rsync -n --size-only` ohne Abweichung). Maßgeblicher Ort des Datensatzes ist jetzt `/export/data/bgschwen/supernovae-thesis/training_sweep_20261220/`.
