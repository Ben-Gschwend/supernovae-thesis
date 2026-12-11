# Notizen

Kurze Notizen des Nutzers zum Projekt. Ausführliche Fassung mit Zahlen und Belegen im
[`ARBEITSPROTOKOLL.md`](ARBEITSPROTOKOLL.md).

## Gesamtbild Gitterstudie (Stand 10.12.2026, überarbeitet)

Ausgangspunkt (physikalisch): Die Ausbreitung der Blase hängt nur von Energie und Dichte ab (Sedov–Taylor),
nicht von der Zellgröße → bei fester Dichte muss sie für alle Auflösungen gleich sein.

Legende: **[M]** = gemessen, **[V]** = Vermutung/Interpretation.

1. **Ausbreitung fast auflösungsunabhängig** [M] – zur gleichen Zeit Radius und Geschwindigkeit auf ≤ 3 % gleich, alle auf
   Sedov–Taylor; die Abweichung wird mit feinerem Gitter kleiner (Notizen 1, 3).
2. **Zeitversatz schon vor dem Cooling – aber nur ein Front-Effekt** [M] (Beobachtung des Nutzers, geprüft 10.12.) –
   Radius an Kante oder Halbwert: grobes Gitter um t₀ ≈ 7 / 3,5 / 1,8 % t_sf „voraus“ (∝ Δx). Massengewichteter Radius und
   radialer Impuls zeigen dagegen **keinen** Vorsprung → die Dynamik läuft nicht voraus; die numerisch verschmierte Front
   reicht im groben Gitter nur weiter nach außen (Plot [`time_offset_origin.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/time_offset_origin.pdf)).
   Genauer: Die gemessene Front liegt bei allen Auflösungen ≈ 0,55 **Zellen** außerhalb von Sedov–Taylor – fester Versatz in Zellen
   → in pc ∝ Δx → wirkt wie Vorsprung. Die Rundung auf Zellränder (Idee des Nutzers) erzeugt nur Sprünge (±0,3 Zellen), im Mittel keinen Versatz.
3. **Schalenbildung im groben Gitter früher** [M], dazu niedrigere maximale Heißgasmasse [M].
   Ursache [V]: numerische Überkühlung. Ein dynamischer Vorsprung erklärt davon praktisch nichts [M] (siehe 2).
4. **Kleineres R_sf im groben Gitter** [M] – gleiche Ausbreitung, aber früher abgelesen (früheres t_sf);
   die Frontmessung ist zusätzlich um ≈ ½–1 Zelle nach außen versetzt (wirkt entgegen, kleiner) (Notiz 2).
5. **Bei hoher Dichte stärker** [M] – t_sf-Änderung wächst ≈ 6 % pro Dekade in n_H und wird durch Verfeinerung nicht kleiner
   (Notizen 4, 5) → t_sf bis 5 cm⁻³ konvergiert, ab 10 cm⁻³ noch nicht.
6. **Folge** – für die Box (L = 4 R_sf) reicht 128³ (R_sf auf wenige %); unsicher ist nur t_sf bei hohen Dichten.

## Gitterstudie Schalenbildung (64³ / 128³ / 256³)

1. Aus dem doppelt logarithmischen PDF
   ([`grid_convergence_radius_vs_density.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/grid_convergence_radius_vs_density.pdf)):
   Bei allen Auflösungen nähern sich die Messwerte mit steigender Auflösung der analytischen Lösung an.
2. Mit wachsender Dichte steigen die gemessenen R_sf von 64³ → 256³ stärker an.
   (Ursache: t_sf wird mit der Auflösung später, R ∝ t^0,4 → ΔR/R ≈ 0,4 Δt/t; siehe Protokoll vom 10.12.2026.)
3. Zur gleichen Zeit t ist die Blase bei allen Auflösungen gleich weit ausgedehnt (≤ 1 Zelle Unterschied, alle auf Sedov–Taylor) –
   sie dehnt sich bei höherer Auflösung nicht schneller aus, sondern nur länger bis zur (späteren) Schalenbildung.
   Plot: [`radius_same_time.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/radius_same_time.pdf)
4. Die Änderung der Schalenbildungszeit je Auflösung steigt mit wachsender Dichte
   (t_sf 128³ → 256³: −0,5 % bei 0,1 bis +16,7 % bei 100 cm⁻³, monoton).
   Plot: [`tsf_vs_resolution.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/tsf_vs_resolution.pdf)
5. Lineare Fits der t_sf-Änderung gegen log n_H: gleiche Steigung (≈ 5,8 % pro Dekade) für 64³→128³ und 128³→256³,
   nur der Achsenabschnitt sinkt (10,6 % → 4,4 % bei 1 cm⁻³). Der dichteabhängige Anteil wird durch Verfeinerung nicht kleiner.
   Plot: [`tsf_change_vs_density.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/tsf_change_vs_density.pdf)
6. Fit über die **Auflösung** statt über die Zeit: R/R_ST linear in Δx auf Δx → 0 extrapoliert ergibt **1,000 ± 0,003**
   (Halbwertsradius, alle Dichten). Der Überschuss bei endlicher Auflösung ist komplett der Frontversatz von ≈ 0,55 Zellen;
   bei unendlicher Auflösung ist die Simulation exakt Sedov–Taylor. (Ein Fit über die Zeit glättet nur die Rundungssprünge.)
   Plot: [`radius_extrapolation_dx0.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/radius_extrapolation_dx0.pdf)
7. Grenzfall Δx → 0 im doppelt logarithmischen Plot (schwarze gestrichelte Linie): Sedov–Taylor bei der extrapolierten Schalenbildungszeit,
   R_sf,∞ ≈ 18,9 pc · n_H^−0,419 (flacher als 128³: 18,4 n^−0,437). Bei hohen Dichten nur untere Schätzung, da t_sf dort nicht konvergiert.
   Plot: [`grid_convergence_radius_vs_density.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/grid_convergence_radius_vs_density.pdf)
8. Kühlfunktion (Schure 2009): Maximum bei ≈ 10⁵ K, starke Kühlung 10⁵–10⁶ K, Kühlrate ∝ n². Frisch geschocktes Gas bei t_sf:
   bei 0,1–10 cm⁻³ t_cool ≈ 0,5–0,6 t_sf, bei 50–100 cm⁻³ t_cool > t_sf → dort tragen mittelwarme (evtl. numerisch gemischte)
   Gasanteile mehr bei → passt zu stärkerem Overcooling bei hoher Dichte [V].
   Plot: [`cooling_function.pdf`](Praktikum_Datenzubereitung/grid_convergence_20261209/cooling_function.pdf)
9. 128³ gegen Grenzfall Δx → 0: t_sf bei 128³ zu früh um ≈ 0 % (0,1) / 4 % (0,5) / 7 % (1) / 14 % (5) / 17 % (10) / 23 % (50) / 25 % (100 cm⁻³);
   R_sf zu klein um ≈ 0–4 % bis 5 cm⁻³ und 7–10 % bei 10–100 cm⁻³. Bei hohen Dichten Mindestwerte (Extrapolation unsicher).
