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

## Fragen an den Gruppenleiter (Stand 11.12.2026) mit Literaturhinweisen

1. **Box 3 oder 4 R_sf?** – Keine direkte Literaturvorgabe gefunden. Kim & Ostriker 2015 (KO15): Auflösung Δx < R_sf/3 nötig
   (wir: R_sf/32 bzw. R_sf/24). Inhomogenes (Zwei-Phasen-)Medium: R_sf ≈ 30 % größer als homogen → Reserve für 4 R_sf. [arXiv:1410.1537](https://arxiv.org/abs/1410.1537)
2. **Overcooling: mit 256³ rechnen und auf 128³ herunterrechnen?** – Hirashima et al. 2023 schlagen genau das als Ausblick vor
   (höher aufgelöste Trainingsdaten, Vorhersage auf grobes Gitter projizieren). [arXiv:2311.08460](https://arxiv.org/abs/2311.08460)
3. **Welche Dichte bestimmt die Box?** – Literatur nutzt die **mittlere Dichte**: Eigenschaften hängen vor allem von ihr ab
   (Zhang & Chevalier 2019, [arXiv:1807.06603](https://arxiv.org/abs/1807.06603); KO15: Impuls nur ≈ 5 % unter homogen bei gleicher
   mittlerer Dichte; Martizzi et al. 2015, [arXiv:1409.4425](https://arxiv.org/abs/1409.4425): Skalierung im inhomogenen Fall „dazwischen“).
4. **Zeitpunkt des Endzustands?** – Hirashima et al.: feste Zeit 0,1 Myr nach der Explosion = globaler Zeitschritt der Galaxiensimulation,
   feste Box 60 pc, 64³ (≈ 1 pc). Achtung: 0,1 Myr ≈ 1 t_sf bei 0,1 cm⁻³, aber ≈ 50 t_sf bei 100 cm⁻³ → Spannung zu „t_end in t_sf“.
5. **Welche Machzahlen?** – Haid et al. 2016 ([arXiv:1604.04395](https://arxiv.org/abs/1604.04395)): Impulsübertrag hängt von mittlerer
   Dichte **und** Machzahl ab; Zhang & Chevalier 2019: höhere Machzahl → kühleres Inneres, weniger Impuls, Ausbreitung nicht schneller.
6. **Wie viele Daten?** – Hirashima et al. 2025 (ApJ, arXiv:2410.23346): **400 Simulationen, 300 Training / 100 Test**
   (nur Turbulenz-Seed variiert, Wolke 10⁶ M☉ / 60 pc fest). Hirashima et al. 2023 (MNRAS, arXiv:2302.00026): 300 Simulationen
   (verschiedene Seeds), dazu 48-fache Augmentation durch Spiegeln und Achsentausch. float32: ≈ 42 MB pro 128³-Zustand.
7. **Welche Felder?** – Hirashima et al.: Dichte, Temperatur, drei Geschwindigkeiten; log10 für ρ und T, Geschwindigkeiten nach
   Vorzeichen getrennt logarithmiert; MSE-Loss. Unser Satz (ρ, P, v) ist gleichwertig (T ∝ P/ρ).
   Folgearbeit mit Einsatz in Galaxiensimulation: Hirashima et al. 2025, ApJ 987, 86, [arXiv:2410.23346](https://arxiv.org/abs/2410.23346).

## Plan Trainingsdaten – Speicherung (Stand 14.12.2026)

- Vom Medium nur den **Endzustand** speichern (Standard von `anfangsmedium.py`, ohne `--save-snapshots`); SN-Startzustand nicht extra speichern
  (aus Medium + Einbringungsparametern rekonstruierbar).
- **Kleine Diagnosen des Mediums** (Nutzer: gewünscht): Zeitreihen von Masse, Gesamt-, innerer und kinetischer Energie speichert das Skript
  schon → daraus massengewichtete Machzahl M(t) = √(2 E_kin / (γ(γ−1) E_int)) zur Stationaritätsprüfung. Zusätzlich vorgesehen:
  kinetisches Energiespektrum je Snapshot (`SnapshotSettings.return_kinetic_energy_spectrum`, prüft die Antriebsskala k) – vor Nutzung
  mit dem FD-Riemann-Pfad testen.

## Kühlung: Floor-„Revert“ (14.12.2026) – wichtig

10. Würde eine Zelle in einem Zeitschritt unter 10⁴ K abkühlen, verwirft astronomix (Standard `clamp_to_floor=False`) die **ganze**
    Kühlung dieser Zelle in diesem Schritt [M: Code + CPU-Einzelzelltest]. Bei starker Kühlung (hohe Dichte, große Box) kühlt warmes Gas
    dadurch fast nie → Medium zu warm; der kurze Schlussschritt bis t_end kühlt dann plötzlich → Machzahl-Sprung im Endzustand.
    Betrifft vermutlich auch die Schalenbildung in der Gitterstudie (Einfluss offen [V]). Vor den Trainingsdaten klären
    (Vorschlag: `clamp_to_floor=True` + `max_cooling_fraction`).
11. Test Revert gegen Klemmen (14.12.2026): **Sedov/Gitterstudie unverändert** (t_sf identisch bei 64³ und 128³) [M].
    **Medium stark verändert** [M]: bei 10 cm⁻³ (Box 100 pc) Machzahl 0,75 → 1,22, Dichteschwankung doppelt, kein Sprung mehr.
    Aber mit Klemmen liegt ≈ 90 % des Gases unter 10⁴ K (bis ≈ 1700 K) – Expansion kühlt, nichts heizt zurück. Offen: Heizung/harter Boden?
    Plot: [`cooling_floor_medium.pdf`](Praktikum_Datenzubereitung/cooling_floor_test_20261214/cooling_floor_medium.pdf)

## Entscheidungen

12. **Prof (14.12.2026):** Ab n_H ≥ 10 cm⁻³ mit 256³ simulieren und auf 128³ heruntersampeln (gegen Overcooling).
    Unter 10 cm⁻³ weiterhin 128³ (noch bestätigen). Herunterrechnen konservativ (Masse, Impuls, Energie je 2×2×2 Zellen).
13. **Prof (14.12.2026):** Box 4 R_sf, Endzeit 10 t_sf, k fest, Felder ρ, P, v. Testläufe: 0,1 / 100 cm⁻³ × M 0,5 / 2,
    bei 100 cm⁻³ auch Klemmen+Kappe+Boden und zusätzlich 128³ zum Vergleich (10 Läufe).
    Achtung [Abschätzung]: bei 10 t_sf ist R ≈ 1,9 R_sf ≈ halbe Box → Schock erreicht vermutlich den Rand.
14. 64³-Test bis 10 t_sf, Box 4 R_sf [M]: Front bei 10 t_sf = 1,94 R_sf (0,1 cm⁻³) bzw. 1,88 R_sf (100 cm⁻³), halbe Box 2 R_sf.
    Bei 0,1 cm⁻³ erreicht die Störung den Rand ab ≈ 9 t_sf (homogen; turbulent eher früher). → 5 R_sf oder Endzeit ≈ 8 t_sf? (Prof fragen)
    Nebenbefund: Boden hebt die Umgebung um 3,4 % an (μ 0,590 vs. 0,61) – vereinheitlichen.
14. **Speicherort (19.12.2026):** Neue große Daten nach `/export/data/bgschwen/supernovae-thesis/` (≈ 1,1 TB frei, geteilt).
    Im Repository nur Manifeste, Logs und kleine Auswertungen. `pdemu` dort bleibt vorerst.
