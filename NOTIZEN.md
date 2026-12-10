# Notizen

Kurze Notizen des Nutzers zum Projekt. Ausführliche Fassung mit Zahlen und Belegen im
[`ARBEITSPROTOKOLL.md`](ARBEITSPROTOKOLL.md).

## Gesamtbild Gitterstudie (Stand 10.12.2026, überarbeitet)

Ausgangspunkt (physikalisch): Die Ausbreitung der Blase hängt nur von Energie und Dichte ab (Sedov–Taylor),
nicht von der Zellgröße → bei fester Dichte muss sie für alle Auflösungen gleich sein.

Legende: **[M]** = gemessen, **[V]** = Vermutung/Interpretation.

1. **Ausbreitung fast auflösungsunabhängig** [M] – zur gleichen Zeit Radius und Geschwindigkeit auf ≤ 3 % gleich, alle auf
   Sedov–Taylor; die Abweichung wird mit feinerem Gitter kleiner (Notizen 1, 3).
2. **Zeitversatz schon vor dem Cooling** [M] (Beobachtung des Nutzers) – das grobe Gitter ist etwas größer und langsamer,
   liegt also auf der Sedov–Taylor-Kurve um t₀ voraus: t₀ ≈ 7 / 3,5 / 1,8 % von t_sf (64³ / 128³ / 256³),
   halbiert sich pro Verdopplung, dichteunabhängig. Ursache [V]: echter Vorsprung oder Messversatz der Schockkante (≈ 1 Zelle) – offen.
3. **Schalenbildung im groben Gitter früher** [M], dazu niedrigere maximale Heißgasmasse [M].
   Ursache [V]: numerische Überkühlung. Der Zeitversatz t₀ erklärt davon nur 17–43 % [M].
4. **R_sf = R_ST(t_sf + t₀)** – zwei Effekte gegeneinander: Vorsprung t₀ macht R größer, früheres t_sf macht R kleiner;
   das frühere t_sf überwiegt → R_sf im groben Gitter kleiner [M] (Notiz 2).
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
