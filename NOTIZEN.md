# Notizen

Kurze Notizen des Nutzers zum Projekt. Ausführliche Fassung mit Zahlen und Belegen im
[`ARBEITSPROTOKOLL.md`](ARBEITSPROTOKOLL.md).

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
