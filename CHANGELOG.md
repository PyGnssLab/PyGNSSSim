# Changelog

Versions follow [semantic versioning](https://semver.org/) (0.x: the interface may still change between minor versions).

## 0.1.0 (2026-12-29)

The core.

- Engine with separate effects: geometry and light time, clocks, relativity, group delays, troposphere, ionosphere, signal strength, noise. Every contribution is kept in the truth data.
- Independent random numbers for every effect, receiver, satellite and signal.
- Orbits and clocks from broadcast ephemerides or precise products.
- Receivers at rest or on a path (points, CSV, NMEA, GPX, KML).
- Scenario files (TOML), RINEX 3 output, truth files (NumPy archive or CSV), record with checksums of the input.
- Error budget for observations and positions; closed loops with pygnsslab.
- Command `pygnsssim` with `new`, `run`, `budget`, `close` and `effects`.
