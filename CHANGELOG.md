# Changelog

Versions follow [semantic versioning](https://semver.org/) (0.x: the interface may still change between minor versions).

## 0.2.0 (2026-12-29)

The geodetic level: observations and products for precise point positioning with integer ambiguities.

- Antennas of satellites and receivers (ANTEX), phase wind-up, attitude (nominal or ORBEX), solid Earth tide, pole tide, ocean loading, own displacements.
- Code and phase biases of satellites (SINEX-BIAS) and receivers, offsets between the time scales, GLONASS biases that depend on the channel.
- Second-order ionosphere.
- Satellite clocks simulated with the stability of the real ones, measured for 15 types of satellites.
- Product files: SP3-d, RINEX clock, SINEX-BIAS, Earth rotation, navigation messages; with orbit, clock and bias errors of a product line if wanted.
- `pygnsssim sky`: visible satellites, DOP values, best time for a session. `pygnsssim close --engine ppp` and `ppp-ar`.
- The setting `level` decides which effects are active by default; precise orbits switch on the geodetic ones.
- Validation with the real phases of a station and with the precise point positioning of RTKLIB.

## 0.1.0 (2026-12-29)

The core.

- Engine with separate effects: geometry and light time, clocks, relativity, group delays, troposphere, ionosphere, signal strength, noise. Every contribution is kept in the truth data.
- Independent random numbers for every effect, receiver, satellite and signal.
- Orbits and clocks from broadcast ephemerides or precise products.
- Receivers at rest or on a path (points, CSV, NMEA, GPX, KML).
- Scenario files (TOML), RINEX 3 output, truth files (NumPy archive or CSV), record with checksums of the input.
- Error budget for observations and positions; closed loops with pygnsslab.
- Command `pygnsssim` with `new`, `run`, `budget`, `close` and `effects`.
