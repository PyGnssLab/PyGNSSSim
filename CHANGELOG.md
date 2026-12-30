# Changelog

Versions follow [semantic versioning](https://semver.org/) (0.x: the interface may still change between minor versions).

## 0.16.0 (2026-12-30)

Digital samples of the newer signals. Observations do not change.

- `pygnsssim iq --band L1 L2 L5` and `write_iq(..., band=...)`: samples of GPS L2C (CM and CL), GPS L5 (I5 and Q5) and Galileo E5a (E5a-I and E5a-Q) besides GPS L1 C/A and Galileo E1. Every band has a file of its own; satellites, clocks, delays, strengths and reflections are those of the same scenario.
- Codes of all satellites from the tables of the interface documents, tested against every value that the documents print for them; CNAV messages for L2C and L5 and F/NAV messages for E5a with the orbits, clocks, group delays and the ionosphere of the simulation.
- The software receiver GNSS-SDR finds the position from GPS L2C alone, from GPS L5 alone and from Galileo E5a alone (`validation/software_receiver.py`, with its settings for every signal). Its version 0.0.19 does not correct the group delays of L2C and E5a as the interface documents say, which moves its own positions by some metres; its ranges are right (`docs/validation.md`).
- Samples of L1 may differ from those of earlier versions by one step of the quantiser in a few places, because the carrier is computed in single precision, which is faster.

## 0.15.0 (2026-12-30)

Pictures.

- `pygnsssim show scenario.toml` draws what happens at every step, on one page in the order in which the observations come about: satellites, surroundings in three dimensions, reflected waves and the places they come from, the contribution of every effect to one signal, one observation as an account whose sum is the number in the RINEX file, the receiver, the file, and what can be found from it. `--day` chooses a day of a campaign.
- `pygnsssim.pictures`: every picture as a function that returns a figure of matplotlib, which is needed for them only.
- `truth.links.notes["apparent-height"]`, also in the truth file: the height that the oscillation of the strength shows. On sloping ground it differs from `reflector-height`, the vertical distance to the point of reflection, with which retrievals should not be compared there; the guide said otherwise.
- pygnsslab is installed in exactly the version 0.9.0, so that later changes there do not change a released version of this package. Its new names are used.

## 0.14.1 (2026-12-29)

The computed antennas against measurements. Results of `landscape` change a little.

- The metal patches of the antennas are part of the computation, not only the ground plane. With this the phases of `geodetic` agree with the calibration of the same antenna by the IGS within 0.2 to 0.35 mm above 10 degrees (0.4 to 0.5 mm before), and the amplitudes of the reflections from the sea come closer to those of a real station.
- Moisture of soil turns the phase by one degree for about 1.1 % of water (1.0 before), and the oscillation becomes weaker by a fifth from dry to wet soil (a third before).
- Heights above the sea are moved by 2 to 4 cm less than before for low satellites. They are still not confirmed by real stations with this antenna and probably moved too far; the documentation says so now. What was varied, and what the heights depend on, is in `validation/antennas.py`. Nothing was adjusted to these heights.
- Corrected in the documentation: a published comparison with levelling was named as support for the size of the errors of heights. It does not give their sign and is no evidence.
- Corrected in the documentation: the level of the sea in the comparison at Brest comes from the reflections themselves.

## 0.14.0 (2026-12-29)

Antennas that are computed, not adjusted. Results of `landscape` change: data for reflectometry should be simulated again.

- `landscape` has a new default antenna, `geodetic`: its response to waves of both polarisations, with phases, by elevation and frequency, was computed from the construction of the Trimble Zephyr Geodetic (`validation/antennas.py`). Before, the phase of an ideal antenna had been adjusted to a published relation between the moisture of soil and the phase of the signal strength, so that this relation could not be tested; and the amplitude grew with the moisture, against observations. Now wetter soil turns the phase forward by one degree for about 1 % of water, linearly, and makes the oscillation weaker, without any adjustment.
- `antenna = "patch-10"`, `"patch-15"`, `"patch-20"`: small antennas on metal plates. `antenna = "turnstile"`: the ideal antenna; `turn`, `shielding`, `pattern` and `transition` belong to it and select it, so that older scenarios with them run as before. `antenna` is also available in `multipath`, `ground-reflection` and `scene`.
- `gain`: tables of measured antennas may have phases.
- The profile `geodetic` reports signal strengths with the noise (0.07 dB) and steps (1/16 dB) of fifteen real stations.
- The documentation has a table of all adjusted numbers and of what tests them.
- Corrected: product files of campaigns could be mixed up between days that were computed at the same time.
- Corrected: names of observation files with intervals of full minutes and hours (`10M`, `01H`).
- Corrected: the comparison of heights at Brest was read as an error of the simulation; it only shows how far the simulated antenna moves heights.

## 0.13.0 (2026-12-29)

The seasons.

- `landscape` with `canopy`: plants whose height and water change over weeks, on the ground and on patches.
- `landscape` with `snow`: depth, density and liquid water given, or computed from temperature and precipitation, with melting, freezing and settling.
- `water` with `ice`: sea and lake ice of several kinds, given or growing with the cold, with snow, and with open water between; waves become lower.
- Soil freezes when its `temperature`, which may change with time, is below zero.
- Permittivities of ice, brine, sea ice, wet snow and plants after ITU-R P.527-6; layers with vertical structures.
- Values that change with time may have `growth`; heights, moistures and temperatures may come from files.
- Campaigns: `run --by-day --every N` simulates every N-th day.
- Validation: `validation/seasons.py`.

## 0.12.0 (2026-12-29)

The sea.

- `landscape` with `water`: level from tidal constituents, surges, air pressure or the record of a gauge; coasts as quay, beach or elevation model with a waterline that moves; waves from wind and fetch, and swell. Waves weaken the regular reflection and add one that changes with time.
- `landscape` with `structures`: ships, piers and buildings, at rest or on their way. They hide satellites and parts of the surface and reflect, also by way of the water.
- Values that change with time may have `storms`.
- The table of the surroundings has the level of the water, height and period of the waves, and the wind.
- Validation against a surface of single waves, a coherence time measured at a coast, and one day of the IGS station BRST in the harbour of Brest: `validation/sea.py`.
- Corrected: `landscape` did not use the wider zones that uneven ground needs, although the documentation of 0.11.0 said so. The reflected wave above undulating ground, furrows and elevation models had an error of 8 to 40 % instead of about 10 % or less. Level and sloping ground were not affected.
- Corrected: power scattered by roughness of more than about 10 cm was too small.

## 0.11.0 (2026-12-29)

The ground in three dimensions.

- `landscape`: reflections from a surface with slope, elevation model, undulation, furrows, roughness, and patches with other surfaces, computed as the sum over its cells with both polarisations, shadows and scattered waves.
- Soil whose moisture changes with time (rain, drying) and depth.
- Campaigns: `pygnsssim run --by-day` writes one observation file for every day, named after the RINEX convention, and a table of the true height and moisture. `[scenario] origin` is the beginning of everything that changes slowly.
- `reflection_phases`: amplitude and phase of the oscillation of the strength, for the moisture of soil.
- Antennas: gradual shielding, measured gains for both polarisations, phase of the response to left-handed waves.
- Corrected: the permittivity of dry soil with much clay was not a number.
- Validation against exact solutions, theory and the published relation of phase and moisture: `validation/landscape.py`.

## 0.10.0 (2026-12-29)

Receivers like real ones.

- `pygnsssim fit`: measures strength, noise, multipath, slips, gaps, horizon and clock of a receiver at rest from its RINEX file, simulates the same day, and corrects the settings until both agree. It writes a profile for scenarios, the scenario of the day, and a report. `--compare` tests a profile with other observations.
- Profiles can be files: `profile = "my_receiver.toml"`.
- Receivers find rising satellites later than they lose setting ones: `acquisition` and `search` of `tracking-noise`.
- Strength of the signals: tables by elevation for single signals, steps in which receivers write it (`resolution`), error of the reported value (`noise`). `tracking-noise` and `multipath-random` have tables for single signals as well.
- Changed: the profile `low-cost` has measured numbers now, medians of four receivers u-blox ZED-F9P. Its errors are smaller than those of the former guess, and its strength comes in steps of 1 dB.
- Validation with six real receivers, other days, point positions and a zero baseline: `validation/receiver_fit.py`.

## 0.9.1 (2026-12-29)

Two official documents that were not available before.

- Integrity: the noise of receivers on aircraft was too large and now is that of accuracy designator B, and the list of fault hypotheses now is that of the reference algorithm of advanced RAIM, version 3.1. Its numerical example is a test.
- Metadata files of samples follow the text of the ION standard: numbers in two's complement (`TC`), described as they are stored; floating point files have one as well.

## 0.9.0 (2026-12-29)

Samples.

- `pygnsssim iq` and `products.iq.write_iq`: digital samples of GPS L1 C/A and Galileo E1 with reflections, thermal noise, filter and quantiser, 1 to 16 bits or floating point numbers, complex or real; metadata file.
- Ranging codes, navigation messages LNAV and I/NAV as bits.
- Validation: GNSS-SDR tracks the signals, reads the messages and finds the position within 0.2 m on average.

## 0.8.0 (2026-12-29)

Integrity.

- `faults`: clocks, orbits, codes, divergence, silence, wrong and unhealthy ephemerides, at given times or at random.
- `interference` and `spoofing` at the level of observations.
- `experiments.monitor`: detection and exclusion of faults, protection levels of advanced RAIM.
- Files with the pages of the Galileo High Accuracy Service (`has`) and with SBAS messages (`sbas`).
- Data sets and truth files mark hidden, faulty, false and disturbed signals.
- NMEA files write a leap second as 23:59:60. The spectrum of BOC signals was wrong exactly at multiples of the subcarrier frequency (single points).
- Validation of the integrity monitor, the corrections, and changes of week, year and leap seconds.

## 0.7.0 (2026-12-29)

Cities and reflections.

- `scene`: buildings from lists, OpenStreetMap, GeoJSON, CityGML or OBJ; hidden, reflected and diffracted signals, trees. The truth marks signals without a line of sight.
- `land-mobile`: random channel of a vehicle after ITU-R P.681.
- `ground-reflection`: reflectometry above water, soil and snow with heights that change; `reflector_heights` and files for gnssrefl (`snr`).
- `multipath` computes tilted antennas.
- Validation: gnssrefl finds the simulated heights; `validation/orbits.py` repeats the comparisons of version 0.6.

## 0.6.0 (2026-12-29)

New systems.

- Own constellations: Walker patterns, elements, two-line elements, almanacs of GPS; together with the real ones or alone; simulated clocks.
- Numerical propagation of orbits: EGM2008, Sun, Moon, sunlight, drag, relativity. Precession, nutation and Earth rotation of the IERS Conventions (new dependency: pyerfa).
- Own signals with frequency, modulation and power; link budget.
- Receivers in orbit, with satellites below the horizon, and the relativistic rate of their clock.
- Number of satellites and DOP values all over the Earth: `pygnsssim coverage`.
- Validation of the propagation with an independent program and with real satellites.

## 0.5.0 (2026-12-29)

Experiments.

- Studies: repetitions in several processes, grids of settings, only some effects varied, normalised squared errors with their bounds. `pygnsssim study`.
- Labelled data sets for machine learning, split by repetition, with settings drawn at random. `pygnsssim dataset`.
- Profile `smartphone`, measured at four telephones: strength, code, phase, Doppler, interruptions, duty cycle. Phases can be missing while the code is there.
- Coordinate series over years with white, flicker and random-walk noise; motion of a station over the years; displacements from a file (loading).
- Wheel speed, barometer and magnetometer on a platform.
- Three notebooks.
- Corrected: `close_rtk` compared receivers at rest with positions that contain the solid Earth tide, up to 15 mm wrong after 40 minutes at the levels `geodetic` and `realistic`.

## 0.4.0 (2026-12-29)

Motion and networks.

- Platforms with several antennas, lever arms, attitude, and an inertial measurement unit with the errors of real sensors.
- Vehicles on a route: car, truck, aircraft, multicopter, ship in waves, pedestrian; limits of speed, acceleration and jerk; stops.
- Phase centres, antenna gain and phase wind-up follow the attitude of the antenna. The phase loop lags behind when the acceleration changes.
- Travelling ionospheric disturbances, storm fronts, weather fronts; earthquakes and landslides.
- RTCM 3: observations (MSM 4 and 7), ephemerides, station data; corrections of orbits, clocks and biases (IGS SSR); latency and interruptions.
- RINEX meteorological files and NMEA sentences.
- Closed loops for the heading from two antennas, GNSS with IMU, and network RTK with a virtual reference station.

## 0.3.0 (2026-12-29)

Realism: receivers and atmosphere that behave like real ones.

- Level `realistic` and profiles of receivers: `geodetic`, `geodetic-smoothed`, `low-cost`.
- Noise of the tracking loops from the signal strength and the modulation, adjusted to a zero baseline of real receivers for eleven signals.
- Strength of more than 30 signals, measured at ten stations; satellites send only the signals of their type.
- Multipath: reflections at planes with the electrical properties of ground, water, snow and buildings (ITU-R P.527, P.2040), or a random process.
- Turbulence of the wet troposphere, the same air for all receivers. Scintillation with fading and slips. NeQuick G.
- Cycle slips, gaps, limited number of channels, horizon and tunnels, smoothing of the code, steering of the receiver clock.
- Code error of BeiDou-2, deviations of single antennas, attitude of Galileo satellites near noon and midnight.
- Files: attitude (ORBEX), ionosphere maps (IONEX), RINEX 4 observations.
- Validation with a zero baseline, ten stations, phase residuals of five stations and the attitude products of CODE.
- Changed: the levels `geodetic` and `realistic` leave out signals that a satellite does not send.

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
