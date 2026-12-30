# Roadmap

| version | content | accepted when | state |
|---|---|---|---|
| 0.1 | engine, effects, scenario files, orbits, motion, atmosphere, clock, noise, RINEX, truth, command line | point positioning and baselines close; switching off one effect leaves the others unchanged to the last bit | done |
| 0.2 | antennas, phase wind-up, tides, biases, all constellations, product files with errors, visibility | PPP with integer ambiguities closes to about 1 mm; the products are read by RTKLIB | done |
| 0.3 | signal strength, tracking noise, cycle slips, multipath, turbulence, scintillation, NeQuick G, receiver profiles | statistics agree with real stations | done |
| 0.4 | vehicles, attitude, several antennas, IMU, networks of base stations, RTCM, disturbed ionosphere | GNSS with IMU and network RTK close | done |
| 0.5 | Monte Carlo, parameter sweeps, labelled data sets, smartphones, long-term motion, notebooks | errors agree with their covariance | done |
| 0.6 | design of constellations, LEO navigation satellites, orbit propagation, own signals | propagation agrees with an independent program | done |
| 0.7 | 3D scenes, ray tracing, correlators, ground-based reflectometry | known reflector heights are found by gnssrefl | done |
| 0.8 | faults, interference at the level of observations, corrections of HAS and SBAS | an integrity experiment works | done |
| 0.9 | I/Q sample files for software receivers | GNSS-SDR tracks the signals and computes the position | done |
| 0.10 | receivers adjusted to the observations of real ones | another day of the same receiver has the same errors | done |
| 0.11 | ground-based reflectometry in three dimensions: terrain, soil | a sum over the surface agrees with exact solutions | done |
| 0.12 | sea: coasts, waves, tides, surges, ships and structures | a surface of single waves and a real harbour give the same | done |
| 0.13 | vegetation, snow and sea ice that change over months | published relations and the record of a real station are met | done |
| 0.14 | antennas for reflections computed from their construction | nothing is adjusted to reflectometry; the calibration of the antenna and the strengths at a real station are met, heights above the sea are not confirmed | done |
| 0.15 | pictures of every step | the numbers in the pictures are those of the truth and of the file | done |
| 0.16 | I/Q samples of GPS L2C and L5 and of Galileo E5a | GNSS-SDR finds the position from each of these signals alone | done |

Not planned: transmission of signals by radio, spaceborne reflectometry (GNSS-R), encrypted signals.
