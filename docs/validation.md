# Validation

Two questions have to be kept apart.

**Closure:** does a program that corrects all effects get the true position back? This shows that simulation and processing use the same conventions. If both use the same formulas,
as here with pygnsslab, it does not show that the formulas are right.

**Validation:** do the numbers agree with something independent, i.e. another program, published values or real observations?

All numbers are asserted by the tests, or can be repeated with the scripts named here.

## Real observations

`validation/real_station.py` simulates the IGS station ZIMM on 2024-04-09 with the precise products of CODE, at its published position, and compares the carrier phases with
those that the receiver measured. Receiver clock, ambiguities, and the wet troposphere of that night are adjusted, because the simulation cannot know them. What is left:

| left out of the simulation | RMS of all [mm] | above 40° [mm] |
|---|---|---|
| nothing | **7.2** | **2.7** |
| satellite antenna | 20.1 | 14.5 |
| receiver antenna | 9.0 | 3.3 |
| phase wind-up | 8.7 | 2.9 |
| solid Earth tide | 22.5 | 12.2 |
| pole tide | 7.3 | 2.7 |
| Shapiro delay | 7.4 | 2.7 |
| hydrostatic troposphere | 20.4 | 4.5 |

(Ionosphere-free phase, GPS, 170 minutes, about 2960 observations.) The rest of 7 mm is the size of noise and multipath of a real receiver in this combination. Without any
of the effects the real data fit worse, so every one is present in reality with this sign. The influence of pole tide and Shapiro delay is small in this test, because
the adjusted parameters absorb most of it.

## Closure with pygnsslab

| case | difference to the truth |
|---|---|
| point positioning, GPS + Galileo, two frequencies, without noise | < 0.1 mm at every epoch |
| the same with one frequency (L1, L2 or E1), broadcast ionosphere and group delays | < 0.1 mm at every epoch |
| the same for a moving receiver | < 0.1 mm at every epoch |
| baseline of 4 km, 30 minutes, without noise | < 1.5 mm, ambiguities fixed |
| the same with noise | < 6 mm horizontally, < 15 mm in height |
| precise point positioning with integer ambiguities, 170 minutes, GPS, without noise | < 0.15 mm |
| the same with noise | < 3 mm horizontally, < 8 mm in height |

The point positioning of pygnsslab does not correct the Shapiro delay; with it 5 mm remain in height, as the error budget predicts.

## Independent programs

RTKLIB 2.4.3 reads the simulated RINEX files and the broadcast ephemerides (`tests/test_external.py`). It shares no code with this project.

| case | result |
|---|---|
| single point positioning, GPS + Galileo, one hour | mean error below 0.2 m (east), 0.3 m (north), 1 m (up); RTKLIB assumes another humidity |
| static baseline of 4 km, GPS L1 and L2 | ambiguities fixed; 6 mm horizontally, 15 mm in height |
| precise point positioning, two hours, simulated SP3, clock and Earth rotation files, own models of wind-up, antennas and tides | 3 mm horizontally, 9 mm in height |

## Satellite clocks

`validation/satellite_clocks.py` computes the Allan deviations of the real clocks of 107 satellites from the products of CODE. The simulated clocks follow them within 20 % for
most types; those of GPS IIR within a factor of two, because these clocks do not behave like the model below some minutes.

## Not validated yet

The size of noise, multipath and receiver clock errors against real receivers (planned for version 0.3).
