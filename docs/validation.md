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

### Noise of the receivers

`validation/zero_baseline.py` uses two receivers of different makes in Wettzell (WTZS, WTZ2) that are connected to the same antenna. In the difference between them only the noise of the
receivers is left. The formulas of the tracking loops describe how the noise depends on the signal strength; a factor and a slope for each of eleven signals were adjusted with the data of
2026-10-12. With these numbers the simulated noise agrees with that of another day, 2026-10-15, within 12 % for the code and 8 % for the phase (standard deviation of the
ratio over 11 signals and all signal strengths, median 1.00).

### Noise and multipath of the code

`validation/receiver_statistics.py` compares seven signals at ten IGS stations with the simulation of the same stations at the level "realistic". Five stations served to choose the
two numbers of the random multipath, the other five are the test:

| | size of noise and multipath | change within 30 s |
|---|---|---|
| stations used for the choice (WTZS, POTS, WTZR, ZIM2, GANP) | simulation / reality = 0.93 ± 14 % | 1.12 ± 23 % |
| other stations (ONSA, ISTA, MATE, BRUX, HERS) | 1.03 ± 23 % | 1.08 ± 19 % |

(Median and standard deviation of the ratio over all signals and bins of the elevation.) Single stations differ from each other by more than that.

### Residuals of the phase

`validation/phase_residuals.py` removes from the ionosphere-free phase of a real station everything that the noise-free simulation contains, then clock, ambiguities and troposphere. The same
is done with a simulation of the level "realistic" in the place of the real data. RMS of six hours, in millimetres:

| station | receiver | real: 10-15° | 20-30° | 45-90° | all | simulated: 10-15° | 20-30° | 45-90° | all |
|---|---|---|---|---|---|---|---|---|---|
| ZIM2 | Leica | 10.8 | 6.9 | 3.1 | 6.4 | 14.5 | 7.4 | 2.8 | 7.7 |
| POTS | Javad | 11.7 | 7.9 | 2.5 | 6.8 | 16.7 | 7.3 | 2.7 | 8.2 |
| ONSA | Septentrio | 11.0 | 4.8 | 1.5 | 5.6 | 16.4 | 7.8 | 2.7 | 8.2 |
| WTZS | Septentrio | 10.9 | 4.1 | 2.2 | 5.1 | 15.0 | 7.4 | 2.7 | 7.8 |
| HERS | Septentrio | 19.1 | 7.2 | 2.7 | 8.6 | 16.3 | 7.0 | 2.8 | 8.0 |

ZIM2 and POTS served to choose the size of the random phase multipath, the other three are the test. The simulation is within the range of the real stations; between 10 and 15° it is worse than four
of the five.

### Telephones

`validation/smartphones.py` measures the observations of four telephones under the open sky (Grenier et al., 2023: Google Pixel 7, OnePlus Nord 2, Samsung A52, Xiaomi 11T, 45 to 90 minutes each) and
applies the same statistics to a simulation with the profile "smartphone". Some numbers for L1 and E1:

| | telephones | simulation |
|---|---|---|
| strength at 5-15°, 30-50°, 50-90° [dB-Hz] | 26 to 40, 35 to 50, 33 to 46 | 32, 40, 37 |
| fluctuation of the strength within ten minutes [dB] | 1.6 to 2.5 | 2.1 |
| error of the code at 40-44 dB-Hz, 28-32 dB-Hz [m] | 2.1 to 3.3, 6.7 to 12.9 (A52: 11.9, 57) | 2.5, 10.5 |
| correlation of the code after 1, 10, 30 s | 0.80 to 0.94, 0.06 to 0.36, -0.07 to 0.00 | 0.96, 0.25, -0.07 |
| change of the phase in a second at 40-44 dB-Hz [mm] | 2.6 to 3.3 | 2.8 |
| share of time with a phase | 87 to 98 % (A52: none) | 94 % |
| slips and resets reported per hour | 33 to 519 | 150 |

### Attitude of Galileo

The simulated yaw angle near noon and midnight was compared with the quaternions of CODE on five days on which the Sun was close to an orbital plane
(`validation/galileo_attitude.py`). On four days the difference is 0.06 to 0.12° (RMS), where the nominal law is wrong by 4 to 21°. On the fifth, 2026-02-25, the Sun crossed the orbital plane
while two satellites (E13, E34) were turning. The quaternions of CODE jump to the other side there, by 54° and 170° from one minute to the next, which no satellite can do; the simulated
satellites go on to the side to which they began to turn, as the published law says. Everywhere else the difference is 0.01° or less.

## Receivers adjusted to real ones

`validation/receiver_fit.py` tests `pygnsssim fit` with six receivers: three stations with u-blox ZED-F9P and patch antennas in Wrocław (Marut, 2022), the same receiver with the antenna
ANN-MB-00 (Sieradzki and Paziewski, 2025), and the geodetic stations WTZS (Septentrio PolaRx5TR) and ZIM2 (Leica GR50).

* **Known settings.** From one simulated day the settings of the simulation are found again: white part of the code 25.0 cm (true 25.0) and 15.4 cm (15.0), slow part at 45° 56 cm and 53 cm
  (55), its correlation time 102 s and 98 s (100), strengths within 0.3 dB, noise of the phase within 30 %.
* **Another day.** The settings of one day are used for another day of the same receiver, with other random numbers. Simulated divided by real numbers, all signals and elevations:

| receiver | changes of the strength | changes of the code | changes of the phase | time with a signal | change of positions between epochs, east, north, up [m], real / simulated |
|---|---|---|---|---|---|
| BX03, u-blox | 1.00 ± 9 % | 0.98 ± 11 % | 0.99 ± 9 % | +2.7 % | 0.67 0.83 2.27 / 0.64 0.84 2.18 |
| BX06, u-blox | 1.01 ± 12 % | 0.99 ± 14 % | 0.99 ± 8 % | +5.5 % | 0.71 0.99 1.65 / 0.57 0.78 1.32 |
| BX09, u-blox | 1.08 ± 18 % | 0.97 ± 15 % | 1.01 ± 10 % | +5.1 % | 0.74 1.43 2.19 / 0.67 0.92 1.37 |
| WTZS, Septentrio | 1.02 ± 11 % | 1.03 ± 18 % | 1.00 ± 22 % | +2.0 % | 0.21 0.28 0.54 / 0.16 0.24 0.35 |
| ZIM2, Leica | 1.01 ± 14 % | 0.95 ± 23 % | 0.98 ± 16 % | +4.7 % | 0.08 0.11 0.19 / 0.09 0.12 0.18 |

  The positions (point positioning with two frequencies, GPS and Galileo) were not used for the settings. The simulated ones scatter as much as the real ones at two receivers and up to 37 % less at the
  others: real errors have longer tails than the normal distribution of the simulation. The time with a signal differs mainly below 10°.
* **Zero baseline.** The difference of two u-blox at one antenna gives the noise of the code at 45 dB-Hz: 12.9 cm for GPS L1 C/A, 11.0 cm for L2C, 8.6 cm for Galileo E1, 7.1 cm for E5b. It
  lasts for about ten seconds. The white part that a single receiver gives at an interval of 30 s scatters between 2 and 21 cm for L1 C/A; only the sum with the slow part is reliable. The
  settings of the u-blox receivers have the noise of the zero baseline.
* **Profile `low-cost`,** the median of the four u-blox, against the station BX12, which it does not contain: strength +0.1 ± 0.7 dB, time with a signal +2 %, changes of the code 1.10 ± 22 %, of
  the phase 1.13 ± 14 %. At an interval of one second the code changes 1.3 times as much as that of the real receiver: reflections change more smoothly than the random process of the
  simulation. Reflections that are computed (`multipath`, `ground-reflection`) do not have this fault.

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

| heading from two antennas 2 m apart on a car, with noise | < 0.2° |
| kinematic baseline and tactical IMU on a car, with noise | < 8 mm horizontally, < 20 mm in height; roll and pitch < 0.03°, heading < 0.1° |
| virtual reference station from three stations 40 km apart, travelling ionospheric disturbance, with noise | < 20 mm horizontally, < 50 mm in height after 27 minutes |

The point positioning of pygnsslab does not correct the Shapiro delay; with it 5 mm remain in height, as the error budget predicts.

## Errors and their covariance

Does a program state the right standard deviations? `validation/covariance.py` simulates static baselines 60 times each, computes them with pygnsslab, and compares the errors with the covariances. The mean of
$e^T Q^{-1} e$ must be 3 (95 % between 2.41 and 3.65):

| baseline, session | white noise, as the program assumes | realistic noise, multipath, turbulence |
|---|---|---|
| 200 m, 10 min | 2.67 | 1.09 |
| 200 m, 40 min | 3.10 | 1.11 |
| 9 km, 10 min | 3.06 | 7.25 |
| 9 km, 40 min | 3.12 | 12.7 |

With the noise that the program assumes, errors and covariances agree: neither the simulation nor the program has a hidden error. With realistic errors the program is too cautious over 200 m (errors 0.6 times the stated ones)
and too optimistic over 9 km (1.6 and 2.1 times), because the turbulence of the air changes slowly and longer sessions do not average it out as the program believes.

## Independent programs

RTKLIB 2.4.3 reads the simulated RINEX files and the broadcast ephemerides (`tests/test_external.py`). It shares no code with this project.

| case | result |
|---|---|
| single point positioning, GPS + Galileo, one hour | mean error below 0.2 m (east), 0.3 m (north), 1 m (up); RTKLIB assumes another humidity |
| static baseline of 4 km, GPS L1 and L2 | ambiguities fixed; 6 mm horizontally, 15 mm in height |
| precise point positioning, two hours, simulated SP3, clock and Earth rotation files, own models of wind-up, antennas and tides | 3 mm horizontally, 9 mm in height |
| RTCM stream of a base station (MSM 7) converted to RINEX by `convbin` | observations equal within 1 mm and 0.001 cycles, ephemerides to the last bit of the message |
| point positioning, two hours, broadcast ephemerides with the simulated corrections (IGS SSR) | < 3 cm horizontally, < 6 cm in height; without the corrections more than three times worse |

## Orbits

`validation/orbits.py` repeats these comparisons (`validation/results/orbits.txt`).

| check | result |
|---|---|
| one day in the gravity field of degree 20, against the independent program brahe | 5 mm at 550 km, 1.4 mm at 1200 km, 0.03 mm at the height of GPS |
| 62 real satellites of GPS and Galileo on 2026-10-12, from their first position of the precise orbits of CODE, one common coefficient for the sunlight | 4.6 m after 6 hours, 23 m after a day (median); 6 m over the day if the initial states are adjusted |
| the same without the Moon, the Sun, the sunlight, the field above degree 2 | 1369 m, 650 m, 90 m, 41 m over the day |
| drift by the relativistic acceleration, 550 km, one day | 2.52 m; closed form 2.52 m |
| almanac of GPS of the day against broadcast ephemerides, 2024-04-09, 31 satellites | 1.8 km (median), largest 3.4 km |
| two-line elements with SGP4 against broadcast ephemerides, 2026-12-26, 32 satellites | 1.1 km (median), largest 3.5 km |

The relativistic term is not part of the comparison with brahe. The acceleration that brahe 1.10.0 computes for a given state is the same, and an integration of it with SciPy also gives 2.52 m a day, but the
propagator of brahe itself moves the orbit by 62 m. The cause was not looked into; the closed form decides.

Positions with 240 own satellites at 1000 km, alone or together with GPS and Galileo, and positions of a receiver in orbit at 500 km close within 0.1 mm without noise.

## Published values

NeQuick G reproduces all 108 verification values of the official document (European Union, 2016, annex E): 0.02 TECU RMS, at most 0.11 TECU.

## Reflectometry

### Surfaces in three dimensions

`validation/landscape.py` tests the effect `landscape`.

* **Planes.** The sum over the cells is the exact reflection at level and tilted planes (up to 10 %, antennas at 1.5 to 20 m, 5 to 40° of elevation) within 1.5 % of the size and 4° of the phase for antennas at 1.5 to 2 m, 1° from 5 m on; the response of the antenna changes within the zone of reflection. Without
  relief the effect is identical to `ground-reflection`.
* **Edges.** Where the surface ends, the wave follows Fresnel's integral: one half (0.46 to 0.58 from cells of finite size) if it ends at the point of reflection, 1.14 to 1.19 (theory 1.16) somewhat behind it.
* **Roughness.** 1, 2 and 3 cm of roughness, once as relief of small cells and once as roughness of large ones: the mean waves agree with each other and with theory, for 3 cm at 40° 0.48, 0.41 and 0.44, and so does
  the scattered power, 0.81 and 0.85.
* **Moisture.** Bare soil from 5 to 40 % of water turns the phase of the oscillation forward, nearly linearly, by 1° for 1.08 % (sandy loam 1.06, silty loam 1.10, antenna at 1.5 or 4 m 1.05 and 1.06, roughness of 2 cm 1.10), and its
  amplitude falls to 0.79. The antenna was not adjusted for this. The program gnssrefl uses 1.48 % for a network with choke ring antennas; with a patch on a plate of 20 cm it is 2.4 %, on one of 15 cm there is no change of the phase: the
  relation belongs to the antenna.
* **Slopes.** On a slope the oscillation of the strength does not show the height above the point of reflection. With an ideal antenna 2 m above slopes of 0, 2 and 8 % the heights that are found differ from it by 0.04, 0.13 and 0.51 m (RMS), but
  from `apparent-height`, the rate of the detour over the sine of the elevation, by 0.04, 0.04 and 0.10 m. A retrieval has to be compared with this one.
* **A week in a field.** Eight days with a low-cost receiver 2 m above uneven, sloping loam, rain on the third day. The moisture from the strengths in the files, which come in steps of 1 dB, with the
  relation of the line above and the first two days as reference: 0.080 0.080 0.285 0.263 0.219 0.175 0.159 0.137, true 0.080 0.080 0.246 0.246 0.199 0.165 0.141 0.124; RMS 0.019, correlation 1.00. The
  moisture after the rain comes out too large, because one straight line is not exact for soil that is drier or wetter than average. Relation and data come from the same antenna: this shows the influence of the receiver, the relief and the satellites, not that of a wrong relation.

### Antennas

`validation/antennas.py` computes the responses of antennas from their construction. Nothing in them was adjusted to reflections.

* **Solver.** The power that a wave loses at a metal disc agrees with the power that the disc scatters within 0.2 %, and its echo with that of physical optics within 3 %.
* **Phase above the horizon.** The IGS publishes the calibration of the same antenna (TRM57971.00 without radome) by a robot, the mean of 25 antennas (igs20.atx). The computed phases from the zenith to 10° differ from it by 0.35 mm (L1),
  0.18 mm (L2) and 0.34 mm (L5) RMS, at 5 and 0° by 0.7 to 1.1 mm. A disc of plain metal would differ by 1.6 mm, and by 3 to 7 mm near the horizon. Nothing was chosen with this calibration.
* **Response below the horizon.** No measurement of it was found. It decides how far heights are moved: with a phase of the response to left-handed waves that is 20° larger, the height above the sea from satellites between 5 and 12° changes
  by 5 cm.
* **Heights above the sea: not confirmed, and probably moved too far.** The computed antenna gives heights above a calm sea that are 15 to 24 cm too large between 5 and 12° and 8 to 15 cm between 12 and 20°. The difference between low and
  high satellites, for which neither the level of the sea nor the height of the station is needed, agrees with the day at Brest below at L2 and L5 (real +5, +12, +6 cm, simulated +8 to +9 cm), but not at L1, E1 and E5b (real -2, -3 and
  0 cm, simulated +7 to +8 cm, uncertainty 3 to 5 cm). A separate analysis outside of this repository, of 16 days each at BRST and ROTG with the same antenna and known heights, reports +2 to +16 cm between 5 and 12° and -2 to +12 cm between
  12 and 20°. The size of the patches, their height, housing, mast and the resistance within the limits of the patents do not explain it: with them the error between 5 and 12° stays between 16 and 28 cm. The antenna was not
  adjusted to these numbers, so that they remain a test.
* **A real station.** See Brest below: the antenna there is the one that was computed.

### Sea and ships

`validation/sea.py` tests water and structures of the effect `landscape`.

* **Waves.** The effect describes waves by statistics. A sea of 400 single waves with random directions, whose reflection is summed up over its relief, gives the same regular wave (for wind of 5 m/s
  and waves of 0.14 m at 15, 25 and 40° 0.85, 0.64 and 0.34, statistics 0.84, 0.63 and 0.34) and mostly 65 to 90 % of the power of the changing one.
* **Coherence time.** Soulat et al. (2004) measured at the coast of Barcelona how fast the reflection from the sea changes. For waves of 0.3, 0.6, 0.9 and 1.2 m their relation gives 0.25, 0.16, 0.13 and
  0.12 s at 20°, the simulation 0.30, 0.19, 0.16 and 0.14 s. Nothing was adjusted for this.
* **Shores and ships.** Land and water of the same kind and height give one plane (0.02 dB RMS). The reflection at the side of a ship agrees with the sum over its cells (0.87 and 0.85, 0.32 and 0.30).
* **A real harbour.** The IGS station BRST in the harbour of Brest sees the sea 17 m below its antenna, the Zephyr Geodetic from which the response `geodetic` was computed. The tide of 9 June 2026 was found from the strengths of its
  signals (86 arcs), the day was simulated with this tide, and both days were analysed in the same way. Only the height of the waves (0.15 m) was chosen by hand. The heights of single frequencies differ from the common tide by -7 to +2 cm in the
  real and by -2 to +2 cm in the simulated data; a ground plane of plain metal would give differences of 40 cm. The oscillation of L1 and E1 falls from 0.29 of the strength at 5° to 0.11 at 9° and 0.06 at 20° in the real, from 0.26 to 0.15
  and 0.09 in the simulated data. At L2, E5a and E5b the real one is stronger between 10 and 20°, 0.13 to 0.18 against 0.07 to 0.14. The tide of 12.42 h is 2.09 m in the real and 2.15 m in the simulated data. The simulated heights
  are 18 cm larger than those with which the simulation was made. This is the influence of the simulated antenna, not a difference to the real station: the level of the sea was taken from the real reflections, not from a tide gauge.

### Plants, snow and ice

`validation/seasons.py` tests the layers of the effect `landscape`. The permittivities agree with the values read from ten curves in ITU-R P.527-6 within 3 %. Snow on soil and ice on a lake give the same strengths as the
effect `ground-reflection`, which was written independently, within 0.02 dB.

* **Attenuation by plants.** As an even layer, one kilogram of water per square metre has an optical depth of 0.12 to 0.14, measured 0.11 ± 0.03.
* **Oscillation above plants.** With 0.12, 0.25, 0.5, 0.75 and 1 kg/m² of water the amplitude falls to 0.97, 0.83, 0.51, 0.26 and 0.14; the relation that gnssrefl uses for observations gives 0.98, 0.83, 0.49, 0.36 and 0.29. The phase
  changes by -5, -11, -20, -18 and +14°, observed about -1, -6, -17, -22 and -24°. Two factors were chosen with these relations in version 0.13; the agreement of the amplitudes is therefore no test. That the phases became better with the
  computed antenna, without a new choice, is one.
* **Depth of snow.** Depths of 0.3 to 2 m follow from the change of the height within 6 cm; a layer of 10 cm is found 7 cm too deep.
* **Sea ice over the year.** The station TUKT at the Beaufort Sea recorded the strength of the reflection for 20 years (Song et al., 2026). It jumps when the sea freezes, falls during the winter, and nearly vanishes above the open sea.
  A simulated year with ice that grows by degree days, snow, and waves in summer has the same course (correlation 0.80), but the real reflection becomes much weaker from March to May than the simulated one, 0.1 instead of 0.75 of its size in autumn.

### Heights

The effect `ground-reflection` with known heights, one day of GPS and Galileo (L1, L5, E1, E5a) for each case; the independent program gnssrefl 4.4.0 reads the strengths of the signals and determines the height of the antenna
above the surface (`validation/reflectometry.py`, 219 arcs per case).

| case | median of the difference | rms |
|---|---|---|
| wet soil, 2 m | 0.000 m | 0.004 m |
| sea, 4 m | +0.002 m | 0.003 m |
| sea, 7 m | 0.000 m | 0.001 m |
| snow, 0.6 m deep, on ice 3 m below the antenna | +0.035 m | 0.040 m |
| tide of ±1 m around 5 m | +0.003 m | 0.038 m |

Below the snow the ice reflects as well; this moves the height a little towards the ice. Light, dry snow of 0.3 g/cm³ on soil reflects so little that the height found belongs to the soil below it.

## Between buildings

| check | result |
|---|---|
| 1500 rays among eight buildings, blocked or not, against points tested along every ray | equal, except for rays within 2 cm of an edge |
| reflections against the shortest way over every face (Fermat's principle) | the same reflections, detours equal within 0.01 mm |
| diffraction against Fresnel integrals and equation (31) of ITU-R P.526 | 0.2 % of the field; 0.3 dB |
| ground alone against the effect `multipath` | 30 nm |
| fading in cities and suburbs, 200 km, against the closed form of ITU-R P.681 and its figure 12 | share of the way below -5, -10, -15 dB within 0.03 |

## Integrity

`validation/integrity.py` (`validation/results/integrity.txt`):

| check | result |
|---|---|
| numerical example of the reference algorithm (ARAIM TSG, 2019, appendix D), a test | variances, thresholds and biases equal in all digits; vertical level 18.29 m (18.3), horizontal 13.41 m (13.45, with a tolerance of 0.05 m per coordinate) |
| level without faults and biases, a million random draws | the risk is 1.01 times the permitted one |
| hazard with the worst size of every fault, probabilities raised to 0.001 | at most 0.07 times the permitted one: the bound is safe, not sharp |
| false warnings | 1.0 %, permitted 2 % |
| GPS alone, 288 places, 4 January 2023: vertical level below 35 m | 74 % or 93 % of the time, without or with the four satellites whose accuracy the paper does not state; Yan et al. (2026) publish about 86 % |
| GPS and Galileo for a day, real broadcast ephemerides against precise orbits, faults of clocks a thousand times more frequent than stated | 35 of 35 epochs with a fault found, no false warning, no error above the protection level; available 88 % of the time, with exclusion 99.3 % |

## Corrections by satellite

`validation/has.py` repeats the comparison with cssrlib, `tests/test_integrity.py` the others.

| check | result |
|---|---|
| Reed-Solomon matrix (255 x 32) of the interface document of the Galileo High Accuracy Service | identical |
| its example message of 15 pages, and a frame with checksum | identical, bit by bit |
| simulated pages, 40 % of them lost, decoded by cssrlib: orbits, clocks, code biases of 31 satellites | the values of the simulation within the resolution |
| SBAS messages in RTKLIB, station Zimmerwald, one hour, without noise | 0.21 m instead of 0.91 m with the broadcast model of the ionosphere (3D, RMS) |

## Digital samples

`validation/software_receiver.py` makes recordings of the three bands for a receiver at rest (8 bits) and gives them to GNSS-SDR 0.0.19 (`validation/results/software_receiver.txt`). GNSS-SDR shares no code with this project. It computes a
position from L1 (GPS L1 C/A with Galileo E1), and from GPS L2C, GPS L5 and Galileo E5a each alone.

| signals; recording | ranges less the truth and the clock of the receiver: largest mean of a satellite; scatter | positions from these ranges with the corrections of the documents, east / north / up: mean; scatter | mean of the positions of GNSS-SDR itself |
|---|---|---|---|
| GPS L1 C/A and Galileo E1; 75 s, 4 MHz | 0.37 m; 0.5 to 2.7 m (14 satellites) | 0.0 / -0.2 / -0.3 m; 0.8 / 1.0 / 2.1 m | -0.1 / -0.3 / -0.1 m |
| GPS L2C; 90 s, 4 MHz | 1.7 m; 1.2 to 5.4 m (8 satellites) | 0.1 / 1.6 / 0.8 m; 1.3 / 2.6 / 3.5 m | -6.4 / 6.8 / 15.0 m |
| GPS L5; 100 s, 12.5 MHz | 0.09 m; 0.2 to 0.5 m (5 satellites) | -0.1 / 0.2 / -0.1 m; 0.3 / 0.5 / 1.1 m | -0.1 / 0.2 / 1.5 m |
| Galileo E5a; 100 s, 12.5 MHz | 0.13 m; 0.2 to 0.6 m (5 satellites) | 0.1 / 0.0 / -0.1 m; 0.3 / 0.7 / 1.3 m | -1.7 / -1.5 / -1.2 m |

The larger scatter on L2C comes from low satellites and from half of the power. GNSS-SDR reads the messages on every band, with the right checksums, and the time is right to the second. On L5 it does not hold all satellites: it begins to
follow a signal about a chip beside it, more if the Doppler frequency is positive, and G05 was lost again and again. A correlator of our own finds all 19 satellites in the same file with the right delay, frequency and phase, which
`tests/test_iq_bands.py` checks for short recordings. The strengths that GNSS-SDR states are about 1 dB (GPS) and 2 to 3 dB (Galileo) below the simulated ones on L1, because the filter of 3.2 MHz takes away
a part of the signals, and about 5 dB below on L2C, because it uses only the code CM, which has half of the chips.

The positions that GNSS-SDR itself computes from L2C and from E5a are off by several metres, although its pseudoranges are right. The reason is in the receiver, whose version 0.0.19 does not correct the group delays of these signals as the
interface documents say. For L2C it has the wrong sign: P + TGD - ISC (function `prange` in its file `rtklib_pntpos.cc`), where IS-GPS-200N (30.3.3.3.1.1.1) has P - TGD + ISC. For E5a it reads the BGD of F/NAV, but does not hand it on to the
computation of the position (function `get_ephemeris` in `galileo_fnav_message.cc`). pygnsslab with the corrections of the documents finds the right place from the same pseudoranges. For L5 the ephemerides of LNAV state no delay, so the
simulation has none.

The loss of the quantiser with one, two and three bits is 1.96, 0.55 and 0.17 dB, the known values.

## Changes of the time scales

`validation/boundaries.py` lets RTKLIB compute positions across the beginning of GPS week 2048 (2019-04-07), the leap second of 2016-12-31, new year, a leap day and midnight. The largest step of the position at the change is 1.8 mm.

## Satellite clocks

`validation/satellite_clocks.py` computes the Allan deviations of the real clocks of 107 satellites from the products of CODE. The simulated clocks follow them within 20 % for
most types; those of GPS IIR within a factor of two, because these clocks do not behave like the model below some minutes.

## Not validated yet

Errors between real buildings (scene, channel of a vehicle), low-cost receivers in motion or between buildings, the frequency of cycle slips, and scintillation against real observations.
