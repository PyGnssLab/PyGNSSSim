# Models and their sources

Which model stands behind which effect, where it is implemented, and how it was checked. Full entries of the sources: [references.md](references.md).
"pygnsslab" in the column *code* means that the formula itself is that of [pygnsslab](https://github.com/PyGnssLab/pygnsslab), which this project uses as a library.

| effect | model | sources | code | checked by |
|---|---|---|---|---|
| geometry, Sagnac effect | light-time equation, rotation of the Earth during the travel time | IS-GPS-200N, 20.3.3.4.3.3 | `geometry.py` | the same distance computed in an inertial frame, 1 µm (`tests/test_geometry.py`) |
| satellite orbits and clocks | broadcast ephemerides; precise orbits and clocks | IS-GPS-200N; Galileo OS SIS ICD (2023); Hilla (2016) | pygnsslab | broadcast against precise orbits; RTKLIB |
| own constellations | Walker patterns, elements, two-line elements (SGP4), almanac of GPS | Walker (1984); Vallado et al. (2006); IS-GPS-200N, 20.3.3.5.2.1 | `space/constellation.py`, sgp4 | almanac and SGP4 against broadcast ephemerides |
| propagation of orbits | EGM2008 up to degree 50, Sun and Moon, sunlight with shadow, drag, relativity; Adams method of the tenth order | Montenbruck and Gill (2000); Pavlis et al. (2012); Picone et al. (2002); Petit and Luzum (2010), 6.1, 10.3 | `space/propagation.py` | brahe: some millimetres after a day; real GPS satellites; closed forms of every force |
| celestial and Earth-fixed frame | IAU 2006/2000A, Earth rotation angle, polar motion | Petit and Luzum (2010), chapter 5 | `space/frames.py`, ERFA | official routine |
| own signals | link budget with constant power in all directions | Kaplan and Hegarty (2017); Meurer and Antreich (2017) | `signals/custom.py` | strength against distance |
| `receiver-relativity` | rate of a clock in orbit against one on the geoid | Ashby (2003); Petit and Luzum (2010), table 1.1 | `propagation/relativity.py` | closed form for a circular orbit |
| coverage | visible satellites and DOP values on a grid | Odijk (2017) | `analysis/coverage.py` | the same numbers for one receiver |
| `relativistic-clock` | $-2\,\mathbf r\cdot\mathbf v/c^2$ | IS-GPS-200N, 20.3.3.3.3.1 | `geometry.py` | $F e\sqrt{A}\sin E$ of the same document, 0.05 ns |
| `group-delay` | TGD, BGD, ISC of the broadcast message | IS-GPS-200N, 20.3.3.3.3.2 and 30.3.3.3.1.1; Galileo OS SIS ICD | `space/delays.py`, pygnsslab | positions with single frequencies, 0.1 mm |
| `shapiro` | delay in the gravity field of the Earth | Petit and Luzum (2010), eq. 11.17 | `propagation/relativity.py` | closed form at the zenith; positions with and without it |
| `troposphere` | `niell`: Saastamoinen zenith delays, Niell mapping; `gpt3`, `vmf3` | Saastamoinen (1972); Davis et al. (1985); Niell (1996); Landskron and Böhm (2018a, b) | `propagation/atmosphere.py`, pygnsslab | closure; RTKLIB |
| `ionosphere` | `klobuchar`: broadcast model; `ionex`: maps with a single layer; `nequick`: NeQuick G, electron density in three dimensions | Klobuchar (1987); IS-GPS-200N, figure 20-4; Schaer et al. (1998); European Union (2016) | `propagation/atmosphere.py`, `propagation/nequick.py`, pygnsslab | single-layer formula in the test; RTKLIB; NeQuick G: all 108 verification values of the official document, 0.02 TECU RMS |
| `ionosphere-second-order` | $2s/f^3$ on the code, $-s/f^3$ on the phase, from IONEX maps and IGRF-14 | Petit and Luzum (2010), 9.4.1 | `propagation/atmosphere.py`, pygnsslab | estimate with a dipole field |
| `satellite-antenna`, `receiver-antenna` | phase centre offsets and variations from ANTEX | Rothacher and Schmid (2010); Schmid et al. (2016); Kouba (2015) | `antenna/phase_center.py`, pygnsslab (file) | distance between the shifted points; real station; RTKLIB |
| `turbulence` | frozen Kolmogorov turbulence of the wet refractivity, sum of plane waves; one pattern for all receivers | Treuhaft and Lanyi (1986, 1987); Schön and Brunner (2008); Nilsson and Haas (2010) | `propagation/turbulence.py` | structure function of the paper by numerical integration; daily scatter of 1.67 cm |
| `travelling-ionosphere`, `ionosphere-front`, `troposphere-front` | plane wave of the electron content; storm front with a constant gradient; smooth step of the zenith wet delay; all move over the stations | Hernández-Pajares et al. (2006); Pullen et al. (2009); Schaer et al. (1998) | `propagation/disturbances.py` | arrival at two stations, gradient between them |
| `scintillation` | Rice fading with a Butterworth spectrum of second order; slips from the error rate of differential detection | Humphreys et al. (2009, 2010) | `propagation/scintillation.py` | S4 and correlation time of the simulation; error rate by Monte Carlo |
| attitude of the satellites | nominal yaw steering; Galileo: the published laws near noon and midnight; or quaternions of a product | Montenbruck et al. (2015); EUSPA (2026); Loyer et al. (2021) | `space/attitude.py`, pygnsslab | real station; quaternions of CODE (`validation/galileo_attitude.py`) |
| `phase-windup` | effective dipoles | Wu et al. (1993) | `antenna/windup.py` | turned antennas; pygnsslab; real station; RTKLIB |
| `solid-earth-tide`, `pole-tide`, `ocean-loading` | IERS Conventions; 11 main tides from BLQ files | Petit and Luzum (2010), 7.1.1, 7.1.4, 7.1.2 | `site/tides.py`, pygnsslab | real station; RTKLIB |
| `antenna-deviation` | random smooth patterns of code and phase, or tables | sizes: Kersten and Schön (2017); Wanninger et al. (2017) | `antenna/phase_center.py` | |
| `own-displacement`, `ground-motion`, `station-motion` | table or file of the user (loading, for example); steps, oscillations and creep; velocity and seasons | | `site/ground.py` | position of the antenna |
| `satellite-bias` | observable-specific biases of code and phase | Schaer (2018); Schaer et al. (2021) | `space/biases.py`, pygnsslab (file) | integer ambiguities in PPP |
| `beidou2-code-variation` | table of the code error of BeiDou-2 by elevation | Wanninger and Beer (2015) | `space/biases.py`, pygnsslab (table) | |
| `system-time-offset` | GGTO and the like from the navigation file | Romero (2020), table A5 | `space/biases.py` | sign against the definition |
| `receiver-bias` | constants for every signal and constellation; GLONASS linear in the channel | Hauschild (2017a); Wanninger (2012) | `receiver/biases.py` | |
| simulated satellite clocks | two-state model with noise levels fitted to real clocks | Zucca and Tavella (2005); products: Dach et al. (2026) | `space/clocks.py` | Allan deviation of the simulation; `validation/satellite_clocks.py` |
| errors of products | Gauss-Markov processes with the accuracies of the IGS | Griffiths and Choi (2012) | `products/errors.py` | statistics |
| product files | SP3-d, RINEX clock 3.00, SINEX-BIAS, IGS ERP, RINEX navigation 3.05, ORBEX, IONEX | Hilla (2016); Ray and Gurtner (2006); Schaer (2018); Kouba and Mireault (1998); Romero (2020); Loyer et al. (2021); Schaer et al. (1998) | `products/files.py` | read back; RTKLIB |
| visibility and DOP | $(A^TA)^{-1}$ | Odijk (2017) | `analysis/sky.py` | closed form |
| `receiver-clock` | two-state model: white noise and random walk of the frequency; jumps of a millisecond or continuous steering | Zucca and Tavella (2005); Carpenter and D'Souza (2025), 6.3.1; levels: Wang et al. (2020) | `receiver/clock.py` | Allan deviation and covariance against theory |
| signals | spectra and correlation functions of BPSK, BOC, MBOC, AltBOC; which satellite sends what | Meurer and Antreich (2017); IS-GPS-200N; IS-GPS-705J; Galileo OS SIS ICD | `signals/` | closed forms |
| `signal-strength` | `simple`: linear in the sine of the elevation; `geodetic`: a curve for every signal; tables of single signals, steps and error of the reported value | own measurement at ten stations: `validation/signal_strength.py` | `receiver/strength.py`, `signals/catalog.py` | |
| `tracking-noise` | noise of delay, phase and frequency lock loops, corrected for every signal with a measured factor and slope; lag $J/\omega^3$ of the phase loop in motion | Betz and Kolodziejski (2009a, b); Van Dierendonck et al. (1992); Kaplan and Hegarty (2017); Eissfeller and Won (2017) | `receiver/tracking.py`, `signals/modulation.py` | formula for the C/A code; zero baseline of real receivers |
| `multipath` | reflection at planes: Fresnel coefficients, turnstile antenna, early-late discriminator | Georgiadou and Kleusberg (1988); Braasch (2017); Nievinski and Larson (2014a, b); ITU-R P.527; ITU-R P.2040 | `environment/multipath.py`, `environment/surfaces.py` | fields computed as vectors; closed forms of phase error and code envelope; antenna height from the signal strength |
| `scene` | rays between buildings: blocked, reflected once or twice, diffracted at a knife edge; attenuation by leaves; the receiver follows the strongest wave | ITU-R P.526; ITU-R P.833; ITU-R P.2040; Braasch (2017) | `environment/scene.py` | points along the rays; Fermat's principle; Fresnel integrals of SciPy; `multipath` for the ground alone |
| `ground-reflection` | as `multipath`, with a height that changes, a layer of snow, bending in the atmosphere | Nievinski and Larson (2014b); Zavorotny et al. (2010); Bennett (1982); Santamaría-Gómez and Watson (2017) | `environment/ground_reflection.py`, `analysis/reflectometry.py` | gnssrefl finds the heights; matrices of a stratified medium |
| `landscape` | sum of the waves of all cells of a surface in three dimensions (Kirchhoff), both polarisations, shadows, coherent and scattered waves of roughness, patches with other surfaces | Olson (2021); Thorsos (1988); Nievinski and Larson (2014b); Zavorotny et al. (2010); Bennett (1982) | `environment/relief.py`, `environment/landscape.py` | exact reflection at planes, Fresnel's integral at an edge, random surfaces, published relation of phase and moisture: `validation/landscape.py` |
| antennas for reflections: `geodetic`, `patch-10`, `patch-15`, `patch-20` | response to waves of both polarisations from all directions, with phases, by frequency; computed from the construction of the antenna with the method of moments | Rao et al. (1982); International GNSS Service (2024); Westfall (1997); Westfall and Stephenson (1999) | `environment/multipath.py`, `environment/antennas.txt` | energy, echo of a disc, calibration of the same antenna by a robot, reflections at the real station BRST: `validation/antennas.py`, `validation/sea.py` |
| terrain and soil of `landscape` | slope, elevation models, random undulation, furrows; moisture that changes with time and depth | McColl et al. (2017); Zavorotny et al. (2010); Olson (2021); ITU-R P.527 (2021) | `environment/terrain.py` | correlation of the heights, layers against the solution for one layer |
| water of `landscape` | level from tides, surges and air pressure; coast, quay or beach with a moving waterline; wind waves by wind and fetch, swell; regular and changing reflection | Hasselmann et al. (1973); Pierson and Moskowitz (1964); Williams et al. (2026); Hwang (2019); Soulat et al. (2004); Petit and Luzum (2010) | `environment/water.py` | surface of single waves, coherence time measured at a coast, a real day at a harbour: `validation/sea.py` |
| structures of `landscape` | ships, piers and buildings as boxes, at rest or moving: hidden direct waves and places, reflections directly and by way of the water | ITU-R P.526 (2019); Braasch (2017); Nievinski and Larson (2014b) | `environment/structures.py` | sum over the side of a ship: `validation/sea.py` |
| plants, snow, frozen soil and ice of `landscape` | canopies that grow; snow from precipitation and temperature, or given, dry and wet; soil that freezes; sea and lake ice that grows, with snow; all as layers that reflect together | ITU-R P.527 (2021); Jackson and Schmugge (1991); Gao et al. (2022); Staudinger et al. (2014); Forthman et al. (2026); Verseghy (1991); Mocko and Sud (2000); Lebedev (1938); Onarheim et al. (2024); Anderson and Tice (1972); Liu et al. (2025); Zavorotny et al. (2010) | `environment/layers.py`, `environment/surfaces.py` | figures of the recommendation, layers of the independent effect `ground-reflection`, relations for plants, 20 years of a station at the Beaufort Sea: `validation/seasons.py` |
| `land-mobile` | random states, shadow and diffuse waves along the way of a vehicle | ITU-R P.681; Loo (1985); Prieto-Cerdeira et al. (2010) | `environment/land_mobile.py` | closed form of the distribution and figure 12 of the recommendation |
| profiles from files | strength, noise, multipath, slips, gaps and clock measured from the observations of a receiver, corrected by simulations of the same day | Gouriéroux et al. (1993); Estey and Meertens (1999); Braasch (2017) | `receiver/measure.py`, `receiver/fit.py` | known settings are found again; other days, positions and a zero baseline: `validation/receiver_fit.py` |
| rising satellites (option of `tracking-noise`) | they need a stronger signal than setting ones, and are found at a random time of the round of the search | own measurement: `validation/receiver_fit.py` | `receiver/tracking.py` | share of the time with a signal at real receivers |
| `multipath-random` | Gauss-Markov process, larger at low elevations; tables of single signals | own measurement | `environment/multipath.py` | ten real stations |
| `phone-tracking` | errors of a telephone by the strength of the signal: smooth random process plus white noise, interruptions of the phase | own measurement with the data of Grenier et al. (2023): `validation/smartphones.py` | `receiver/phone.py`, `receiver/strength.py` | the same statistics for the simulation and four telephones |
| `horizon`, `cycle-slips`, `data-gaps`, `channels` | tables and random events | | `environment/horizon.py`, `receiver/tracking.py` | counts in the tests |
| smoothing of the code with the phase | recursive filter | Hauschild (2017b) | `engine.py` | variance of the filter |
| `faults` | jumps and ramps of clocks, movement of satellites, wrong or unhealthy ephemerides, at given times or at random | ARAIM TSG (2019); IS-GPS-200N | `space/faults.py` | closed forms; number and duration of random faults |
| `interference` | effective carrier-to-noise density with spectral separation coefficients; free-space loss | ITU-R M.1831; Kaplan and Hegarty (2017) | `environment/interference.py` | coefficients of the recommendation; closed forms of simple spectra |
| `spoofing` | ranges of a false place, shift of the time, equal strengths | Psiaki and Humphreys (2016) | `environment/spoofing.py` | point positioning finds the false place |
| integrity | chi-square test of the residuals; solution separation and protection levels of advanced RAIM | ARAIM TSG (2019) | `experiments/integrity.py` | numerical example of the document; Monte Carlo; published availability |
| Galileo High Accuracy Service | messages of type 1, Reed-Solomon code, pages | Galileo HAS SIS ICD | `products/has.py` | example of the document bit by bit; cssrlib |
| SBAS for L1 | messages 1 to 5, 7, 18, 25, 26 | open source of RTKLIB; Porras Sánchez and Pisonero Berges (2006) | `products/sbas.py` | RTKLIB computes positions with them |
| ranging codes | C/A, L2C (CM and CL), I5 and Q5, E5a-I and E5a-Q by shift registers, with their secondary codes; Galileo E1-B and E1-C from memory | IS-GPS-200N, 3.3.2.4 and table 3-IIa; IS-GPS-705J, table 3-Ia; Galileo OS SIS ICD, 3.4 to 3.6 | `signals/codes.py` | chips and states of the registers that the documents print, for every satellite; correlation; balance |
| navigation message bits | LNAV with parity; CNAV of L2C and L5 (types 10, 11, 30, 33), I/NAV and F/NAV with checksum and convolutional code | IS-GPS-200N, 20.3 and 30.3; IS-GPS-705J, 20.3; Galileo OS SIS ICD, 4.1 to 4.3, 5.1, annex D | `products/navbits.py` | numerical examples of the document; decoded in the tests, with orbit, clock and group delays; GNSS-SDR |
| samples of L1 and E1, L2C, L5 and E5a | delay and phase of the truth, BPSK, CBOC and QPSK, reflected copies, thermal noise, filter, amplifier, quantiser | IS-GPS-200N; IS-GPS-705J; Galileo OS SIS ICD, 2.3; Kaplan and Hegarty (2017); ION GNSS SDR Metadata Standard (2020) | `products/iq.py` | correlation with the codes; known losses of quantisers; GNSS-SDR finds the position |
| `noise` | $\sigma^2 = a^2 + b^2/\sin^2 E$, white | Takasu (2013), RTKLIB `varerr` | `receiver/noise.py` | standard deviation and correlation |
| motion of the receiver | cubic spline through points | de Boor (1978); Groves (2013) | `motion/trajectory.py` | SciPy; numerical derivative |
| motion of vehicles | speed profile with limits of speed, acceleration and jerk along a route; coordinated turns of aircraft; waves; steps | Groves (2013); Pierson and Moskowitz (1964); Zijlstra and Hof (1997) | `motion/vehicles.py` | limits, spectrum, specific force in turns |
| lever arms, attitude of antennas | rotation matrices from roll, pitch, heading | Groves (2013) | `motion/platform.py` | heading from two antennas |
| inertial sensors | specific force and angular rate of the motion; scale factors, misalignment, biases, noise, vibration, late time stamps | Groves (2013) | `motion/imu.py`, pygnsslab | strapdown integration gives the trajectory back; GNSS/IMU closure |
| wheel speed, barometer, magnetometer | velocity, standard atmosphere, IGRF-14, with offsets and noise | Groves (2013) | `motion/sensors.py`, pygnsslab | size, inclination and declination of the field; speed of the vehicle |
| coordinate series | velocity, seasons, steps, decay; white and power-law noise by fractional integration | Kasdin (1995); Williams (2003); Mao et al. (1999) | `experiments/series.py` | variance of differences in theory; fit with pygnsslab |
| studies | repetitions, grids of settings, normalised squared errors | Bar-Shalom et al. (2002) | `experiments/study.py` | errors against covariances |
| RTCM 3 messages | 1006, 1019, 1020, 1033, 1042, 1046, 1230, MSM 4 and 7 | Takasu (2013) and the open source of RTKLIB | `products/rtcm.py` | decoded by RTKLIB and pyrtcm |
| corrections of orbits, clocks, biases | IGS SSR (message 4076), differences between broadcast ephemerides and products | IGS SSR (2020) | `products/stream.py` | definition of the document applied to the decoded messages; point positioning with RTKLIB |
| random numbers | PCG64, named streams; Gauss-Markov processes | O'Neill (2014); Harris et al. (2020); Gelb (1974) | `randomness.py` | statistics in the tests |

## Adjusted numbers

Numbers that were adjusted to observations or published relations, and what they were compared with afterwards. An agreement with the data of the second column proves nothing; only the third one is a test.

| quantity | adjusted to | independent test |
|---|---|---|
| noise of the tracking loops | two receivers at one antenna, 2026-10-12 | the same receivers three days later |
| random multipath of the code | five IGS stations | five other stations |
| random multipath of the phase | ZIM2, POTS | ONSA, WTZS, HERS |
| strengths of geodetic receivers, their noise and steps | ten stations; fifteen stations | none |
| profile `low-cost` | four u-blox receivers | a fifth one |
| profile `smartphone` | four telephones | none |
| plants: `loss`, `delay` | relations of the program gnssrefl for amplitude, phase and wet weight | none |
| waves at Brest in `validation/sea.py` | by hand, 0.15 m | none |
| antenna `geodetic` | **nothing**; computed from its construction | above the horizon the calibration of the IGS; below it only reflections at BRST: strengths and differences between frequencies agree, heights above the sea do not (see below) |
| waves, coherence time, glittering of the sea | **nothing** | surface of single waves, measured coherence time |

Until version 0.13 the antenna of `landscape` was an ideal turnstile whose phase for left-handed waves (`turn = -90`) had been adjusted to 1.48 % of moisture per degree. Methods for soil moisture could therefore not be tested
with it, and the amplitude grew with the moisture, against observations.

## Defaults that are not physics

* **Oscillators.** The noise levels of the quartz oscillators are quoted from a paper that takes them from a textbook which was not consulted itself. They set the size of the
  receiver clock error only, which positioning programs estimate at every epoch.
* **Noise.** The numbers of the effect `noise` (levels "basic" and "geodetic") are the default weights of RTKLIB, not measured noise. The level "realistic" has `tracking-noise`
  instead, which was adjusted to real receivers.
* **Receiver biases.** Standard deviations of 1 m (code) and 5 m (between constellations). Programs estimate or cancel them, their size does not matter.
* **Errors of products.** The sizes are those of the IGS, the time in which they change (6 h for orbits, 1 h for clocks) is a choice.
* **Signal strength.** The model `simple` is about right for L1 C/A. The model `geodetic` has a curve for every signal; the makes of receivers differ by some dB around it.
* **Shielding of the antenna.** 10 dB against left-handed waves and waves from below in `multipath` is a choice, not a measured value of an antenna.
* **Buildings.** Walls are smooth planes of one material, and large against the zone of the reflection. The receiver follows the strongest wave; how fast real receivers change over is not modelled. Behind a building the
  weakened wave goes around the nearest edge, with several buildings around the one with the longest detour. Signals more than 30 dB weaker are lost (`least`).
* **Antennas for reflections.** `geodetic` in `landscape` is computed from the construction of one antenna, the Trimble Zephyr Geodetic; other makes differ. Its feeds, dielectric, radome and what is below it are left out,
  and the resistance of its ground plane is the middle of what a patent names. Above the horizon its phases agree with the calibration of the IGS; below it there is no measurement. The height that is found is larger than the true one: 6 to 10 cm above soil (5 to 30°), 15 to 24 cm
  above the sea for satellites between 5 and 12° and 8 to 15 cm between 12 and 20°. **The heights above the sea are not confirmed by real stations with this antenna and are probably moved too far, by several centimetres, at L1 by up to 15 cm**; the reason was not
  found. For tests of absolute sea level use `antenna = "turnstile"`, which moves nothing, or both; changes of the level (tides, surge) are hardly affected.
  Choke rings are missing, because the construction of their element was not found. For small antennas on metal plates even the sign of the relation between moisture and phase depends on the size of the plate
  (`patch-10`, `patch-15`, `patch-20`). With `gain` a measured antenna can be used, with or without phases. The older effects `multipath`, `ground-reflection` and `scene` keep the ideal turnstile unless `antenna` is given.
* **Relief.** The approximation of Kirchhoff holds for structures that are larger than the wavelength and not steep; waves that are reflected twice are left out. Zones of reflection far away from
  the main one are cut off; above uneven ground this leaves an error of about a tenth of the reflected wave. Roughness below the size of the cells has a Gaussian correlation.
* **Soil.** Moisture is uniform within the ground or a patch. The equations of ITU-R P.527 give no water effect for very dry soils with much clay; the permittivity stays that of the dry soil there.
* **Sea.** Waves follow the wind at once, do not feel the bottom, and are the same everywhere on the water; a harbour is described by a short fetch or by `swell` alone. The slopes of the waves
  have no direction. Troughs and crests reflect equally well, and waves do not hide each other. The changes of the reflection are equal for signals of one frequency and
  independent for different satellites. The receiver averages the strength over one second (`average`). Tides from constituents leave out their modulation over 18.6 years.
* **Structures.** Boxes with plane faces. Real hulls are curved and have superstructures; their reflections are weaker and less regular (`roughness`). Waves between two boxes are left out.
* **Plants.** `loss = 2.5` and `delay = 0` in `canopy` are not physics. An even layer with the permittivity of ITU-R P.527 has the attenuation that radiometers find, but it changes the phase of the oscillation by +100° for 0.5 kg/m² of
  water, where observations have about -17°. The two factors were chosen with the relations that the program gnssrefl uses, together with the turnstile of version 0.13, and not changed for the computed antenna: amplitudes now agree within
  0.02 up to 0.5 kg/m² and are too small beyond, phases are within 5° up to 0.75 kg/m², with 1 kg/m² the sign is wrong. The numbers come from grass and crops; shrubs and trees are something else. Single leaves and rows are not seen.
* **Snow.** One layer with one density; layers of ice within it are left out. Melting water that leaves the snow does not make the soil wetter. `uneven` (2 cm) is an assumption. Snow smooths nothing: furrows
  keep their shape below it.
* **Frozen soil.** An extension of ITU-R P.527, whose equations are made for liquid water: 7 % of the volume stays liquid at -1 °C and 2 % at -10 °C, whatever the texture (`unfrozen`). The temperature of the soil
  is given, not computed from the air.
* **Ice.** The relation for its growth holds for growth only, with average snow. The thickness varies by 10 % (`uneven`), an assumption. Ridges, floes with their edges, and water on melting ice are left out.
* **Leaves.** 0.25 dB/m and at most 28 dB are interpolated for L1 in table 1 of ITU-R P.833, a mixed forest; the recommendation has better but much larger models for single trees above 1 GHz.
* **Channel of a vehicle.** The parameters were measured at 2.2 GHz in France. The document has wrong labels in the table for villages at 30°; the rows were assigned by the sizes of their numbers.
* **Interference.** The noise density -201.5 dB(W/Hz) is the typical value of ITU-R M.1831. Buildings, terrain and the horizon do not hide a transmitter (`loss` does); the lines in the spectrum of the C/A code are not modelled;
  how a receiver limits strong signals is not modelled either.
* **Integrity.** Probabilities and permitted risks are the preliminary values of ARAIM TSG (2019) for approaches with vertical guidance (LPV-200).
* **Samples.** The other signals of the satellites (P(Y), M, L1C, PRS, E5b) are left out; their power would raise the noise a little. E5a is a signal of its own and not one side of the AltBOC signal of E5, as the interface document
  allows for receivers of E5a alone. The amplifier has a constant level. In the messages the almanac is missing: subframe 5 and most
  pages of subframe 4 are those of unused satellites, and Galileo sends the spare word 0 in place of the words 7 to 10 and 16 to 20 of I/NAV and the dummy page 63 in place of the pages 5 and 6 of F/NAV. CNAV repeats the types 30, 10, 11
  and 33; the documents leave the order open. Its elements are those of LNAV, brought to a reference time that CNAV can state (multiples of 300 s); real satellites send another fit there.
* **Telephones.** Four models on an open roof. In a hand, a pocket or between houses the errors are larger (`scale`). How long an interruption of the phase lasts (5 s) is a choice.
* **Own satellites.** The antenna of the receiver in the link budget is a typical patch antenna (4 dBi at the zenith, -4 dBi at 10°), the noise temperature 400 K. The density of the atmosphere is that of mean solar
  activity; `density` scales it.
* **Vehicles.** Speeds, accelerations, lean and the movements of a ship are choices for typical vehicles; all can be changed.
* **Low-cost receivers.** The profile `low-cost` has the medians of four receivers u-blox ZED-F9P with patch antennas on roofs, for GPS, GLONASS, Galileo and BeiDou in two bands (Marut, 2022;
  Sieradzki and Paziewski, 2025). Bands that these receivers do not have, such as L5, have the numbers of a geodetic receiver, 5 dB weaker.
* **Fitted receivers.** Multipath belongs to the site as much as to the receiver: a profile from one site is a typical one for another. What is called white in a profile is new at every epoch
  of its file, so it is meant for about the same interval. With two bands the noise of the phases is shared out like thermal noise. A receiver that leaves out satellites because its channels
  are full is not described. The errors have a normal distribution; those of real receivers have longer tails at low elevations.
* **Turbulence.** The constant is the average of several years at Goldstone, California: a daily scatter of 1.67 ± 0.73 cm of the zenith delay (Treuhaft and Lanyi, 1986).
