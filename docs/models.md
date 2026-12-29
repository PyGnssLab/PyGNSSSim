# Models and their sources

Which model stands behind which effect, where it is implemented, and how it was checked. Full entries of the sources: [references.md](references.md).
"pygnsslab" in the column *code* means that the formula itself is that of [pygnsslab](https://github.com/PyGnssLab/pygnsslab), which this project uses as a library.

| effect | model | sources | code | checked by |
|---|---|---|---|---|
| geometry, Sagnac effect | light-time equation, rotation of the Earth during the travel time | IS-GPS-200N, 20.3.3.4.3.3 | `geometry.py` | the same distance computed in an inertial frame, 1 µm (`tests/test_geometry.py`) |
| satellite orbits and clocks | broadcast ephemerides; precise orbits and clocks | IS-GPS-200N; Galileo OS SIS ICD (2023); Hilla (2016) | pygnsslab | broadcast against precise orbits; RTKLIB |
| `relativistic-clock` | $-2\,\mathbf r\cdot\mathbf v/c^2$ | IS-GPS-200N, 20.3.3.3.3.1 | `geometry.py` | $F e\sqrt{A}\sin E$ of the same document, 0.05 ns |
| `group-delay` | TGD, BGD, ISC of the broadcast message | IS-GPS-200N, 20.3.3.3.3.2 and 30.3.3.3.1.1; Galileo OS SIS ICD | `space/delays.py`, pygnsslab | positions with single frequencies, 0.1 mm |
| `shapiro` | delay in the gravity field of the Earth | Petit and Luzum (2010), eq. 11.17 | `propagation/relativity.py` | closed form at the zenith; positions with and without it |
| `troposphere` | `niell`: Saastamoinen zenith delays, Niell mapping; `gpt3`, `vmf3` | Saastamoinen (1972); Davis et al. (1985); Niell (1996); Landskron and Böhm (2018a, b) | `propagation/atmosphere.py`, pygnsslab | closure; RTKLIB |
| `ionosphere` | `klobuchar`: broadcast model; `ionex`: maps with a single layer | Klobuchar (1987); IS-GPS-200N, figure 20-4; Schaer et al. (1998) | `propagation/atmosphere.py`, pygnsslab | single-layer formula in the test; RTKLIB |
| `ionosphere-second-order` | $2s/f^3$ on the code, $-s/f^3$ on the phase, from IONEX maps and IGRF-14 | Petit and Luzum (2010), 9.4.1 | `propagation/atmosphere.py`, pygnsslab | estimate with a dipole field |
| `satellite-antenna`, `receiver-antenna` | phase centre offsets and variations from ANTEX | Rothacher and Schmid (2010); Schmid et al. (2016); Kouba (2015) | `antenna/phase_center.py`, pygnsslab (file) | distance between the shifted points; real station; RTKLIB |
| attitude of the satellites | nominal yaw steering, or quaternions of a product | Montenbruck et al. (2015); Loyer et al. (2021) | `space/attitude.py`, pygnsslab | real station |
| `phase-windup` | effective dipoles | Wu et al. (1993) | `antenna/windup.py` | turned antennas; pygnsslab; real station; RTKLIB |
| `solid-earth-tide`, `pole-tide`, `ocean-loading` | IERS Conventions; 11 main tides from BLQ files | Petit and Luzum (2010), 7.1.1, 7.1.4, 7.1.2 | `site/tides.py`, pygnsslab | real station; RTKLIB |
| `own-displacement` | table of the user | | `site/tides.py` | position of the antenna |
| `satellite-bias` | observable-specific biases of code and phase | Schaer (2018); Schaer et al. (2021) | `space/biases.py`, pygnsslab (file) | integer ambiguities in PPP |
| `system-time-offset` | GGTO and the like from the navigation file | Romero (2020), table A5 | `space/biases.py` | sign against the definition |
| `receiver-bias` | constants for every signal and constellation; GLONASS linear in the channel | Hauschild (2017); Wanninger (2012) | `receiver/biases.py` | |
| simulated satellite clocks | two-state model with noise levels fitted to real clocks | Zucca and Tavella (2005); products: Dach et al. (2026) | `space/clocks.py` | Allan deviation of the simulation; `validation/satellite_clocks.py` |
| errors of products | Gauss-Markov processes with the accuracies of the IGS | Griffiths and Choi (2012) | `products/errors.py` | statistics |
| product files | SP3-d, RINEX clock 3.00, SINEX-BIAS, IGS ERP, RINEX navigation 3.05 | Hilla (2016); Ray and Gurtner (2006); Schaer (2018); Kouba and Mireault (1998); Romero (2020) | `products/files.py` | read back; RTKLIB |
| visibility and DOP | $(A^TA)^{-1}$ | Odijk (2017) | `analysis/sky.py` | closed form |
| `receiver-clock` | two-state model: white noise and random walk of the frequency | Zucca and Tavella (2005); Carpenter and D'Souza (2025), 6.3.1; levels: Wang et al. (2020) | `receiver/clock.py` | Allan deviation and covariance against theory |
| `signal-strength` | linear in the sine of the elevation | own fit to two stations: `validation/signal_strength.py` | `receiver/strength.py` | |
| `noise` | $\sigma^2 = a^2 + b^2/\sin^2 E$, white | Takasu (2013), RTKLIB `varerr` | `receiver/noise.py` | standard deviation and correlation |
| motion of the receiver | cubic spline through points | de Boor (1978); Groves (2013) | `motion/trajectory.py` | SciPy; numerical derivative |
| random numbers | PCG64, named streams; Gauss-Markov processes | O'Neill (2014); Harris et al. (2020); Gelb (1974) | `randomness.py` | statistics in the tests |

## Defaults that are not physics

* **Oscillators.** The noise levels of the quartz oscillators are quoted from a paper that takes them from a textbook which was not consulted itself. They set the size of the
  receiver clock error only, which positioning programs estimate at every epoch.
* **Noise.** The numbers are the default weights of RTKLIB, not measured noise. A noise model that follows from the signal strength is planned for version 0.3.
* **Receiver biases.** Standard deviations of 1 m (code) and 5 m (between constellations). Programs estimate or cancel them, their size does not matter.
* **Errors of products.** The sizes are those of the IGS, the time in which they change (6 h for orbits, 1 h for clocks) is a choice.
* **Signal strength.** L1 C/A of two receivers of one make. Other signals can be 5 to 10 dB weaker, see `validation/results/signal_strength.txt`.
