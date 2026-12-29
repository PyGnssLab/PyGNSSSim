# Conventions

## Observation equations

For a receiver $r$, a satellite $s$ and a signal with the frequency $f$ and the wavelength $\lambda_f$:

$$P = \rho + c\,(dt_r - dt^s) + \sum_i e_{i,P}$$

$$L = \lambda_f\,\Phi = \rho + c\,(dt_r - dt^s) + \sum_i e_{i,L} + \lambda_f N$$

$$D = -\frac{1}{\lambda_f}\,\frac{dL}{dt}$$

| symbol | meaning | file |
|---|---|---|
| $P$ | pseudorange [m] | `C..` |
| $\Phi$ | carrier phase [cycles]; it grows when the distance grows, as the pseudorange | `L..` |
| $D$ | Doppler [Hz]; positive when the satellite approaches | `D..` |
| $\rho$ | distance between the satellite at the time of transmission and the antenna at the time of reception | truth `range` |
| $dt_r$, $dt^s$ | clock offsets: clock minus GPS time | truth `receiver-clock` $= c\,dt_r$, `satellite-clock` $= -c\,dt^s$ |
| $e_i$ | contribution of the effect $i$; positive values make the observation longer | truth, name of the effect |
| $N$ | ambiguity, an integer | truth `ambiguity` |

The components in the truth file are what was **added** to the observation. A program that corrects an effect subtracts them.

## Time

* All epochs are GPS time. The epoch in the file is the reading of the receiver clock. The true time of reception is this epoch minus $dt_r$; satellites,
  the receiver on its path and the atmosphere are computed for the true time.
* The satellite clock contains the periodic relativistic term $-2\,\mathbf r\cdot\mathbf v/c^2$, which is listed apart (`relativistic-clock`).

## Frames and reference points

* Positions are Earth-fixed, in the frame of the orbits (broadcast: WGS 84; precise products: the IGS realisation of their time). Satellite positions
  are rotated by $\omega_E\,\tau$ for the travel time $\tau$ (Sagnac effect).
* `position` of a receiver is the marker. The antenna reference point is `antenna_delta` (height, east, north) above it, as in RINEX. The
  `receiver_xyz` of the truth file is the position of the antenna.
* Broadcast ephemerides give the position of the antenna phase centre of the satellite, precise orbits that of its centre of mass.

## Random numbers

Every random quantity has a stream that is named after its effect, receiver, satellite and signal, and is seeded with the seed of the scenario. Leaving out an effect, a
satellite or a receiver does not change the others, to the last bit. The numbers are those of the PCG64 generator of NumPy; the file `<scenario>.json` records
the version of NumPy, because its distributions may change between versions.

## Neglected

* The time of transmission follows from the geometric distance. The delay in the atmosphere moves it by up to some $10^{-7}$ s, which changes the distance by less than 0.1 mm.
