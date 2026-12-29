# PyGNSSSim

[![tests](https://github.com/PyGnssLab/PyGNSSSim/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/PyGnssLab/PyGNSSSim/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

A simulator for GNSS observations in Python. It computes what a receiver would measure, writes RINEX files that any program can read, and keeps **every effect
apart**: the truth file says how many millimetres the troposphere, a clock or the noise added to each observation.

It is made for people who develop and test positioning methods, plan measurements, or teach and learn how GNSS works. It is the sister project of
[pygnsslab](https://github.com/PyGnssLab/pygnsslab), which computes positions; PyGNSSSim uses its orbit, atmosphere and file format modules.

**Status:** version 0.2, observations and products at the level of precise point positioning. The [roadmap](docs/roadmap.md) shows what follows. Interfaces may still change before version 1.0.

## Installation

```bash
pip install "git+https://github.com/PyGnssLab/PyGNSSSim.git"
```

Python 3.11 or newer; NumPy and pygnsslab are installed with it.

## First simulation

```bash
pygnsssim new scenario.toml          # an example scenario with comments
pygnsssim run scenario.toml -o out   # downloads the broadcast ephemerides of the day
pygnsssim budget scenario.toml       # size of every effect, and what it does to the position
pygnsssim close scenario.toml        # compute the position with pygnsslab and compare it with the truth
```

or in Python:

```python
import pygnsssim as ps

sim = ps.simulate("examples/baseline.toml")
sim.write("out")                                     # RINEX files, truth files, a record of the simulation

truth = sim["ROVE"].truth
truth.code["troposphere"]                            # metres, one value per epoch and satellite
without = ps.simulate("examples/baseline.toml", without=("ionosphere",))   # everything else stays the same, to the last bit
```

## What it does

* GPS, Galileo, BeiDou and the other constellations, code, phase, Doppler and signal strength on several frequencies
* satellites from broadcast ephemerides or from precise orbits and clocks of a real day
* receivers at rest or on a path from points, CSV, NMEA, GPX or KML files
* troposphere (standard atmosphere with Niell, GPT3, VMF3), ionosphere (broadcast model, IONEX maps, second order), relativity, group delays, receiver clock, noise
* antennas of satellites and receivers, phase wind-up, tides, code and phase biases: precise point positioning with integer ambiguities gives the true position back
* product files that belong to the observations (SP3, clocks, biases, Earth rotation, navigation messages), exact or with the errors of a product line
* visible satellites, DOP values, the best time for a session
* independent random numbers for every effect, receiver, satellite and signal: controlled experiments, repeatable everywhere
* error budget of observations and positions, closed-loop tests
* own effects in a few lines, used by their name like the built-in ones

How close is it to reality? The simulated phases of the IGS station ZIMM agree with those that its receiver measured to 7 mm (RMS, ionosphere-free, down to 10°), 3 mm above 40°,
and every effect that is left out makes the agreement worse ([validation](docs/validation.md)).

## Documentation

* [User guide](docs/guide.md): scenarios, results, own effects
* [Models and their sources](docs/models.md): what stands behind every effect and how it was checked
* [Conventions](docs/conventions.md): signs, time, frames
* [Validation](docs/validation.md): results of the tests against independent programs and data
* [References](docs/references.md), [changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md)

## Limits of this version

* Noise is white and the signal strength depends on the elevation only. Multipath and cycle slips are not simulated yet.
* Without a product with quaternions the satellites have their nominal attitude, also in the shadow of the Earth.
* All satellites of a constellation send the same signals, also those that in reality do not have them (GPS L5 on old satellites, for example).

Simulated files carry the comment `SIMULATED DATA, NOT MEASURED` in their header. The software writes files; it does not transmit signals.

## Licence

MIT, see [LICENSE](LICENSE).
