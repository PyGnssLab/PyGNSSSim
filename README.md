# PyGNSSSim

[![tests](https://github.com/PyGnssLab/PyGNSSSim/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/PyGnssLab/PyGNSSSim/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![MIT licence](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

A simulator for GNSS observations in Python. It computes what a receiver would measure, writes RINEX files that any program can read, and keeps **every effect
apart**: the truth file says how many millimetres the troposphere, a clock or the noise added to each observation.

It is made for people who develop and test positioning methods, plan measurements, or teach and learn how GNSS works. It is the sister project of
[pygnsslab](https://github.com/PyGnssLab/pygnsslab), which computes positions; PyGNSSSim uses its orbit, atmosphere and file format modules.

**Status:** version 0.15, observations and products at the level of precise point positioning, with noise and multipath like those of real stations, for stations, networks and vehicles. The [roadmap](docs/roadmap.md) shows what follows. Interfaces may still change before version 1.0.

## Installation

```bash
pip install "git+https://github.com/PyGnssLab/PyGNSSSim.git"
pip install matplotlib                                       # for the pictures
```

Python 3.11 or newer; NumPy, pygnsslab and pyerfa are installed with it.

## First simulation

```bash
pygnsssim new scenario.toml          # an example scenario with comments
pygnsssim run scenario.toml -o out   # downloads the broadcast ephemerides of the day
pygnsssim show scenario.toml         # a page with pictures of every step, pictures/index.html
pygnsssim budget scenario.toml       # size of every effect, and what it does to the position
pygnsssim close scenario.toml        # compute the position with pygnsslab and compare it with the truth
pygnsssim fit my_receiver.rnx        # adjust a simulated receiver to a real one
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

## See what happens

`pygnsssim show` draws every step of a simulation, from the ways of the satellites to the numbers in the file and what can be found from them. Two of the pictures of `examples/harbour.toml`, an antenna on a quay with a
tide and a moored ship:

![Antenna on a quay above the water, with a ship](docs/pictures/harbour.png)

![Heights of the antenna above water and land that were found from the simulated signals, against the true ones over a day](docs/pictures/harbour_heights.png)

And what every effect adds to the signal of one satellite:

![Panels with the contribution of every effect during the pass of a satellite](docs/pictures/journey.png)

## What it does

* GPS, Galileo, BeiDou and the other constellations, code, phase, Doppler and signal strength on several frequencies
* satellites from broadcast ephemerides or from precise orbits and clocks of a real day
* digital samples (I/Q) of GPS L1 C/A, L2C and L5 and of Galileo E1 and E5a with their navigation messages for software receivers
* faults of satellites, interference and false signals in the observations; integrity monitoring with protection levels; corrections of the Galileo High Accuracy Service and SBAS
* cities: hidden, reflected and diffracted signals between buildings from a map, random channels of vehicles
* ground-based reflectometry (GNSS-IR): surfaces in three dimensions with slopes, elevation models, furrows and roughness, soil that dries after rain; the sea with tides, surges, waves, coasts and ships; plants that grow; snow that melts and freezes; sea ice; campaigns over months
* own constellations: Walker patterns, elements, two-line elements, almanacs; numerical propagation of the orbits; own signals; coverage of the Earth
* receivers at rest, in orbit, or on a path from points, CSV, NMEA, GPX or KML files; cars, aircraft, multicopters, ships and pedestrians on a route
* platforms with several antennas, lever arms, attitude and an inertial measurement unit
* troposphere (standard atmosphere with Niell, GPT3, VMF3, turbulence), ionosphere (broadcast model, IONEX maps, NeQuick G, second order, scintillation), relativity, group delays
* receivers: signal strength of every signal, noise of the tracking loops, clocks with steering, cycle slips, gaps, smoothing of the code; profiles from geodetic receivers to telephones,
  or of your own receiver, adjusted to a RINEX file
* multipath: reflections at ground, walls, water, or a random process with the size found at real stations
* antennas of satellites and receivers, phase wind-up, tides, code and phase biases: precise point positioning with integer ambiguities gives the true position back
* product files that belong to the observations (SP3, clocks, biases, Earth rotation, attitude, ionosphere maps, navigation messages), exact or with the errors of a product line
* networks of base stations; RTCM 3 streams with latency and interruptions, corrections to the broadcast ephemerides (IGS SSR)
* travelling ionospheric disturbances, storm and weather fronts, earthquakes
* studies: repetitions with other random numbers, grids of settings, errors against covariances; labelled data sets for machine learning; coordinate series
* visible satellites, DOP values, the best time for a session
* independent random numbers for every effect, receiver, satellite and signal: controlled experiments, repeatable everywhere
* error budget of observations and positions, closed-loop tests
* own effects in a few lines, used by their name like the built-in ones

How close is it to reality? The simulated phases of the IGS station ZIMM agree with those that its receiver measured to 7 mm (RMS, ionosphere-free, down to 10°), 3 mm above 40°,
and every effect that is left out makes the agreement worse. Noise and multipath were compared with ten stations, a zero baseline and four telephones ([validation](docs/validation.md)).

## Documentation

* [User guide](docs/guide.md): scenarios, results, experiments, own effects
* [Notebooks](notebooks): what is in a pseudorange, from metres to millimetres, how good are the error bars
* [Models and their sources](docs/models.md): what stands behind every effect and how it was checked
* [Conventions](docs/conventions.md): signs, time, frames
* [Validation](docs/validation.md): results of the tests against independent programs and data
* [References](docs/references.md), [changelog](CHANGELOG.md), [contributing](CONTRIBUTING.md)

## Limits of this version

* Without a product with quaternions the satellites have their nominal attitude, also in the shadow of the Earth; only for Galileo the published laws are applied there.
* Reflections: walls and buildings are planes; the ground, the sea, ships, plants, snow and ice of `landscape` are described in [models](docs/models.md) with their limits.

Simulated files carry the comment `SIMULATED DATA, NOT MEASURED` in their header. The software writes files; it does not transmit signals.

## Licence

MIT, see [LICENSE](LICENSE).
