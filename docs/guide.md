# User guide

The Python examples of this page are run by the tests, in this order, in the folder of the project.

## 1. Scenarios

A scenario says when, which satellites, which receivers and which effects. It is a TOML file or a dictionary with the same structure.

```toml
[scenario]
name = "roof"
start = 2024-04-09T00:15:00     # GPS time
duration = "1h"                 # seconds, or "90min", "24h", "2d"
interval = 30                   # seconds
seed = 1

[space]
systems = "GE"                  # G GPS, R GLONASS, E Galileo, C BeiDou, J QZSS, I NavIC, S SBAS
orbits = "broadcast"            # the truth: "broadcast" or "precise"
nav = "auto"                    # RINEX navigation file(s); "auto" downloads them
exclude = ["G22"]

[[receiver]]
name = "ROOF"
position = [46.8771, 7.4653, 956.4]     # latitude, longitude [deg], ellipsoidal height [m]
antenna_delta = [1.5, 0.0, 0.0]         # antenna above the marker: height, east, north [m]
elevation_mask = 5
signals = { G = ["1C", "2W", "5Q"] }    # band and tracking attribute of RINEX; others keep their defaults

[receiver.clock]
oscillator = "tcxo"                     # "tcxo", "tcxo-low", "none", or { h0 = 2e-20, h2 = 2e-22 }
offset = 1e-5
drift = 1e-9
```

Relative paths start at the folder of the scenario file. With `orbits = "precise"` the settings `sp3`, `clk` and `center` (analysis centre for downloads, e.g.
`"COD"`) are used.

```python
import pygnsssim as ps

scenario = {
    "scenario": {"name": "roof", "start": "2024-04-09T00:15:00", "duration": "20min", "interval": 30, "seed": 1},
    "space": {"systems": "GE", "nav": "tests/data/BRDC00IGS_R_20241000000_02H_MN.rnx.gz"},
    "receiver": [{"name": "ROOF", "position": [46.8771, 7.4653, 956.4]}],
}
sim = ps.simulate(scenario)
```

### Moving receivers

`trajectory` takes the place of `position`: a list of points `[seconds, latitude, longitude, height]`, or a file (`.csv`, `.nmea`, `.gpx`, `.kml`). A smooth
curve runs through the points. They must cover the whole time of the scenario.

```python
drive = {**scenario, "receiver": [{"name": "CAR", "trajectory": [[0, 46.90, 7.40, 500], [600, 46.95, 7.45, 540], [1200, 46.97, 7.50, 520]]}]}
car = ps.simulate(drive).first
speed = (car.truth.links.receiver_velocity**2).sum(axis=1) ** 0.5
assert 5 < speed.mean() < 15
```

## 2. Effects

`pygnsssim effects` lists all effects with their options. Six are active unless they are switched off: `group-delay`, `shapiro`, `troposphere`, `ionosphere`,
`signal-strength` and `noise`.

```toml
[effects.ionosphere]                # for all receivers
model = "ionex"

[effects.shapiro]
enabled = false

[receiver.effects.noise]            # for the receiver above
code = 1.0
phase = 0.01
```

Leaving out an effect does not change anything else:

```python
import numpy as np

quiet = ps.simulate(scenario, without=("noise",))
assert np.array_equal(sim.first.truth.code["troposphere"], quiet.first.truth.code["troposphere"])
```

## 3. Results

`sim["ROOF"]` (or `sim.first`) has the observations and the truth. `observations` is an `ObsData` of pygnsslab, which its positioning engines take directly.

```python
roof = sim["ROOF"]
print(roof.observations.summary())

truth, links = roof.truth, roof.truth.links
i = 0                                                         # first row: one satellite at one epoch
print(links.names[i], np.degrees(links.elevation[i]), links.distance[i])
for name, metres in truth.table("code").items():
    print(name, metres[i])                                    # one number per signal

total = truth.total("code")                                   # the pseudoranges [m]
```

`sim.write("folder")` writes for every receiver a RINEX file and a truth file (`.npz`, or `truth="csv"`), and one `.json` file with the complete scenario, the versions
and the checksums of all input files. The scenario in this file repeats the simulation.

```python
from pygnsssim.truth import read_truth

files = sim.write("out")
arrays = read_truth("out/roof_ROOF_truth.npz")
assert np.array_equal(arrays["code/troposphere"], truth.code["troposphere"])
```

## 4. Error budget

How large is every effect, and what would it do to a position if it were ignored?

```python
from pygnsssim.analysis.budget import budget, format_budget

print(format_budget(budget(quiet.first.truth)))
```

The effect on the position is computed by least squares with the weights $\sin^2 E$; what all satellites have in common goes into the receiver clock.

## 5. Closed loop

```python
from pygnsssim.analysis.closure import close_spp

exact = ps.simulate(scenario, without=("noise", "shapiro"))
result = close_spp(exact)
print(result)
assert np.abs(result.epochs).max() < 1e-4                     # metres
```

`close_rtk(sim, "ROVE", "BASE")` computes a baseline between two receivers. A closed loop tests the conventions, not the physics, see [validation](validation.md).

## 6. Own effects

An effect is a class with a name. It gets the table of all [links](../src/pygnsssim/links.py) (elevation, azimuth, time, position, frequency, ...) and returns what it adds.

```python
from pygnsssim.effects import Contribution, Effect, register

@register("wet-leaves")
class WetLeaves(Effect):
    """Signals at low elevations are weaker and delayed by leaves."""

    stage = "environment"

    def __init__(self, below=20.0, loss=6.0, delay=0.02):
        self.below, self.loss, self.delay = np.radians(below), loss, delay

    def __call__(self, links, random):
        low = links.elevation < self.below
        return Contribution(code=self.delay * low, phase=self.delay * low, cn0=-self.loss * low)

forest = ps.simulate({**scenario, "effects": {"wet-leaves": {"below": 30.0}}})
assert "wet-leaves" in forest.first.truth.code
```

`random("G05", "1C")` gives a random number generator that belongs to this effect, receiver, satellite and signal. Effects with random numbers set
`deterministic = False` and return the change of the phase per second as `rate`, which goes into the Doppler observation. For all others the engine computes it.
