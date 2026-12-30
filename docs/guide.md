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

### Vehicles with several antennas and an IMU

A `[[platform]]` moves and turns, and carries receivers at their `lever_arm` (forward, right, down). `motion` lets a vehicle drive along a route: `"car"`, `"truck"`, `"aircraft"`,
`"multicopter"`, `"ship"` or `"pedestrian"`, with limits of speed and acceleration, stops, and the attitude that belongs to the motion. A `trajectory` works as well.

```toml
[[platform]]
name = "CAR"
motion = { vehicle = "car", speed = 11.0, start = 30, route = [[46.880, 7.460, 900], [46.890, 7.460, 905], [46.890, 7.475, 915]] }

[platform.imu]
grade = "industrial"            # "consumer", "industrial", "tactical", "navigation", "perfect"
rate = 100                      # Hz
lever_arm = [0.2, 0.0, 0.1]

[platform.sensors]              # further sensors, with their defaults
wheel = {}
barometer = {}
magnetometer = {}

[[receiver]]
name = "ROOF"
platform = "CAR"
lever_arm = [0.5, 0.0, -1.5]
```

```python
vehicle = ps.simulate({
    **scenario,
    "platform": [{"name": "CAR", "imu": {"grade": "tactical"}, "motion": {"vehicle": "car", "start": 30, "route": [[46.880, 7.460, 900], [46.890, 7.460, 905], [46.890, 7.475, 915]]}}],
    "receiver": [{"name": "FRNT", "platform": "CAR", "lever_arm": [0.8, 0, -1.5]}, {"name": "REAR", "platform": "CAR", "lever_arm": [-0.8, 0, -1.5]}],
})
body = vehicle.platforms["CAR"]
print(body.attitude[20])                        # roll, pitch, heading [deg]
print(body.imu.accel[:3], body.imu_truth["accel_bias"][0])
```

`write` adds a table of the motion and one of the IMU. The antenna turns with the platform: its phase centre, its gain and the phase wind-up follow. A receiver at rest can
have an `orientation` (roll, pitch, heading), if its antenna is not level or does not point to the north.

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

### The geodetic level

With precise orbits the effects that matter at the level of millimetres are active as well: `satellite-antenna`, `receiver-antenna`, `phase-windup`, `solid-earth-tide`,
`pole-tide`, `satellite-bias`, `receiver-bias`. The setting `level = "geodetic"` or `"basic"` in `[scenario]` chooses the set directly. All files are downloaded if
nothing else is said:

```toml
[scenario]
name = "ista"
start = 2026-06-01T00:00:00
duration = "24h"

[space]
systems = "GE"
orbits = "precise"              # final products of CODE: orbits, clocks, biases, attitude, Earth rotation, antennas

[[receiver]]
name = "ISTA"
position = [41.1045, 29.0193, 147.2]
antenna = "LEIAR25.R4      LEIT"        # columns 17-20: radome

[effects.troposphere]
model = "vmf3"
```

Here with the files of the tests:

```python
day = "tests/data/COD0OPSFIN_20241000000_"
geodetic = {
    "scenario": {"name": "zimm", "start": "2024-04-09T00:00:00", "duration": "170min", "interval": 30, "seed": 1},
    "space": {"systems": "G", "orbits": "precise", "sp3": day + "ORB_sample.SP3.gz", "clk": day + "CLK_sample.CLK.gz",
              "attitude": day + "ATT_sample.OBX.gz", "bias": day + "OSB_GPS_sample.BIA.gz", "erp": day + "01D_01D_ERP.ERP.gz",
              "nav": "tests/data/BRDC00IGS_R_20241000000_02H_MN.rnx.gz",
              "antex": ["tests/data/igs20_sample.atx.gz", "tests/data/igs20_2309_satellites_sample.atx.gz"]},
    "products": {"files": ["sp3", "clk", "bia", "erp", "nav"], "accuracy": "exact"},
    "receiver": [{"name": "ZIMM", "xyz": [4331296.7974, 567556.2244, 4633134.1571], "antenna": "TRM59800.00     NONE", "signals": {"G": ["1W", "2W"]}}],
}
station = ps.simulate(geodetic)
```

### The realistic level

`level = "realistic"` replaces the simple noise by what receivers really do: noise that follows from the signal strength and the tracking loops, random multipath, turbulence of the wet
troposphere, a strength for each signal, satellites that send only the signals they have. `profile` chooses the kind of receiver: `"geodetic"`, `"geodetic-smoothed"`, `"low-cost"` or `"smartphone"`.

```python
realistic = ps.simulate({**scenario, "scenario": {**scenario["scenario"], "level": "realistic"},
                         "space": {**scenario["space"], "antex": geodetic["space"]["antex"]},
                         "receiver": [{"name": "ROOF", "position": [46.8771, 7.4653, 956.4], "profile": "low-cost"}]})
assert {"tracking-noise", "multipath-random", "turbulence"} <= set(realistic.first.truth.code)
```

### Your own receiver

`pygnsssim fit` adjusts a simulated receiver to a real one. It needs a RINEX file of a receiver at rest, best of a whole day, and downloads the broadcast ephemerides:

```bash
pygnsssim fit ROOF00TUR_R_20261010000_01D_30S_MO.rnx.gz -o roof        # writes roof/profile.toml, roof/again.toml, roof/report.txt
pygnsssim run roof/again.toml -o out                                   # the same receiver, place and day, simulated
pygnsssim fit another_day.rnx --compare roof/profile.toml              # does the profile describe a day that was not used for it?
```

For every signal the strength by elevation and the steps in which it is written, white and slow errors of code and phase, slips, gaps, the elevation at which rising satellites are found, the
horizon, and the clock are measured. Then the day is simulated, measured in the same way, and the settings are corrected, three times. The report shows real and simulated numbers side by
side. The profile can be used in every scenario of the realistic level, `profile = "roof/profile.toml"`; single settings are changed as usual with `[receiver.effects.<name>]`. In Python:

```python
from pygnsssim.receiver.fit import compare

nav = "tests/data/BRDC00IGS_R_20241000000_02H_MN.rnx.gz"
antex = {"antex": geodetic["space"]["antex"]}
roof = ps.simulate({"scenario": {"name": "roof", "start": "2024-04-09T00:05:00", "duration": "105min", "interval": 30, "level": "realistic"},
                    "space": {"systems": "GE", "nav": nav, **antex}, "receiver": [{"name": "ROOF", "position": [46.8771, 7.4653, 956.4]}]})
own = compare(roof.first.observations, "low-cost", nav=nav, space=antex)                 # in place of the first argument: a RINEX file of your receiver
print(own.summary())
own.profile.write("out/first_guess.toml")                                               # settings before the corrections; fit(...) has the corrected ones
```

Use a file with the interval that you want to simulate: errors that last for some seconds look like noise at 30 s, but not at 1 s. Multipath belongs to the site as well; if you add the
reflections of the site yourself (`multipath`, `ground-reflection`, `scene`), leave out what the profile has of them:

```toml
[receiver.effects.multipath-random]
enabled = false

[receiver.effects.signal-strength]
slow = false                            # the noise and the steps of the strength stay
```

Disturbances are switched on one by one:

```toml
[effects.multipath]                     # reflections at planes instead of random multipath
planes = [{ kind = "ground", height = 1.8, surface = "wet soil" }, { kind = "wall", distance = 12, azimuth = 90, surface = "glass" }]

[effects.multipath-random]
enabled = false

[effects.cycle-slips]
rate = 0.5                              # per satellite and hour
events = [["G05", "1C", 600, 7]]        # satellite, signal or "*", seconds, cycles

[effects.data-gaps]
events = [["*", 1200, 1260]]

[effects.horizon]
profile = [[0, 10], [90, 35], [180, 10]]        # azimuth, elevation [deg]
tunnels = [[300, 330]]                          # seconds without any satellite

[effects.scintillation]
s4 = 0.7
tau0 = 0.4
satellites = ["G05", "G30"]

[effects.ionosphere]
model = "nequick"

[effects.travelling-ionosphere]         # a wave that passes the stations one after another
amplitude = 0.5                         # TECU
period = 900
speed = 200
azimuth = 180

[effects.ground-motion]
steps = [[600, 0.3, -0.1, 0.05, 8]]     # an earthquake: seconds, east, north, up [m], rise time

[receiver.clock]
steering = "millisecond"                # or "continuous"
```

The truth file has the slips, the reported slips and the lost signals, so that methods which look for them can be judged:

```python
slips = ps.simulate({**scenario, "effects": {"cycle-slips": {"events": [["G05", "1C", 600, 7]], "flagged": 0.0}}}).first.truth
row, column = np.argwhere(slips.slip != 0)[0]
print(slips.links.names[row], slips.slip[row, column], slips.flag[row, column])       # G05 7.0 False
```

### Faults, interference, false signals

Faults belong to the satellites; every receiver sees them. `alert` marks the satellite as unhealthy in the navigation file after so many seconds.

```toml
[effects.faults]
events = [
    { satellites = "G05", kind = "clock", start = 600, duration = 900, rate = 0.05 },          # 5 cm/s, code and phase
    { satellites = "E", kind = "code", start = 1200, size = 8.0, signals = "1C" },
    { satellites = "G09", kind = "ephemeris", size = 500.0, direction = "along", alert = 300 },
]
random = { rate = 1e-2, length = 3600, size = [5, 200] }        # per satellite and hour; mean duration [s]; size [m]
```

`interference` lowers the strength of the signals by the power that a transmitter has at the receiver and by the overlap of the spectra; at the level "realistic" the noise and the loss of signals follow. `degradation` in
`pygnsssim.environment.interference` gives a map of its reach.

```toml
[effects.interference]
transmitters = [{ power = 20, kind = "chirp", frequency = 1575.42e6, bandwidth = 10e6, trajectory = [[0, 41.10, 29.00, 80], [600, 41.12, 29.04, 80]] }]      # dBm
```

`spoofing` gives the observations of a receiver that follows the signals of another place or time, for tests of detectors. All of this describes data in files; the package generates no transmission.

```toml
[effects.spoofing]
start = 600
path = [[600, 0, 0, 0], [1200, 300, -200, 0]]        # seconds; the false place moves away: east, north, up [m]
clock = [[600, 0], [1200, 150]]                      # shift of the time [m]
```

The truth file and the data sets have the marks `fault`, `spoofed` and `jam_to_noise`.

### Samples for software receivers

`pygnsssim iq` writes what the antenna receives as digital samples: the signals of GPS and Galileo with their codes and navigation messages, thermal noise, and the filter and quantiser of a front end. The geometry, clocks and atmosphere are
those of the scenario, whose interval must not be longer than 1 s; noise of the tracking and random multipath are left out, because the receiver that reads the file makes its own. Reflections of the effect `multipath` are in the samples.

```bash
pygnsssim iq examples/samples.toml -o samples.bin --rate 4e6 --bits 8        # 8 bytes per microsecond: 600 MB for 75 s
pygnsssim iq examples/samples.toml -o samples.bin --band L1 L2 L5            # samples_L1.bin, samples_L2.bin, samples_L5.bin
```

| `--band` | centre [MHz] | signals | usual rate | messages; time until all of them have been sent |
|---|---|---|---|---|
| `L1` | 1575.42 | GPS L1 C/A; Galileo E1-B and E1-C | 4 MHz | LNAV, 30 s; I/NAV, 30 s |
| `L2` | 1227.60 | GPS L2C (CM and CL) | 4 MHz | CNAV, 48 s |
| `L5` | 1176.45 | GPS L5 (I5 and Q5); Galileo E5a-I and E5a-Q | 12.5 MHz | CNAV, 24 s; F/NAV, 50 s |

Every band has a file of its own with the same satellites, clocks and place, as a front end with several channels writes them. At the level `basic` every satellite sends every signal; from the level `geodetic` on, L2C and L5 come only from
the types of GPS satellites that have them.

```python
from pygnsssim.products.iq import FrontEnd, write_iq

brief = {**scenario, "scenario": {**scenario["scenario"], "duration": 0.05, "interval": 0.05}}
write_iq("out/samples.bin", brief, FrontEnd(rate=2e6, bits=2))
```

Values of up to 8 bits take one byte, I and Q in turn; `--bits 16` gives two bytes, `--bits 32` floating point numbers, `--real` one value per sample at an intermediate frequency. A file `.sdrx` beside the samples describes them
in the form of the ION metadata standard. A receiver needs the time of the table after it has found the satellites, and some seconds more for its first position: 60 to
75 s are enough for L1, 90 s for L2 and L5. The settings for GNSS-SDR on each band are in `validation/software_receiver.py`; positions that its version
0.0.19 computes from L2C or E5a alone are off by some metres for a reason in the receiver (`docs/validation.md`).

The files are meant for receivers in software. The package does not transmit them; signals in these bands must not be transmitted without a licence.

### Integrity

The monitor of advanced RAIM compares the position with those that leave out one satellite or one constellation, and gives protection levels:

```python
from pygnsssim.experiments import monitor

faulty = ps.simulate({**scenario, "effects": {"noise": {"code": 0.05}, "group-delay": {"enabled": False},
                                              "faults": {"events": [{"satellites": "G05", "kind": "clock", "start": 600, "rate": 0.05}]}}})
print(monitor(faulty.first, exclusion=True).summary(vertical_limit=35))
```

With `orbits = BroadcastEphemeris(sim.products.nav)` and precise orbits in the scenario the real errors of the broadcast ephemerides take part.

### Between buildings

The effect `scene` follows the rays between buildings, the ground and trees: satellites are hidden, seen by reflection only (NLOS), or weakened at an edge. Buildings are given one by one, or come from a file of OpenStreetMap
(`.osm`), GeoJSON, CityGML (`.gml`) or OBJ:

```toml
[effects.scene]
file = "quarter.osm"                    # buildings with their tags height or building:levels
origin = [41.0055, 28.9769, 71.0]       # zero point: latitude, longitude, height of the ground
order = 2                               # reflections one after another
trees = [{ position = [12, 40], radius = 3, bottom = 2, top = 9 }]

[effects.multipath-random]              # at the level "realistic": the scene takes its place
enabled = false
```

```python
street = [{"footprint": [[10, -100], [20, -100], [20, 100], [10, 100]], "height": 20},           # east, north [m]
          {"footprint": [[-20, -100], [-10, -100], [-10, 100], [-20, 100]], "height": 20, "surface": "glass"}]
canyon = ps.simulate({**scenario, "effects": {"scene": {"buildings": street}}}).first.truth
hidden = canyon.links.notes["nlos"] & ~canyon.lost[:, 0]                                     # received without a line of sight
print(np.median(canyon.code["scene"][hidden, 0]))                                            # their ranges are some metres too long
```

The truth file has the mark `nlos` for every satellite and epoch. Without a map, `land-mobile` draws the channel of a kind of surroundings at random (ITU-R P.681); the states change with the way that the receiver travels:

```toml
[effects.land-mobile]
environment = "suburban"                # "urban", "village", "wooded", "residential"
delay = 30.0                            # mean detour of diffuse waves [m]; without it there are no errors of the code
```

### Reflectometry

`ground-reflection` makes the strength of low satellites oscillate as at a tide gauge or a snow station. The height of the antenna may be a number, a table over time, or a tide:

```toml
[effects.ground-reflection]
height = { mean = 5.0, tides = [[1.0, 12.42, 40.0]] }       # metres; amplitude [m], period [h], phase [deg]
surface = "sea water"
azimuth = [90, 200]                                         # where the water is
roughness = 0.05

[products]
files = ["snr"]                                             # strengths for gnssrefl
```

```python
from pygnsssim.analysis.reflectometry import reflector_heights

pier = {**scenario, "scenario": {**scenario["scenario"], "duration": "90min"},
        "effects": {"ground-reflection": {"height": 4.0, "surface": "sea water"}}}
arcs = reflector_heights(ps.simulate(pier).first.truth)
print(np.median([a.height for a in arcs]))                                                   # 4.0
```

`landscape` looks at the ground in three dimensions: slopes, uneven or ploughed fields, an elevation model, roughness, and areas with another surface. Soil dries after rain:

```toml
[effects.landscape]
height = 2.0                                                # of the antenna above the ground at its foot, or a table, or with tides

[effects.landscape.terrain]
slope = 3.0                                                 # percent, falling towards the aspect
aspect = 120                                                # degrees
undulation = { rms = 0.03, length = 3.0, seed = 1 }         # metres
furrows = { depth = 0.08, spacing = 0.75, azimuth = 20 }    # rows in the direction 20 degrees
# file = "field.asc"                                        # elevation model: .asc, .xyz, .csv, .npz; origin = [x, y] of the antenna in it

[effects.landscape.ground]
roughness = 0.01                                            # what is smaller than some centimetres: standard deviation
length = 0.08                                               # and correlation length [m]
surface = { kind = "soil", texture = "loam", moisture = { mean = 0.08, pulses = [[200000, 0.25, 3.0]] }, deep = 0.2, scale = 0.05 }
# rain after 200000 s adds 0.25 m3/m3, which decays within 3 days; 0.2 m3/m3 below, approached within 5 cm

[[effects.landscape.patches]]
circle = [10, 25, 6]                                        # east, north, radius [m]; or polygon = [[x, y], ...], sector = [from, to, nearest, farthest]
surface = "fresh water"
step = -0.3                                                 # its height against the terrain
```

The sea has tides, surges, waves, a coast, and ships:

```toml
[effects.landscape]
height = 2.0                                                # of the antenna above the quay; without a coast and terrain: above the mean sea

[effects.landscape.water]
surface = "sea water"
level = { mean = -3.0, constituents = { M2 = [0.8, 120], S2 = [0.3, 150], K1 = [0.1, 60] }, storms = [[400000, 0.6, 18]] }
# metres against the ground at the foot of the antenna; [amplitude, Greenwich phase lag in degrees]; a surge: [seconds of its peak, metres, hours]
# or the record of a gauge: level = { file = "gauge.csv" }, rows "2026-06-01T00:00:00, -2.95"
pressure = { mean = 1015, storms = [[400000, -30, 24]] }    # hPa: the sea rises by 1 cm for 1 hPa less
wind = { mean = 4, storms = [[400000, 14, 18]] }            # m/s, raises waves over the
fetch = 5                                                   # length of the water [km]
swell = { height = 0.2, period = 9 }                        # metres, seconds
coast = { direction = 180, distance = 8 }                   # a quay: the water begins 8 m to the south; slope = 8: a beach that falls by 8 %

[[effects.landscape.structures]]                            # a moored ship: length, breadth, height above the water; it follows the tide
size = [90, 15, 12]
center = [40, -45]                                          # east, north
heading = 90
base = "water"
present = [90000, 260000]                                   # seconds; without this line it is always there

[[effects.landscape.structures]]                            # a ship that passes
size = [60, 10, 9]
track = [[30000, -800, -150], [30400, 800, -150]]           # seconds, east, north
base = "water"

[[effects.landscape.structures]]                            # a building on the quay; bottom = 5 would make it a bridge or a deck
size = [20, 10, 8]
center = [-15, 20]
surface = "concrete"
```

The waterline moves over the terrain: with an elevation model of the shore no `coast` is needed, everything below the level of the water is wet. Waves weaken the oscillation of the strength at high elevations and make it fluctuate.
The surroundings over time (level, wave height and period, wind) are in the file `..._environment.csv`. `truth.links.notes["apparent-height"]` has the height that the oscillation of the strength shows, for every satellite and epoch: compare a
retrieval with it. `truth.links.notes["reflector-height"]` is the vertical distance between the antenna and the point of reflection; on level surfaces both are the same, on a slope of 2 % they differ by up to some decimetres.
Both are in the truth file as well.

Plants grow, snow falls, melts and freezes again, the sea freezes:

```toml
[effects.landscape]
height = 2.5                                                # above the soil, also when snow lies on it

[effects.landscape.ground]
surface = { kind = "soil", texture = "loam", moisture = 0.25, temperature = { file = "soil.csv" } }     # below 0 degrees the soil freezes

[effects.landscape.ground.canopy]
height = { mean = 0.03, growth = [[8.6e6, 0.85, 45], [1.5e7, -0.8, 1]] }     # metres: [seconds at half of it, size, days from 10 to 90 %]; the second one: harvest
water = { mean = 0.05, growth = [[8.6e6, 2.5, 45], [1.4e7, -1.5, 30], [1.5e7, -1.0, 1]] }      # kg of water in the plants per m2: their density

[effects.landscape.snow]
temperature = { file = "air.csv" }                          # degrees C; the snow is computed from the weather
precipitation = { file = "rain.csv" }                       # mm/h
# or: depth = { rows = [[0, 0.1], [864000, 0.6]] }, density = 250, wetness = 0.0

[effects.landscape.water.ice]                               # only with water
temperature = { mean = -10, tides = [[18, 8766, 0]] }       # of the air, from which the ice grows; or thickness = 0.4
share = 0.9                                                 # of the water that is covered
kind = "columnar"                                           # "frazil", "old", or "fresh" on lakes
snow = 0.1
```

Files have rows `2026-01-01T00:00:00, -3.5`. `patches` can have their own `canopy`, so that bare and dense places lie side by side.

If the receiver has a profile, leave out the reflections that it contains (see above). The antenna decides how much the moisture of the soil changes phase and amplitude of the oscillation, and how far the height that is found is from the true one. The default, `antenna = "geodetic"`, was computed from the
construction of a geodetic antenna. For a small antenna on a metal plate choose the diameter of the plate, `antenna = "patch-10"`, `"patch-15"` or `"patch-20"`: the results depend strongly on it. If you know the responses of your antenna, give them as
`gain = [[-90, -25, -20], ..., [90, 0, -20]]`, elevation, right-handed and left-handed [dB], or with two more columns for the phases [deg]. `antenna = "turnstile"` is an ideal antenna that neither moves heights nor turns phases, for tests. Heights above the sea
are probably moved too far by `"geodetic"`, see [models](models.md); simulate the ideal antenna as well if absolute heights matter.

Weeks and months are simulated day by day, with one observation file for each day:

```bash
pygnsssim run examples/soil.toml --by-day -o field           # ROOF00XXX_S_20261520000_01D_30S_MO.rnx, ...
pygnsssim run examples/crop.toml --by-day --every 5 -o crop  # only every fifth day of a season
```

Heights, moisture and everything else that changes slowly count from the beginning of the campaign; noise is new on every day. `field/<scenario>_<receiver>_environment.csv` has the true height and moisture over time. In Python:

```python
from pygnsssim.analysis.reflectometry import reflection_phases

field = {**scenario, "scenario": {**scenario["scenario"], "duration": "90min"},
         "effects": {"landscape": {"height": 2.0, "terrain": {"slope": 3.0, "aspect": 120}, "ground": {"surface": {"kind": "soil", "moisture": 0.2}}}}}
truth = ps.simulate(field).first.truth
truth.links.notes["environment"]["moisture_ground"], truth.links.notes["apparent-height"]     # what a retrieval should find
phases = reflection_phases(truth, height=2.0)                                                 # amplitude and phase of every arc
```

### Products and their errors

The observations come from the truth. What the user of the data knows is written to the files that `[products]` names: `nav`, `sp3`, `clk`, `bia`, `erp`, `att` (ORBEX), `ionex`. With `accuracy` these
files get errors, `"final"`, `"rapid"`, `"ultra-observed"` or `"ultra-predicted"` of the size that the IGS states, or own ones,
`accuracy = { orbit = 0.05, clock_variation = 5e-11, phase_bias = 0.01 }`. The observations do not change with them.

Further files belong to the receivers: `rtcm` (stream of a base station, RTCM 3), `met` (RINEX meteorological data), `nmea` (true positions), `snr` (strengths for gnssrefl); `ssr` are corrections to the broadcast
ephemerides (IGS SSR), `has` the pages of the Galileo High Accuracy Service, `sbas` the messages of a satellite-based augmentation system in the form of RTKLIB. For a test in real time the messages can be taken one by one, late or interrupted:

```python
from pygnsssim.products.stream import messages

for seconds, message in messages(sim, "ROOF", latency=1.2, outages=[[300, 360]]):
    pass                                        # send(message) at the time seconds
```

`clocks = "simulated"` in `[space]` replaces the clocks of the satellites by simulated ones with the stability of their type.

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

### Pictures

What happens at every step of a simulation can be seen. The pictures need matplotlib (`pip install matplotlib`).

```bash
pygnsssim show examples/baseline.toml -o pictures              # pictures/index.html, and every picture as a file
pygnsssim show examples/harbour.toml --day 2 -o harbour        # one day of a campaign, with its surroundings
pygnsssim show examples/baseline.toml --satellite G05 --receiver ROVE --format pdf
```

The page goes through the simulation in the order of its steps: ways of the satellites; surface, water, ships and buildings around the antenna, and the places from which signals are reflected; what every
effect adds to the signal of one satellite, and its size; one observation as a table whose sum is the number in the RINEX file; the receiver; the file; and at last what can be found from the file, heights of a
reflecting surface and positions, compared with the truth. It contains its pictures, so that it can be sent as one file.

In Python every picture is a function that returns a figure of matplotlib:

```python
from pygnsssim import pictures

figure = pictures.journey(sim.first)                           # what every step adds to the signal of one satellite
pages = pictures.show(sim, "out/pictures")                     # the page and all pictures
account = pictures.account(sim.first)                          # one observation: every step with its metres
assert abs(sum(step[2] for step in account["steps"]) - account["code"]) < 1e-6
```

For the result of one receiver there are `sky`, `visibility`, `journey`, `sizes`, `strength`, `receiver`, `observations`, `influence`, and with a reflecting surface `oscillation` and `heights`; for a whole simulation
`places`, `relief`, `section`, `footprints` and `changes` (effect `landscape`) and `street` (effect `scene`); `errors` draws a result of the closed loop.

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

`close_rtk(sim, "ROVE", "BASE")` computes a baseline between two receivers, `close_ppp` a precise point positioning with the products of the simulation:

```python
from pygnsssim.analysis.closure import close_ppp

fixed = close_ppp(station, ambiguity_resolution=True)
print(fixed)
assert np.linalg.norm(fixed.final) < 0.01
```

`close_heading` uses two antennas on a platform, `close_ins` a base station and the IMU, `close_network` a virtual reference station from a network of receivers.

A closed loop tests the conventions, not the physics, see [validation](validation.md).

## 6. Visibility

```bash
pygnsssim sky 41.10 29.02 100 --date 2026-06-01 --systems GREC --mask 10 --session 60
```

```python
from pygnsssim.analysis.sky import sky

s = sky(sim.first.truth.links)
print(s.total.min(), s.pdop.mean())
```

## 7. Own constellations and receivers in orbit

A `[[constellation]]` adds satellites that do not exist (yet). Its letter must differ from those in `[space] systems`; the letter L is free in the file formats. More than 99 satellites need several letters.

```toml
[space]
systems = "GE"                          # or "" for the own satellites alone

[[constellation]]
system = "LMN"
name = "low orbits"
walker = { total = 240, planes = 12, phasing = 1, inclination = 55, altitude = 1000e3 }
forces = { degree = 20, drag = 0.02 }   # motion = "numerical" (default), "j2" or "kepler"
clock = "BEIDOU-3M-CAST"                # stability of this type, or { h0 = 1e-22, h2 = 1e-30 }, or "none"

[[constellation.signals]]
band = "1"                              # observation codes C1C, L1C, ...
mode = "C"
frequency = 1575.42e6
modulation = "BPSK(1)"                  # "BOC(1,1)", "MBOC", "AltBOC"
power = 5.0                             # EIRP [dBW]

[[constellation.signals]]
band = "5"
mode = "Q"
frequency = 1176.45e6
modulation = "BPSK(10)"
power = 5.0
```

In place of `walker`: `elements = [[a, e, i, node, perigee, mean anomaly], ...]` (metres, degrees), `tle = "file.tle"` (needs the package sgp4), or `almanac = "file.alm"` with the letter G for GPS on
any date.

```python
from pygnsssim.analysis.coverage import coverage

low = {**scenario, "space": {"systems": ""}, "effects": {"ionosphere": {"enabled": False}}, "constellation": [{
    "system": "L", "walker": {"total": 72, "planes": 6, "phasing": 1, "inclination": 60, "altitude": 1200e3},
    "signals": [{"band": "1", "mode": "C", "frequency": 1575.42e6}, {"band": "5", "mode": "Q", "frequency": 1176.45e6, "modulation": "BPSK(10)"}]}]}
leo = ps.simulate(low)
print(coverage(leo.world.orbits, leo.world.satellites, leo.scenario.epochs[::20], step=30).summary())
```

`pygnsssim coverage scenario.toml` prints the same table. The thin-layer models of the ionosphere are made for satellites far above it; for low satellites use `model = "nequick"`, which integrates the electron density up to
the satellite.

A receiver on a satellite has an `orbit` with the same settings in place of a position. Its antenna looks upwards; a negative mask includes satellites below its horizon as long as the Earth does not hide them.

```python
sat = {"name": "SAT", "elevation_mask": -20, "orbit": {"elements": [[6878137, 0.001, 97.4, 20, 0, 0]]}}
above = ps.simulate({**scenario, "receiver": [sat], "effects": {"ionosphere": {"enabled": False}}})
print(above.first.truth.links.geodetic[2][0])                     # height [m]
```

## 8. Experiments

### Repetitions and parameter studies

`run` simulates a scenario many times with other random numbers, and with other settings if wanted. A measure makes numbers out of every simulation: `"spp"`, `"ppp"`, `"ppp-ar"`, `"rtk"`, or an own function.

```python
from pygnsssim.experiments import run

study = run(scenario, "spp", runs=5, changes={"effects.noise.code": [0.3, 1.0]}, workers=1)
print(study.summary())
print(study["up"])                              # one value per run; study.write("study.csv") saves the table
```

With `vary=["noise"]` only the noise changes, and the atmosphere stays the same. On the command line:

```bash
pygnsssim study roof.toml --measure rtk --runs 50 --set effects.noise.phase=0.002,0.004 -o study.csv
```

### Data sets for machine learning

```python
from pygnsssim.experiments import write_dataset

description = write_dataset({**scenario, "scenario": {**scenario["scenario"], "duration": "5min"}}, "out/slips", runs=4, workers=1, split=(0.5, 0.25, 0.25),
                            draw={"effects.cycle-slips.rate": [2.0, 20.0]})
print(description["parts"]["train"])
```

`train.npz`, `validation.npz` and `test.npz` have one row per observation: what the receiver knows (strength, elevation, changes of code and phase) and what only the simulation knows (slip, multipath, errors).
`dataset.json` explains the columns and holds the scenario and everything that was drawn.

### Coordinate series

```python
from pygnsssim.experiments import CoordinateNoise, coordinate_series

series, motion = coordinate_series([4208830, 2334850, 4171267], "2015-01-01", years=4, velocity=(20, 15, -2), annual=(1, 1, 4), interval=7,
                                   steps=[["2017-06-01", 10, -5, 20]], noise=CoordinateNoise(white=(1, 1, 3), flicker=(3, 3, 9)))
print(series.fit(steps=["2017-06-01"]).summary())
```

The [notebooks](../notebooks) show these tools step by step.

## 9. Own effects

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
