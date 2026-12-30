"""One plain sentence for every step of a simulation."""

from __future__ import annotations

import inspect

from .. import effects

WORDS = {
    # parts that no effect makes
    "range": "Distance between the satellite when it sends and the antenna when it receives.",
    "satellite-clock": "The clock of the satellite is wrong; its error as a distance.",
    "relativistic-clock": "The clock of the satellite runs faster and slower on its way, because the orbit is not a circle.",
    "receiver-clock": "The clock of the receiver is wrong, by the same amount for all satellites.",
    "smoothing": "The receiver smooths the code with the phase.",
    # movements of the antenna
    "ground-motion": "The ground moves: an earthquake or a landslide.",
    "ocean-loading": "The tides of the sea press the ground down.",
    "own-displacement": "A movement of the antenna from a table.",
    "pole-tide": "The axis of the Earth moves, and the ground follows.",
    "solid-earth-tide": "Moon and Sun lift the ground, by up to some decimetres.",
    "station-motion": "The station moves over the years, with its plate and the seasons.",
    # at the satellite
    "beidou2-code-variation": "BeiDou-2 satellites have an error of the code that depends on the elevation.",
    "faults": "A satellite is out of order.",
    "group-delay": "The signals leave the satellite with small delays that differ from band to band.",
    "satellite-bias": "Constant offsets of the code and the phase in the satellite.",
    "system-time-offset": "Every constellation has its own time.",
    # on the way
    "ionosphere": "Free electrons in the upper atmosphere delay the code and advance the phase by the same amount, more on lower frequencies.",
    "ionosphere-front": "A steep front in the ionosphere moves over the stations.",
    "ionosphere-second-order": "A small additional part of the ionosphere that comes from the magnetic field.",
    "receiver-relativity": "The clock of a receiver in orbit does not run like one on the ground.",
    "shapiro": "The gravity of the Earth delays the signal, by up to two centimetres.",
    "travelling-ionosphere": "A wave of electrons moves over the stations.",
    "troposphere": "The air delays the signal, by 2.3 m at the zenith and ten times as much near the horizon.",
    "troposphere-front": "A weather front with other moisture moves over the stations.",
    "turbulence": "Clouds of moist air drift over the station.",
    # around the antenna
    "ground-reflection": "Waves reflected from water, snow or soil below the antenna are added to the direct one.",
    "horizon": "Hills or buildings hide low satellites.",
    "land-mobile": "Trees and houses along the way of a vehicle weaken the signals at random.",
    "landscape": "Waves reflected from the surroundings in three dimensions are added to the direct one.",
    "multipath": "Waves reflected from the ground and from walls are added to the direct one.",
    "multipath-random": "Reflections that are not known one by one, as a random error of their usual size.",
    "scene": "Buildings and trees hide, bend and reflect the signals.",
    # at the antennas
    "antenna-deviation": "The antenna differs from the values in its calibration.",
    "phase-windup": "The antennas turn against each other, which moves the phase.",
    "receiver-antenna": "The point at which the antenna receives is not its mark, and depends on the direction.",
    "satellite-antenna": "The point from which the satellite sends is not its centre of mass.",
    "signal-strength": "How strong every signal arrives, by its elevation.",
    # in the receiver
    "channels": "The receiver follows a limited number of satellites.",
    "cycle-slips": "The receiver loses count of the waves.",
    "data-gaps": "The receiver does not record for some time.",
    "interference": "Other transmitters disturb the reception.",
    "noise": "Random errors of every measurement.",
    "phone-tracking": "Errors of a telephone with its small antenna.",
    "receiver-bias": "Constant offsets of every signal in the receiver.",
    "scintillation": "Irregular electrons make strength and phase flicker.",
    "spoofing": "The receiver follows false signals.",
    "tracking-noise": "Random errors of every measurement, larger for weak signals; the weakest are lost.",
}


def sentence(name: str) -> str:
    """What the step ``name`` is; for effects of the user the first line of their documentation."""
    if name in WORDS:
        return WORDS[name]
    text = (inspect.getdoc(effects.get(name)) or name).split("\n")[0].replace("``", "").rstrip(".,:;")
    return text + "."
