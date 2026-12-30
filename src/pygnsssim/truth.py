"""What was simulated: the truth behind the observations of one receiver.

``components`` holds what every effect added to the code and to the phase, in metres.  Their sum is the observation::

    code  = sum of the components
    phase = sum of the components + wavelength * ambiguity
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pygnsslab.constants import C

from .links import Links


@dataclass
class Truth:
    """Truth of one receiver; arrays have the rows and columns of ``links``."""

    links: Links
    #: receiver clock offset [s] and its rate [s/s] by epoch
    clock: np.ndarray
    clock_rate: np.ndarray
    #: component -> metres (n, m)
    code: dict[str, np.ndarray] = field(default_factory=dict)
    phase: dict[str, np.ndarray] = field(default_factory=dict)
    #: component -> rate of the phase [m/s]
    rate: dict[str, np.ndarray] = field(default_factory=dict)
    #: ambiguity [cycles]
    ambiguity: np.ndarray | None = None
    #: cycle slips at the epoch [cycles], and signals that were not received
    slip: np.ndarray | None = None
    lost: np.ndarray | None = None
    #: slips that the receiver reports
    flag: np.ndarray | None = None
    #: signals without a phase
    phase_lost: np.ndarray | None = None

    def table(self, kind: str = "code") -> dict[str, np.ndarray]:
        """Component -> values of ``"code"``, ``"phase"`` or ``"rate"``, all of the same shape."""
        return {k: np.broadcast_to(v if v.ndim == 2 else v[:, None], self.links.shape) for k, v in getattr(self, kind).items()}

    def total(self, kind: str = "code") -> np.ndarray:
        """Sum of all components."""
        out = np.zeros(self.links.shape)
        for v in self.table(kind).values():
            out += v
        return out

    @property
    def wavelength(self) -> np.ndarray:
        return C / self.links.frequency

    @property
    def reported_strength(self) -> np.ndarray:
        """Carrier-to-noise density as the receiver writes it [dB-Hz]: with the error of its estimate and in its steps."""
        value, step = self.links.cn0 + self.links.notes.get("strength-error", 0.0), self.links.notes.get("strength-resolution", 0.0)
        return np.round(value / step) * step if step > 0.0 else value

    def write(self, path) -> Path:
        """Save as a NumPy archive (``.npz``) or as text (``.csv``).

        The archive has one array for every field and component (``code/troposphere``, ``phase/troposphere``, ...); :func:`read_truth`
        reads it.  The text file has one line for every epoch, satellite and signal.
        """
        path = Path(path)
        k = self.links
        if path.suffix == ".csv":
            self._write_csv(path)
            return path
        data = {
            "epochs": k.epochs, "epoch_index": k.epoch_index, "satellites": np.array(k.satellites), "sat_index": k.sat_index,
            "signals": np.array(json.dumps(k.signals)), "frequency": k.frequency, "receiver_xyz": k.receiver_xyz,
            "receiver_velocity": k.receiver_velocity, "receiver_clock": self.clock, "receiver_clock_rate": self.clock_rate,
            "sat_xyz": k.sat_xyz, "sat_clock": k.sat_clock, "sat_clock_relativistic": k.sat_clock_relativistic,
            "distance": k.distance, "elevation": k.elevation, "azimuth": k.azimuth, "cn0": k.cn0,
            "ambiguity": self.ambiguity, "slip": self.slip, "lost": self.lost, "flag": self.flag, "phase_lost": self.phase_lost,
            **{name.replace("-", "_"): k.notes.get(name) for name in ("nlos", "fault", "spoofed", "jam-to-noise", "reflector-height", "apparent-height")},
        }
        for kind in ("code", "phase", "rate"):
            data.update({f"{kind}/{name}": v for name, v in getattr(self, kind).items()})
        np.savez_compressed(path, **{a: b for a, b in data.items() if b is not None})
        return path

    def _write_csv(self, path: Path) -> None:
        k = self.links
        names = k.signal_names()
        rows, cols = np.nonzero(names != "")
        code, phase = self.table("code"), self.table("phase")
        head = ["time", "satellite", "signal", "elevation_deg", "azimuth_deg", "cn0_dbhz", "ambiguity_cycles", "lost"]
        hidden = k.notes.get("nlos")
        head += (["nlos"] if hidden is not None else []) + [f"code_{c}_m" for c in code] + [f"phase_{c}_m" for c in phase]
        time = np.datetime_as_string(k.epochs, unit="ms")
        deg = np.degrees(k.elevation), np.degrees(k.azimuth)
        with open(path, "w", encoding="ascii") as fh:
            fh.write(",".join(head) + "\n")
            for i, j in zip(rows, cols, strict=True):
                values = [] if hidden is None else [str(int(hidden[i]))]
                values += [f"{code[c][i, j]:.5f}" for c in code] + [f"{phase[c][i, j]:.5f}" for c in phase]
                fh.write(f"{time[k.epoch_index[i]]},{k.names[i]},{names[i, j]},{deg[0][i]:.4f},{deg[1][i]:.4f},{k.cn0[i, j]:.2f},"
                         f"{self.ambiguity[i, j]:.1f},{int(self.lost[i, j])}," + ",".join(values) + "\n")


def read_truth(path) -> dict[str, np.ndarray]:
    """The arrays of a truth file (``.npz``); ``signals`` is a dictionary."""
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files}
    out["signals"] = json.loads(str(out["signals"]))
    return out
