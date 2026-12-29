"""Statistics of real receivers: signal strength, noise and multipath of the code at stations with receivers of several makes.

The functions are used by ``signal_strength.py`` and ``receiver_statistics.py``.  The data come from the BKG GNSS Data Center.
"""

import numpy as np
from pygnsslab import io
from pygnsslab.coords import azimuth_elevation
from pygnsslab.download import Downloader
from pygnsslab.gnss import frequency
from pygnsslab.orbits.broadcast import BroadcastEphemeris

DAY = "2026-10-12"
#: stations with different receivers and antennas
STATIONS = ("WTZS00DEU", "WTZR00DEU", "POTS00DEU", "ZIM200CHE", "ONSA00SWE", "GANP00SVK", "ISTA00TUR", "MATE00ITA", "BRUX00BEL", "HERS00GBR")


def load(station: str, day: str = DAY, step: int = 1):
    """Observations and elevations: (ObsData, {system: elevation of every record [rad]})."""
    loader = Downloader()
    obs = io.read_rinex_obs(loader.obs(station, day))
    orbits = BroadcastEphemeris(io.read_rinex_nav(loader.nav(day)))
    here = np.array(obs.header.approx_position)
    elevation = {s: np.full(len(o), np.nan) for s, o in obs.systems.items()}
    for s, o in obs.systems.items():
        if s not in "GREC":
            continue
        order = np.argsort(o.epoch_idx, kind="stable")
        edges = np.searchsorted(o.epoch_idx[order], np.arange(obs.n_epochs + 1))
        for k in range(0, obs.n_epochs, 10):                              # every five minutes, linear in between
            rows = order[edges[k]: edges[k + 1]]
            if rows.size:
                xyz, _ = orbits.state([str(o.sats[i]) for i in o.sat_idx[rows]], obs.epochs[k], -0.075)
                elevation[s][rows] = azimuth_elevation(here, xyz)[1]
        for j in range(len(o.sats)):
            rows = np.flatnonzero(o.sat_idx == j)
            known = np.isfinite(elevation[s][rows])
            if known.sum() > 1:
                near = np.min(np.abs(o.epoch_idx[rows][:, None] - o.epoch_idx[rows][known][None, :]), axis=1) <= 10
                e = np.interp(o.epoch_idx[rows], o.epoch_idx[rows][known], elevation[s][rows][known])
                elevation[s][rows] = np.where(near, e, np.nan)
    return obs, elevation


def code_minus_carrier(obs, elevation, system: str, signal: str, others: tuple[str, str]):
    """Noise and multipath of the code of one signal [m]: the ionosphere is removed with the phases of two bands, the ambiguity by the mean of the pass.

    ``others``: signals whose phases are used, e.g. ``("1C", "2W")``.  Returns a list of passes with (epoch numbers, elevations, values).
    """
    o = obs.systems[system]
    f = {b: frequency(system, b) for b in {signal[0], others[0][0], others[1][0]}}
    c = 299792458.0
    need = ["C" + signal, "L" + others[0], "L" + others[1]]
    if any(n not in o.codes for n in need):
        return []
    p, l1, l2 = (o.values[:, o.codes.index(n)] for n in need)
    l1, l2 = l1 * c / f[others[0][0]], l2 * c / f[others[1][0]]
    f0, fa, fb = f[signal[0]], f[others[0][0]], f[others[1][0]]
    # ionosphere on the wanted frequency from the difference of the two phases
    ion = (l2 - l1) / (1.0 / fa**2 - 1.0 / fb**2) * (1.0 / f0**2) * 1.0
    free = p - (fa**2 * l1 - fb**2 * l2) / (fa**2 - fb**2) - ion
    out = []
    for j in range(len(o.sats)):
        rows = np.flatnonzero((o.sat_idx == j) & np.isfinite(free) & np.isfinite(elevation[system]))
        if rows.size < 40:
            continue
        rows = rows[np.argsort(o.epoch_idx[rows])]
        k, v, e = o.epoch_idx[rows], free[rows], elevation[system][rows]
        geometry_free = (l1 - l2)[rows]
        cut = np.flatnonzero((np.diff(k) > 2) | (np.abs(np.diff(geometry_free)) > 0.05) | (np.abs(np.diff(v)) > 6.0)) + 1
        for part in np.split(np.arange(rows.size), cut):
            if part.size >= 60:                                                                                    # 30 minutes
                w = np.sin(e[part])
                out.append((k[part], e[part], v[part] - np.sum(w * v[part]) / np.sum(w)))
    return out
