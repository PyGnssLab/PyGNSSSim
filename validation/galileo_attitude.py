"""Attitude of the Galileo satellites after the published law against the quaternions of CODE.

    python validation/galileo_attitude.py            # downloads products of CODE of some days

The yaw angle of the body axes is compared for all satellites every minute; days are chosen on which the Sun is close to one of the orbital planes.
"nominal" is the simple yaw steering without the modified law.
"""

import numpy as np
from pygnsslab import io
from pygnsslab.download import Downloader
from pygnsslab.models.satellite import nominal_attitude
from pygnsslab.orbits.precise import PreciseEphemeris
from pygnsslab.orbits.sunmoon import sun_moon_ecef

from pygnsssim.space.attitude import galileo_axes, sun_motion

DAYS = ("2026-01-17", "2026-02-25", "2026-04-29", "2026-08-21", "2026-10-26")


def main() -> None:
    loader = Downloader()
    print("Difference of the yaw angle to the quaternions of CODE [deg], Galileo, every minute")
    print("day          Sun within 4.1° of the orbital plane and 15° of noon or midnight            all other positions")
    print("             number   law: rms    max      nominal: rms    max                           number   law: rms    max")
    for day in DAYS:
        orbit = PreciseEphemeris(io.read_sp3(*loader.sp3(day, campaign="MGX", neighbours=True)))
        quaternions = io.read_orbex(loader.attitude(day, campaign="MGX"))
        antex = io.read_antex(loader.antex(day))
        t0 = np.datetime64(day)
        sats = [str(s) for s in orbit.sp3.sats if s[0] == "E" and antex.satellite(str(s), t0) is not None]
        early = np.array([antex.satellite(s, t0).type.startswith("GALILEO-1") for s in sats])
        rows = []
        for t in t0 + np.arange(0, 86400, 60) * np.timedelta64(1, "s"):
            pos, _, vel = orbit.state(sats, t, velocity=True)
            sun = np.tile(sun_moon_ecef(t)[0], (len(sats), 1))
            truth = quaternions.axes(sats, t)[0]
            motion = sun_motion(np.full(len(sats), t))
            law = np.where(early[:, None], galileo_axes(pos, vel, sun, True, motion)[0], galileo_axes(pos, vel, sun, False, motion)[0])
            simple = nominal_attitude(pos, sun[0])[0]
            r = pos / np.linalg.norm(pos, axis=1)[:, None]
            n = np.cross(r, vel + np.cross([0, 0, 7.2921151467e-5], pos))
            n /= np.linalg.norm(n, axis=1)[:, None]
            s = sun[0] / np.linalg.norm(sun[0])
            beta = np.degrees(np.arcsin(n @ s))
            mu = np.degrees(np.arctan2(np.cross(n, r) @ s, np.abs(r @ s)))
            angle = [np.degrees(np.arccos(np.clip(np.sum(x * truth, axis=1), -1, 1))) for x in (law, simple)]
            rows += list(zip(beta, mu, *angle, strict=True))
        b, m, a, c = np.array(rows).T
        ok = np.isfinite(a)
        near = ok & (np.abs(b) < 4.1) & (np.abs(m) < 15)
        rest = ok & ~near
        def text(v, q):
            return f"{np.sqrt(np.mean(v[q] ** 2)):6.2f} {v[q].max():6.1f}" if q.any() else "     -      -"
        print(f"{day}   {near.sum():6d}   {text(a, near)}        {text(c, near)}                              {rest.sum():6d}   {text(a, rest)}")


if __name__ == "__main__":
    main()
