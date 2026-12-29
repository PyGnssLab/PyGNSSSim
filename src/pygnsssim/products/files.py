"""Writing of product files: orbits (SP3-d), clocks (RINEX clock), biases (SINEX-BIAS), Earth rotation (IGS ERP), navigation messages (RINEX),
attitude (ORBEX), maps of the ionosphere (IONEX), meteorological data (RINEX) and positions as NMEA sentences.

References
----------
* Hilla (2016): SP3-d
* Ray and Gurtner (2006): RINEX clock files, version 3.00
* Schaer (2018): SINEX-BIAS 1.00
* Romero (2020): RINEX 3.05, navigation files
* Kouba and Mireault (1998): format of the Earth rotation files, version 2
* Loyer et al. (2021): ORBEX
* Schaer et al. (1998): IONEX

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import datetime as dt
import gzip
from pathlib import Path

import numpy as np
from pygnsslab import gtime
from pygnsslab.constants import AS2RAD

from .. import __version__


def _save(path, lines: list[str]) -> Path:
    path = Path(path)
    data = ("\n".join(lines) + "\n").encode("ascii", "replace")
    if path.suffix == ".gz":
        with gzip.open(path, "wb") as fh:
            fh.write(data)
    else:
        path.write_bytes(data)
    return path


def _label(content: str, label: str) -> str:
    return f"{content[:60]:<60}{label}"


def _now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y%m%d %H%M%S UTC")


def _calendar(t) -> tuple[int, int, int, int, int, float]:
    y, mo, d, h, mi, s = gtime.calendar(t)
    return int(y), int(mo), int(d), int(h), int(mi), float(s)


def _utc(t) -> tuple[int, int, int, int, int, float]:
    """Calendar and time of day in UTC; a leap second is 23:59:60."""
    u = gtime.gpst_to_utc(t)
    if float(gtime.gpst_minus_utc(t + np.timedelta64(1, "s"))) > float(gtime.gpst_minus_utc(t)):
        y, mo, d, h, mi, s = _calendar(u - np.timedelta64(1, "s"))
        return y, mo, d, h, mi, s + 1.0
    return _calendar(u)


def _sinex_time(t) -> str:
    year, doy = gtime.year_doy(t)
    return f"{int(year):04d}:{int(doy):03d}:{int(gtime.seconds_of_day(t)):05d}"


# ---------------------------------------------------------------------------
# orbits
# ---------------------------------------------------------------------------
def write_sp3(path, orbits, satellites: list[str], epochs: np.ndarray, frame: str = "IGS20", agency: str = "SIM",
              comments: tuple[str, ...] = ()) -> Path:
    """Positions and clocks at ``epochs`` (constant interval).  The clocks do not contain the periodic relativistic term, as the format demands."""
    interval = float((epochs[1] - epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9 if epochs.size > 1 else 900.0
    table = []
    for t in epochs:
        pos, clk, vel = orbits.state(satellites, t, 0.0, velocity=True)
        table.append((pos, clk + 2.0 * np.sum(pos * vel, axis=1) / 299792458.0**2))
    keep = [i for i in range(len(satellites)) if any(np.isfinite(p[i]).all() for p, _ in table)]
    names = [satellites[i] for i in keep]
    y, mo, d, h, mi, s = _calendar(epochs[0])
    week, sow = gtime.gps_week_sow(epochs[0])
    day = float(gtime.mjd(epochs[0]))
    out = [f"#dP{y:4d} {mo:2d} {d:2d} {h:2d} {mi:2d} {s:11.8f} {epochs.size:7d} {'ORBIT':>5s} {frame:>5s} {'FIT':>3s} {agency:>4s}",
           f"## {int(week):4d} {float(sow):15.8f} {interval:14.8f} {int(day):5d} {day % 1:15.13f}"]
    rows = max(5, -(-len(names) // 17))
    for r in range(rows):
        part = names[17 * r: 17 * r + 17]
        out.append((f"+  {len(names):3d}   " if r == 0 else "+" + " " * 8) + "".join(f"{x:>3s}" for x in part + ["  0"] * (17 - len(part))))
    for _ in range(rows):
        out.append("++" + " " * 7 + "  0" * 17)
    system = names[0][0] if len({x[0] for x in names}) == 1 and names else "M"
    out += [f"%c {system:<2s} cc GPS ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc", "%c cc cc ccc ccc cccc cccc cccc cccc ccccc ccccc ccccc ccccc",
            "%f  1.2500000  1.025000000  0.00000000000  0.000000000000000", "%f  0.0000000  0.000000000  0.00000000000  0.000000000000000",
            "%i    0    0    0    0      0      0      0      0         0", "%i    0    0    0    0      0      0      0      0         0"]
    text = ["SIMULATED DATA, NOT MEASURED", f"pygnsssim {__version__}", *comments]
    out += [f"/* {c[:77]}" for c in text + [""] * (4 - len(text))]
    for t, (pos, clk) in zip(epochs, table, strict=True):
        y, mo, d, h, mi, s = _calendar(t)
        out.append(f"*  {y:4d} {mo:2d} {d:2d} {h:2d} {mi:2d} {s:11.8f}")
        for i, name in zip(keep, names, strict=True):
            p = pos[i] / 1e3 if np.isfinite(pos[i]).all() else np.zeros(3)
            c = clk[i] * 1e6 if np.isfinite(clk[i]) else 999999.999999
            out.append(f"P{name}{p[0]:14.6f}{p[1]:14.6f}{p[2]:14.6f}{c:14.6f}")
    out.append("EOF")
    return _save(path, out)


# ---------------------------------------------------------------------------
# clocks
# ---------------------------------------------------------------------------
def write_clk(path, orbits, satellites: list[str], epochs: np.ndarray, agency: str = "SIM", antex: str = "igs20.atx") -> Path:
    """Satellite clocks (records ``AS``) without the periodic relativistic term."""
    interval = float((epochs[1] - epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9 if epochs.size > 1 else 30.0
    body = []
    seen = set()
    for t in epochs:
        pos, clk, vel = orbits.state(satellites, t, 0.0, velocity=True)
        clk = clk + 2.0 * np.sum(pos * vel, axis=1) / 299792458.0**2
        y, mo, d, h, mi, s = _calendar(t)
        for i, name in enumerate(satellites):
            if np.isfinite(clk[i]):
                seen.add(name)
                body.append(f"AS {name}  {y:4d}{mo:3d}{d:3d}{h:3d}{mi:3d}{s:10.6f}{1:3d}   {clk[i]:19.12E}")
    names = sorted(seen)
    letters = "".join(dict.fromkeys(x[0] for x in names))
    out = [_label(f"{3.0:9.2f}{'':11}{'C':<20}{letters if len(letters) == 1 else 'M':<20}", "RINEX VERSION / TYPE"),
           _label(f"{'pygnsssim ' + __version__:<20}{'PyGNSSLab':<20}{_now():<20}", "PGM / RUN BY / DATE"),
           _label("SIMULATED DATA, NOT MEASURED", "COMMENT"), _label("   GPS", "TIME SYSTEM ID"),
           _label(f"{interval:9.2f}", "INTERVAL"), _label(f"{int(gtime.gpst_minus_utc(epochs[0])):6d}", "LEAP SECONDS")]
    out += [_label(f"{x} {'pygnsssim':<17} {antex:<40}", "SYS / PCVS APPLIED") for x in letters]
    out += [_label(f"{1:6d}{'AS':>6s}", "# / TYPES OF DATA"), _label(f"{agency:<3s}  simulation", "ANALYSIS CENTER"),
            _label(f"{0:6d}    IGS20", "# OF SOLN STA / TRF"), _label(f"{len(names):6d}", "# OF SOLN SATS")]
    out += [_label(" ".join(names[k: k + 15]), "PRN LIST") for k in range(0, len(names), 15)]
    return _save(path, [*out, _label("", "END OF HEADER"), *body])


# ---------------------------------------------------------------------------
# biases
# ---------------------------------------------------------------------------
def write_bias(path, bias, start, end, antex=None, agency: str = "SIM") -> Path:
    """Observable-specific biases.  ``antex`` gives the space vehicle numbers; without it they are written as unknown (``G000``)."""
    now = np.datetime64(dt.datetime.now(dt.UTC).replace(tzinfo=None), "s")
    rows = []
    for (sat, code), entries in sorted(bias.osb.items()):
        antenna = antex.satellite(sat, start) if antex is not None else None
        number = (getattr(antenna, "svn", "") or "").strip() or f"{sat[0]}000"
        for a, b, value, unit in entries:
            a, b = a if a is not None else start, b if b is not None else end
            rows.append(f" OSB  {number:<4s} {sat} {'':9s} {code:<4s} {'':4s} {_sinex_time(a)} {_sinex_time(b)} {unit:<4s} {value:21.6f}"
                        f" {0.0:11.6f}")
    out = [f"%=BIA 1.00 {agency:<3s} {_sinex_time(now)} {agency:<3s} {_sinex_time(start)} {_sinex_time(end)} A {len(rows):08d}",
           "+FILE/REFERENCE",
           f" {'DESCRIPTION':<18s} simulated biases, not measured",
           f" {'SOFTWARE':<18s} pygnsssim {__version__}",
           "-FILE/REFERENCE",
           "+BIAS/DESCRIPTION",
           f" {'BIAS_MODE':<39s} ABSOLUTE",
           f" {'TIME_SYSTEM':<39s} G",
           "-BIAS/DESCRIPTION",
           "+BIAS/SOLUTION",
           "*BIAS SVN_ PRN STATION__ OBS1 OBS2 BIAS_START____ BIAS_END______ UNIT __ESTIMATED_VALUE____ _STD_DEV___",
           *rows,
           "-BIAS/SOLUTION",
           "%=ENDBIA"]
    return _save(path, out)


# ---------------------------------------------------------------------------
# Earth rotation
# ---------------------------------------------------------------------------
def write_erp(path, erp) -> Path:
    """Earth rotation parameters in the format of the IGS, version 2."""
    out = ["version 2", "SIMULATED DATA, NOT MEASURED", "",
           "  MJD      Xpole   Ypole  UT1-UTC    LOD  Xsig  Ysig  UTsig LODsig  Nr Nf Nt    Xrt    Yrt  Xrtsig Yrtsig",
           "            (10**-6\")       (0.1 usec)    (10**-6\")    (0.1 usec)              (10**-6\"/d) (10**-6\"/d)"]
    for k in range(erp.mjd.size):
        x, y, dx, dy = (v[k] / AS2RAD * 1e6 for v in (erp.xp, erp.yp, erp.xp_rate, erp.yp_rate))
        out.append(f"{erp.mjd[k]:8.2f} {x:7.0f} {y:7.0f} {erp.ut1_utc[k] * 1e7:8.0f} {erp.lod[k] * 1e7:6.0f} {0:5d} {0:5d} {0:6d} {0:6d}"
                   f" {0:3d} {0:2d} {0:2d} {dx:6.0f} {dy:6.0f} {0:5d} {0:5d}")
    return _save(path, out)


# ---------------------------------------------------------------------------
# navigation messages
# ---------------------------------------------------------------------------
_MESSAGES = {"LNAV", "INAV", "FNAV", "D1D2", "D1", "D2", "FDMA", "SBAS"}                        # those that RINEX 3 can hold


def _numbers(values) -> str:
    return "".join(f"{v:19.12E}" if np.isfinite(v) else " " * 19 for v in values)


def write_nav(path, nav, satellites: list[str] | None = None, start=None, end=None) -> Path:
    """Broadcast navigation messages as RINEX 3.05; messages that only RINEX 4 knows are left out.

    ``start``, ``end``: only messages with a reference epoch in this span.
    """
    head, body = nav.header, []
    letters = []
    for letter, table in nav.tables.items():
        c = table.columns
        for row in np.lexsort((c["toe_time"], c["sat"])):
            sat, message = str(c["sat"][row]), str(c["msg"][row])
            if message not in _MESSAGES or (satellites is not None and sat not in satellites):
                continue
            if (start is not None and c["toe_time"][row] < start) or (end is not None and c["toe_time"][row] > end):
                continue
            letters.append(letter)
            v = {k: float(c[k][row]) for k in c if k not in ("sat", "msg", "toc", "toe_time")}
            toc = c["toc"][row]
            if letter == "R":
                toc = gtime.gpst_to_utc(toc)
            elif letter == "C":
                toc = toc - np.timedelta64(14, "s")
            y, mo, d, h, mi, s = _calendar(toc)
            first = f"{sat} {y:4d} {mo:02d} {d:02d} {h:02d} {mi:02d} {int(s):02d}"
            if table.kind == "state":
                body.append(first + _numbers((v["af0"], v["af1"], v["tk"])))
                body += ["    " + _numbers((v[a] / 1e3, v["v" + a] / 1e3, v["a" + a] / 1e3, v[last]))
                         for a, last in (("x", "health"), ("y", "freq"), ("z", "age"))]
                if letter == "R":
                    body.append("    " + _numbers((np.nan, 999999999999.0, 999999999999.0, np.nan)))        # line of RINEX 3.05, values unknown
                continue
            body.append(first + _numbers((v["af0"], v["af1"], v["af2"])))
            for names in (("iode", "crs", "dn", "m0"), ("cuc", "e", "cus", "sqrta"), ("toe", "cic", "omega0", "cis"),
                          ("i0", "crc", "omega", "omegadot"), ("idot", "source", "week", "flag"), ("sva", "health", "tgd", "tgd2"), ("ttm", "fit")):
                body.append(("    " + _numbers(v[n] for n in names)).rstrip())
    letters = "".join(dict.fromkeys(letters))
    kind = letters if len(letters) == 1 else "M: MIXED"
    out = [_label(f"{3.05:9.2f}{'':11}{'N: GNSS NAV DATA':<20}{kind:<20}", "RINEX VERSION / TYPE"),
           _label(f"{'pygnsssim ' + __version__:<20}{'PyGNSSLab':<20}{_now():<20}", "PGM / RUN BY / DATE"),
           _label("PART OF SIMULATED DATA", "COMMENT")]
    for key, values in head.iono.items():
        out.append(_label(f"{key:<4s} " + "".join(f"{x:12.4E}" for x in values), "IONOSPHERIC CORR"))
    for key, (a0, a1, sow, week) in head.time_corr.items():
        out.append(_label(f"{key:<4s} {a0:17.10E}{a1:16.9E}{int(sow):7d}{int(week):5d}", "TIME SYSTEM CORR"))
    if head.leap_seconds is not None:
        out.append(_label(f"{head.leap_seconds:6d}", "LEAP SECONDS"))
    return _save(path, [*out, _label("", "END OF HEADER"), *body])


# ---------------------------------------------------------------------------
# attitude
# ---------------------------------------------------------------------------
def quaternion(ex: np.ndarray, ey: np.ndarray, ez: np.ndarray) -> np.ndarray:
    """Quaternions (n, 4), scalar first, of the rotation from the Earth-fixed to the body frame with the axes (n, 3), as in ORBEX files."""
    r = np.stack([ex, ey, ez], axis=2)                                             # columns: body axes in the Earth-fixed frame
    trace = r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]
    four = np.stack([1.0 + trace, 1.0 + 2.0 * r[:, 0, 0] - trace, 1.0 + 2.0 * r[:, 1, 1] - trace, 1.0 + 2.0 * r[:, 2, 2] - trace], axis=1)
    big = np.argmax(four, axis=1)                                                   # the largest component gives the others without cancellation
    n = np.arange(len(r))
    a, b, c = r[:, 1, 2] - r[:, 2, 1], r[:, 2, 0] - r[:, 0, 2], r[:, 0, 1] - r[:, 1, 0]
    d, e, f = r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1]
    x = four
    table = np.stack([np.stack([x[:, 0], a, b, c], 1), np.stack([a, x[:, 1], d, e], 1), np.stack([b, d, x[:, 2], f], 1), np.stack([c, e, f, x[:, 3]], 1)], 1)
    q = table[n, big] / (2.0 * np.sqrt(np.maximum(x[n, big], 1e-30)))[:, None]
    return q * np.where(q[:, :1] < 0.0, -1.0, 1.0)


def write_orbex(path, epochs: np.ndarray, satellites: list[str], axes, frame: str = "IGS20") -> Path:
    """Attitude quaternions; ``axes(t)`` gives the body axes (n, 3) of all satellites at an epoch, NaN if a satellite has none."""
    interval = float((epochs[1] - epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9 if epochs.size > 1 else 30.0

    def stamp(t):
        y, mo, d, h, mi, s = _calendar(t)
        return f"{y:04d} {mo:02d} {d:02d} {h:02d} {mi:02d} {s:015.12f}"

    out = ["%=ORBEX  0.09", "%%", "+FILE/DESCRIPTION", " DESCRIPTION         SIMULATED DATA, NOT MEASURED", f" CREATED_BY          pygnsssim {__version__}",
           " TIME_SYSTEM         GPS", f" START_TIME          {stamp(epochs[0])}", f" END_TIME            {stamp(epochs[-1])}",
           f" EPOCH_INTERVAL     {interval:10.3f}", f" COORD_SYSTEM        {frame}", " FRAME_TYPE          ECEF", " LIST_OF_REC_TYPES   ATT",
           "-FILE/DESCRIPTION", "+SATELLITE/ID_AND_DESCRIPTION", *(f" {s}" for s in satellites), "-SATELLITE/ID_AND_DESCRIPTION", "+EPHEMERIS/DATA",
           "*ATT RECORDS: ECEF --> SAT. BODY FRAME", "*REC_ID_              N ___q0_(scalar)_____  ___q1__x__________ ___q2__y___________ ___q3__z________"]
    for t in epochs:
        ex, ey, ez = axes(t)
        ok = np.flatnonzero(np.isfinite(ex).all(axis=1))
        out.append(f"## {stamp(t)}  7 {ok.size:3d}")
        q = quaternion(ex[ok], ey[ok], ez[ok])
        out += [f" ATT {satellites[i]:<16s} 4 {v[0]:20.16f} {v[1]:19.16f} {v[2]:19.16f} {v[3]:19.16f}" for i, v in zip(ok, q, strict=True)]
    return _save(path, [*out, "-EPHEMERIS/DATA", "%=END_ORBEX"])


# ---------------------------------------------------------------------------
# ionosphere
# ---------------------------------------------------------------------------
def write_ionex(path, epochs: np.ndarray, lats: np.ndarray, lons: np.ndarray, tec: np.ndarray, height: float = 450e3, radius: float = 6371e3) -> Path:
    """Maps of the vertical electron content ``tec`` [TECU] (epochs, latitudes, longitudes); latitudes and longitudes in degrees, equal steps."""
    interval = int(round(float((epochs[1] - epochs[0]).astype("timedelta64[ns]").astype(np.int64)) / 1e9)) if epochs.size > 1 else 0

    def stamp(t):
        y, mo, d, h, mi, s = _calendar(t)
        return f"{y:6d}{mo:6d}{d:6d}{h:6d}{mi:6d}{int(round(s)):6d}"

    def grid(a):
        return f"{a[0]:6.1f}{a[-1]:6.1f}{a[1] - a[0]:6.1f}"

    out = [_label(f"{1.0:8.1f}{'':12}{'IONOSPHERE MAPS':<20}{'MIX':<20}", "IONEX VERSION / TYPE"),
           _label(f"{'pygnsssim ' + __version__:<20}{'PyGNSSLab':<20}{_now()[:20]:<20}", "PGM / RUN BY / DATE"),
           _label("SIMULATED DATA, NOT MEASURED", "COMMENT"), _label(stamp(epochs[0]), "EPOCH OF FIRST MAP"), _label(stamp(epochs[-1]), "EPOCH OF LAST MAP"),
           _label(f"{interval:6d}", "INTERVAL"), _label(f"{epochs.size:6d}", "# OF MAPS IN FILE"), _label("  COSZ", "MAPPING FUNCTION"),
           _label(f"{0.0:8.1f}", "ELEVATION CUTOFF"),
           _label("", "OBSERVABLES USED"), _label(f"{radius / 1e3:8.1f}", "BASE RADIUS"), _label(f"{2:6d}", "MAP DIMENSION"),
           _label(f"  {height / 1e3:6.1f}{height / 1e3:6.1f}{0.0:6.1f}", "HGT1 / HGT2 / DHGT"), _label("  " + grid(lats), "LAT1 / LAT2 / DLAT"),
           _label("  " + grid(lons), "LON1 / LON2 / DLON"), _label(f"{-1:6d}", "EXPONENT"), _label("", "END OF HEADER")]
    for k, t in enumerate(epochs):
        out += [_label(f"{k + 1:6d}", "START OF TEC MAP"), _label(stamp(t), "EPOCH OF CURRENT MAP")]
        for i, lat in enumerate(lats):
            out.append(_label(f"  {lat:6.1f}{lons[0]:6.1f}{lons[-1]:6.1f}{lons[1] - lons[0]:6.1f}{height / 1e3:6.1f}", "LAT/LON1/LON2/DLON/H"))
            v = [f"{9999 if not np.isfinite(x) else int(round(x * 10)):5d}" for x in tec[k, i]]
            out += ["".join(v[j: j + 16]) for j in range(0, len(v), 16)]
        out.append(_label(f"{k + 1:6d}", "END OF TEC MAP"))
    return _save(path, [*out, _label("", "END OF FILE")])


# ---------------------------------------------------------------------------
# receivers
# ---------------------------------------------------------------------------
def write_met(path, name: str, xyz, epochs: np.ndarray, zenith: np.ndarray, lat: float, height: float) -> Path:
    """Meteorological observations (RINEX 3.05) that belong to the troposphere of the simulation.

    ``zenith`` (n, 2): hydrostatic and wet zenith delay [m].  The pressure is the one that gives the hydrostatic delay (Davis et al., 1985), the temperature
    that of the standard atmosphere, the humidity the one that gives the wet delay with this temperature (Saastamoinen, 1972).
    """
    from pygnsslab.models.troposphere import standard_atmosphere

    temperature = standard_atmosphere(height)[1]
    pressure = zenith[:, 0] * (1.0 - 0.00266 * np.cos(2.0 * lat) - 0.28e-6 * height) / 0.0022768
    vapour = zenith[:, 1] / (0.002277 * (1255.0 / temperature + 0.05))
    humidity = 100.0 * vapour / (6.108 * np.exp((17.15 * temperature - 4684.0) / (temperature - 38.45)))
    kinds = ("PR", "TD", "HR", "ZW", "ZD")
    out = [_label(f"{3.05:9.2f}{'':11}{'METEOROLOGICAL DATA':<20}", "RINEX VERSION / TYPE"),
           _label(f"{'pygnsssim ' + __version__:<20}{'PyGNSSLab':<20}{_now():<20}", "PGM / RUN BY / DATE"),
           _label("SIMULATED DATA, NOT MEASURED", "COMMENT"), _label(name, "MARKER NAME"),
           _label(f"{len(kinds):6d}" + "".join(f"    {k}" for k in kinds), "# / TYPES OF OBSERV")]
    out += [_label(f"{'':40}{0.0:7.1f}    {k}", "SENSOR MOD/TYPE/ACC") for k in kinds]
    out.append(_label("".join(f"{float(v):14.4f}" for v in xyz) + f"{height:14.4f} PR", "SENSOR POS XYZ/H"))
    out.append(_label("", "END OF HEADER"))
    for k, t in enumerate(epochs):
        y, mo, d, h, mi, s = _calendar(t)
        values = (pressure[k], temperature - 273.15, humidity[k], 1e3 * zenith[k, 1], 1e3 * zenith[k, 0])
        out.append(f" {y:4d} {mo:2d} {d:2d} {h:2d} {mi:2d} {int(s):2d}" + "".join(f"{v:7.1f}" for v in values))
    return _save(path, out)


def write_nmea(path, epochs: np.ndarray, xyz: np.ndarray, velocity: np.ndarray, satellites: np.ndarray, hdop: np.ndarray) -> Path:
    """GGA and RMC sentences of the true positions (n, 3); the height is ellipsoidal, the geoid height zero."""
    from pygnsslab.coords import ecef_to_geodetic

    lat, lon, height = ecef_to_geodetic(xyz)
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    east = co * velocity[:, 1] - so * velocity[:, 0]
    north = cl * velocity[:, 2] - sl * (co * velocity[:, 0] + so * velocity[:, 1])
    out = []

    def sentence(text):
        check = 0
        for ch in text:
            check ^= ord(ch)
        out.append(f"${text}*{check:02X}")

    def angle(value, width, letters):
        minutes = round(abs(np.degrees(value)) * 60.0, 7)
        return f"{int(minutes // 60):0{width}d}{minutes % 60:010.7f},{letters[int(value < 0)]}"

    for k, t in enumerate(epochs):
        y, mo, d, h, mi, s = _utc(t)
        clock = f"{h:02d}{mi:02d}{s:05.2f}"
        place = angle(lat[k], 2, "NS") + "," + angle(lon[k], 3, "EW")
        sentence(f"GNGGA,{clock},{place},1,{int(satellites[k]):02d},{min(hdop[k], 99.9):.1f},{height[k]:.4f},M,0.0,M,,")
        course = np.degrees(np.arctan2(east[k], north[k])) % 360.0
        sentence(f"GNRMC,{clock},A,{place},{np.hypot(east[k], north[k]) * 3600.0 / 1852.0:.3f},{course:.2f},{d:02d}{mo:02d}{y % 100:02d},,,A")
    return _save(path, out)


#: numbers added to the satellite numbers, and columns of the strengths by the band of RINEX, in the files of gnssrefl
SNR_SYSTEMS = {"G": 0, "R": 100, "E": 200, "C": 300}
SNR_COLUMNS = ("6", "1", "2", "5", "7", "8")


def write_snr(folder, name: str, truth, highest: float = 30.0) -> list[Path]:
    """Strength of the signals for reflectometry in the format of gnssrefl, ``ssssddd0.yy.snr66``, one file for every day.

    Columns: satellite, elevation, azimuth [deg], seconds of the day, rate of the elevation [deg/s], strengths [dB-Hz] of the bands 6, 1, 2, 5, 7, 8.
    ``highest``: elevation [deg] up to which satellites are written.
    """
    k = truth.links
    e, a = np.degrees(k.elevation), np.degrees(k.azimuth)
    lat, lon, _ = k.geodetic
    up = np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])[k.epoch_index]
    velocity = k.sat_velocity - k.receiver_velocity[k.epoch_index]
    turn = velocity - np.sum(velocity * k.direction, axis=1)[:, None] * k.direction                       # across the line of sight
    rate = np.degrees(np.sum(turn * up, axis=1) / (k.distance * np.cos(k.elevation)))
    strength = np.where(truth.lost, np.nan, truth.reported_strength)
    out, days = [], k.epochs.astype("datetime64[D]")
    prn = np.array([SNR_SYSTEMS.get(s[0], -1000) + int(s[1:]) if s[1:].isdigit() else -1 for s in k.satellites])[k.sat_index]
    table = np.zeros((len(k), 6))
    for system, signals in k.signals.items():
        rows = k.system == system
        for i, signal in reversed(list(enumerate(signals))):                                       # the first signal of a band counts
            if signal[0] in SNR_COLUMNS:
                v = strength[rows, i]
                column = SNR_COLUMNS.index(signal[0])
                table[rows, column] = np.where(np.isfinite(v), v, table[rows, column])
    for day in np.unique(days):
        rows = np.flatnonzero((days[k.epoch_index] == day) & (prn > 0) & (e <= highest) & (table > 0).any(axis=1))
        seconds = (k.epochs - day).astype("timedelta64[ms]").astype(np.int64)[k.epoch_index[rows]] / 1e3
        number = int((day - day.astype("datetime64[Y]").astype("datetime64[D]")).astype(int)) + 1
        path = Path(folder) / f"{name[:4].lower():_<4}{number:03d}0.{str(day)[2:4]}.snr66"
        with open(path, "w", encoding="ascii") as fh:
            for r, s in zip(rows, seconds, strict=True):
                fh.write(f"{prn[r]:3d}{e[r]:10.4f}{a[r]:10.4f}{s:10.1f}{rate[r]:10.6f}" + "".join(f"{v:7.2f}" for v in table[r]) + "\n")
        out.append(path)
    return out
