"""Writing of product files: orbits (SP3-d), clocks (RINEX clock), biases (SINEX-BIAS), Earth rotation (IGS ERP), navigation messages (RINEX).

References
----------
* Hilla (2016): SP3-d
* Ray and Gurtner (2006): RINEX clock files, version 3.00
* Schaer (2018): SINEX-BIAS 1.00
* Romero (2020): RINEX 3.05, navigation files
* Kouba and Mireault (1998): format of the Earth rotation files, version 2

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
