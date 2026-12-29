"""NeQuick G: the three-dimensional electron density model of Galileo.

The model gives the electron density at any point and time from one parameter, the effective ionisation level Az, which Galileo broadcasts as
three coefficients.  Unlike a map with a single layer it knows how the electrons are distributed with the height; the content along a line of
sight follows by integration.  The implementation is written from the official description, section 2.5; equation numbers below refer to it.  The
integration uses Gauss-Legendre points on fixed parts of the line instead of the doubling scheme of the description.

The model needs the coefficients of the ITU-R for foF2 and M(3000)F2 and a grid of the modified dip latitude.  These files are attached to the
official document; :func:`load` downloads it once and reads them.  They are not distributed with this package.

References
----------
* European Union (2016): Ionospheric Correction Algorithm for Galileo Single Frequency Users, issue 1.2

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from pathlib import Path

import numpy as np

URL = "https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf"

#: checksums (SHA-256) of the files that are attached to the document
_FILES = {
    "9e0c994b14a52e227516a3179a2a108c70651b075b99813cc9c0f80f659d7866": "ccir11",
    "0a92025c96b52be8d76423e711a25a4dac86d214cf7a97c8df52534839b1951d": "ccir12",
    "3f5968dcb45f57ee4173e27afc9628f7f0dfb13e67a895110797ef1dbf0cb89d": "ccir13",
    "fe8dbff8b0692f6475e1cd395320385e35ebf6f9e19b2bea8a4fd43233845388": "ccir14",
    "ea31c03eaf7ff33a165824e7c5ce1d0d05fedaf4699f9965abb41ac9823f8826": "ccir15",
    "b422270403b37e522a43da3b7f196932339e85c89b4c5d88902a8c4a889dd452": "ccir16",
    "8c0042c5c4cb08ea9d423efad233b1f0d6025993d19e220e41daf2f47f60103a": "ccir17",
    "302633e8002accf73af4516fe43a3b44ec6e056fe6c079396d4cd3744d341221": "ccir18",
    "c007d7767e8eb37f6bd09fb3b20bb8616925b34194c9460843ab915589e741d9": "ccir19",
    "9c91161c584e8451320175f8b3596b84d952753746173fe1a049146b476f9699": "ccir20",
    "824b5bfdd3cee884e3bee8cf1e6cde37454c230d00fc880227e68868b1bd261d": "ccir21",
    "8c55602384d59282fccf9c2234aeea32d32960360f8b6b07840fb02afdb28c18": "ccir22",
    "9dd96a1a6a39d8305dc3e9dabf3fbd0e00ca4d9021ffcf4e7741da80abf2d84f": "modip",
}
_RADIUS = 6371.2                                                                 # km, table 2
_DEGREE = np.pi / 180.0
_CHI0 = 86.23292796211615                                                       # zenith angle of the Sun between day and night, table 2


class NeQuickG:
    """Electron density and electron content.

    Parameters
    ----------
    ccir : month (1 to 12) -> 2858 coefficients of the ITU-R
    modip : (39, 39) modified dip latitude [deg], 5 degrees in latitude, 10 degrees in longitude, with a margin of one row and column
    """

    def __init__(self, ccir: dict[int, np.ndarray], modip: np.ndarray):
        self._f2 = {m: v[:1976].reshape(2, 76, 13) for m, v in ccir.items()}
        self._m3 = {m: v[1976:].reshape(2, 49, 9) for m, v in ccir.items()}
        self._modip = np.asarray(modip, dtype=float).reshape(39, 39)

    # ---- auxiliary parameters -------------------------------------------
    def modip(self, lat, lon) -> np.ndarray:
        """Modified dip latitude [deg] at geographic coordinates [deg], equations 5 to 16."""
        lat, lon = np.broadcast_arrays(np.asarray(lat, dtype=float), np.asarray(lon, dtype=float))
        a = (np.clip(lat, -90.0, 90.0) + 90.0) / 5.0 + 1.0
        b = np.mod(lon + 180.0, 360.0) / 10.0 + 1.0
        i, j = np.minimum(a.astype(int), 36), np.minimum(b.astype(int), 36)
        rows = [_third_order(*(self._modip[i + k, j + m] for k in (-1, 0, 1, 2)), a - i) for m in (-1, 0, 1, 2)]
        out = _third_order(*rows, b - j)
        return np.where(lat >= 90.0, 90.0, np.where(lat <= -90.0, -90.0, out))

    def ionisation(self, coefficients, lat, lon) -> np.ndarray:
        """Effective ionisation level of a receiver from the broadcast coefficients, equations 17 and 18, section 3.3."""
        a0, a1, a2 = (float(v) for v in coefficients)
        mu = self.modip(lat, lon)
        if a0 == a1 == a2 == 0.0:
            return np.full(np.shape(mu), 63.7)
        return np.clip(a0 + a1 * mu + a2 * mu**2, 0.0, 400.0)

    def _profile(self, month: int, ut, az, lat, lon) -> tuple:
        """Parameters of the layers above the points (n,), sections 2.5.4 and 2.5.5."""
        azr = np.sqrt(167273.0 + (az - 63.7) * 1123.6) - 408.99                                          # effective sunspot number
        # position of the Sun
        t = 30.5 * month - 15.0 + (18.0 - ut) / 24.0
        am = (0.9856 * t - 3.289) * _DEGREE
        al = am + (1.916 * np.sin(am) + 0.020 * np.sin(2.0 * am) + 282.634) * _DEGREE
        sin_d = 0.39782 * np.sin(al)
        cos_d = np.sqrt(1.0 - sin_d**2)
        lt = ut + lon / 15.0
        cos_chi = np.sin(lat * _DEGREE) * sin_d + np.cos(lat * _DEGREE) * cos_d * np.cos(np.pi / 12.0 * (12.0 - lt))
        chi = np.degrees(np.arctan2(np.sqrt(np.maximum(1.0 - cos_chi**2, 0.0)), cos_chi))
        chi = _join(90.0 - 0.24 * _exp(20.0 - 0.2 * chi), chi, 12.0, chi - _CHI0)
        # E layer
        season = {1: -1, 2: -1, 11: -1, 12: -1, 3: 0, 4: 0, 9: 0, 10: 0}.get(month, 1)
        ee = np.exp(0.3 * lat)
        seasonal = season * (ee - 1.0) / (ee + 1.0)
        fo_e = np.sqrt((1.112 - 0.019 * seasonal) ** 2 * np.sqrt(az) * np.cos(chi * _DEGREE) ** 0.6 + 0.49)
        nm_e = 0.124 * fo_e**2
        # F2 layer: development of the ITU-R in the modified dip latitude and the geographic coordinates
        w = (azr / 100.0)[:, None]
        f2 = self._f2[month]
        m3 = self._m3[month]
        time = (15.0 * ut - 180.0) * _DEGREE
        sf = np.stack([np.ones_like(time)] + [g(k * time) for k in range(1, 7) for g in (np.sin, np.cos)], axis=1)              # (n, 13)
        c2 = sf @ f2[0].T * (1.0 - w) + sf @ f2[1].T * w                                                                         # (n, 76)
        c3 = sf[:, :9] @ m3[0].T * (1.0 - w) + sf[:, :9] @ m3[1].T * w                                                           # (n, 49)
        mu = np.sin(self.modip(lat, lon) * _DEGREE)
        fo_f2 = _legendre(c2, (12, 12, 9, 5, 2, 1, 1, 1, 1), mu, lat, lon)
        m = _legendre(c3, (7, 8, 6, 3, 2, 1, 1), mu, lat, lon)
        nm_f2 = 0.124 * fo_f2**2
        # F1 layer, section F.2.9
        fo_f1 = _join(1.4 * fo_e, 0.0, 1000.0, fo_e - 2.0)
        fo_f1 = _join(0.0, fo_f1, 1000.0, fo_e - fo_f1)
        fo_f1 = _join(fo_f1, 0.85 * fo_f1, 60.0, 0.85 * fo_f2 - fo_f1)
        fo_f1 = np.where(fo_f1 < 1e-6, 0.0, fo_f1)
        nm_f1 = np.where((fo_f1 <= 0.0) & (fo_e > 2.0), 0.124 * (fo_e + 0.5) ** 2, 0.124 * fo_f1**2)
        # heights and thicknesses
        ratio = fo_f2 / fo_e
        rho = _join(ratio, 1.75, 20.0, ratio - 1.75)
        dm = 0.253 / (rho - 1.215) - 0.012
        hm_f2 = 1490.0 * m * np.sqrt((0.0196 * m**2 + 1.0) / (1.2967 * m**2 - 1.0)) / (m + dm) - 176.0
        hm_e = 120.0
        hm_f1 = 0.5 * (hm_f2 + hm_e)
        b2 = 0.385 * nm_f2 / (0.01 * np.exp(-3.467 + 0.857 * np.log(fo_f2**2) + 2.02 * np.log(m)))
        b1_top, b1_bottom = 0.3 * (hm_f2 - hm_f1), 0.5 * (hm_f1 - hm_e)
        be_top, be_bottom = np.maximum(b1_bottom, 7.0), 5.0
        # amplitudes
        a1 = 4.0 * nm_f2
        a2 = np.zeros_like(a1)
        a3 = 4.0 * nm_e
        for _ in range(5):
            a2 = 4.0 * (nm_f1 - _epstein(a1, hm_f2, b2, hm_f1) - _epstein(a3, hm_e, be_top, hm_f1))
            a2 = _join(a2, 0.8 * nm_f1, 1.0, a2 - 0.8 * nm_f1)
            a3 = 4.0 * (nm_e - _epstein(a2, hm_f1, b1_bottom, hm_e) - _epstein(a1, hm_f2, b2, hm_e))
        no_f1 = fo_f1 < 0.5
        a2 = np.where(no_f1, 0.0, a2)
        a3 = np.where(no_f1, 4.0 * (nm_e - _epstein(a1, hm_f2, b2, hm_e)), a3)
        a3 = _join(a3, 0.05, 60.0, a3 - 0.005)                                       # in both cases, section F.2.9: never negative
        # upper side
        ka = 6.705 - 0.014 * azr - 0.008 * hm_f2 if 4 <= month <= 9 else -7.77 + 0.097 * (hm_f2 / b2) ** 2 + 0.153 * nm_f2
        kb = _join(ka, 2.0, 1.0, ka - 2.0)
        k = _join(8.0, kb, 1.0, kb - 8.0)
        ha = k * b2
        x = (ha - 150.0) / 100.0
        h0 = ha / ((0.041163 * x - 0.183981) * x + 1.424472)
        return nm_f2, hm_f2, hm_f1, b2, b1_top, b1_bottom, be_top, be_bottom, a1, a2, a3, h0

    def density(self, month: int, ut, az, lat, lon, height) -> np.ndarray:
        """Electron density [1/m^3] at points (n,): UT [h], latitude, longitude [deg], height [km]; sections 2.5.6.1 and 2.5.6.2."""
        ut, az, lat, lon, h = (np.asarray(v, dtype=float).ravel() for v in np.broadcast_arrays(ut, az, lat, lon, height))
        nm, hm2, hm1, b2, b1t, b1b, bet, beb, a1, a2, a3, h0 = self._profile(month, ut, az, lat, lon)
        # above the maximum
        dh = np.maximum(h - hm2, 0.0)
        z = dh / (h0 * (1.0 + 100.0 * 0.125 * dh / (100.0 * h0 + 0.125 * dh)))
        ea = _exp(z)
        above = np.where(ea > 1e11, 4.0 * nm / ea, 4.0 * nm * ea / (1.0 + ea) ** 2)
        # below
        y = np.maximum(h, 100.0)
        fade = np.exp(10.0 / (1.0 + np.abs(y - hm2)))
        thickness = b2, np.where(y > hm1, b1t, b1b), np.where(y > 120.0, bet, beb)
        arguments = (y - hm2) / thickness[0], (y - hm1) / thickness[1] * fade, (y - 120.0) / thickness[2] * fade
        s, ds = [], []
        for a, amplitude, b in zip(arguments, (a1, a2, a3), thickness, strict=True):
            near = np.abs(a) <= 25.0
            e = np.exp(np.clip(a, -25.0, 25.0))
            s.append(np.where(near, amplitude * e / (1.0 + e) ** 2, 0.0))
            ds.append(np.where(near, (1.0 - e) / (1.0 + e) / b, 0.0))
        total = s[0] + s[1] + s[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            bc = 1.0 - 10.0 * np.where(total > 0.0, (s[0] * ds[0] + s[1] * ds[1] + s[2] * ds[2]) / total, 0.0)
        low = (h - 100.0) / 10.0
        below = np.where(h >= 100.0, total, total * _exp(1.0 - bc * low - _exp(-low)))
        return 1e11 * np.where(h > hm2, above, below)

    # ---- content along the line of sight ----------------------------------
    def stec(self, month: int, ut, az, receiver, satellite) -> np.ndarray:
        """Slant electron content [TECU] between points given by latitude, longitude [deg] and height [m], arrays (n, 3).

        As in the description, geodetic coordinates are taken as spherical ones on a sphere of 6371.2 km.  All points must be of the same
        month; ``ut`` [h] and ``az`` have one value per line.
        """
        receiver, satellite = np.atleast_2d(receiver).astype(float), np.atleast_2d(satellite).astype(float)
        ut, az = (np.broadcast_to(np.asarray(v, dtype=float), (len(receiver),)) for v in (ut, az))
        out = np.empty(len(receiver))
        for k in range(0, len(receiver), 1000):
            s = slice(k, k + 1000)
            out[s] = self._stec(month, ut[s], az[s], receiver[s], satellite[s])
        return out

    def _stec(self, month, ut, az, receiver, satellite) -> np.ndarray:
        p, q = _cartesian(receiver), _cartesian(satellite)
        length = np.linalg.norm(q - p, axis=1)
        u = (q - p) / length[:, None]
        along = np.sum(p * u, axis=1)
        square = np.sum(p * p, axis=1) - along**2                                              # squared distance of the line from the centre

        def reach(height):
            """Distance along the line at which this height [km] is reached."""
            return np.sqrt(np.maximum((_RADIUS + height) ** 2 - square, 0.0)) - along

        limits = [np.zeros_like(length)] + [np.clip(reach(h), 0.0, length) for h in _HEIGHTS] + [length]
        total = np.zeros_like(length)
        for a, b, (x, w) in zip(limits[:-1], limits[1:], _POINTS, strict=True):
            half = 0.5 * (b - a)
            if not half.any():
                continue
            s = (a + half)[:, None] + half[:, None] * x                                        # (n, points)
            point = p[:, None, :] + s[:, :, None] * u[:, None, :]
            r = np.linalg.norm(point, axis=2)
            lat, lon = np.degrees(np.arcsin(point[:, :, 2] / r)), np.degrees(np.arctan2(point[:, :, 1], point[:, :, 0]))
            n = self.density(month, ut[:, None], az[:, None], lat, lon, r - _RADIUS).reshape(r.shape)
            total += half * (n @ w)
        return total * 1e3 / 1e16


#: heights [km] that separate the parts of the integration, and the Gauss-Legendre points and weights in each part
_HEIGHTS = (100.0, 150.0, 300.0, 600.0, 1000.0, 2000.0, 6000.0)
_POINTS = [np.polynomial.legendre.leggauss(n) for n in (4, 8, 12, 12, 8, 8, 6, 6)]


def _exp(x) -> np.ndarray:
    """Clipped exponential, section F.2.12.2."""
    return np.exp(np.clip(x, -80.0, 80.0))


def _join(f1, f2, alpha, x) -> np.ndarray:
    """Smooth transition from ``f2`` (x < 0) to ``f1`` (x > 0), section F.2.12.1."""
    e = _exp(alpha * x)
    return (f1 * e + f2) / (e + 1.0)


def _epstein(x, y, z, w) -> np.ndarray:
    """Epstein function, section 2.5.1: peak amplitude ``x`` / 4 at the height ``y`` with the thickness ``z``, at the height ``w``."""
    e = _exp((w - y) / z)
    return x * e / (1.0 + e) ** 2


def _third_order(z1, z2, z3, z4, x) -> np.ndarray:
    """Interpolation between ``z2`` (x = 0) and ``z3`` (x = 1), section 2.5.7.1."""
    d = 2.0 * x - 1.0
    g1, g2, g3, g4 = z3 + z2, z3 - z2, z4 + z1, (z4 - z1) / 3.0
    return np.where(np.abs(2.0 * x) < 1e-10, z2, ((9.0 * g1 - g3) + (9.0 * g2 - g4) * d + (g3 - g1) * d**2 + (g4 - g2) * d**3) / 16.0)


def _legendre(c, grades, mu, lat, lon) -> np.ndarray:
    """Sum of the development of foF2 or M(3000)F2, equations 52 to 78.  ``mu``: sine of the modified dip latitude."""
    m = mu[:, None] ** np.arange(max(grades))                                                        # (n, 12)
    out = np.sum(c[:, : grades[0]] * m[:, : grades[0]], axis=1)
    k = grades[0]
    cos_lat, lon = np.cos(lat * _DEGREE), lon * _DEGREE
    for n, q in enumerate(grades[1:], start=1):
        even, odd = c[:, k: k + 2 * q: 2], c[:, k + 1: k + 2 * q: 2]
        out += np.sum((even * np.cos(n * lon)[:, None] + odd * np.sin(n * lon)[:, None]) * m[:, :q], axis=1) * cos_lat**n
        k += 2 * q
    return out


def _cartesian(point) -> np.ndarray:
    lat, lon, r = point[:, 0] * _DEGREE, point[:, 1] * _DEGREE, _RADIUS + point[:, 2] / 1e3
    return np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)], axis=1)


# ---------------------------------------------------------------------------
# data files
# ---------------------------------------------------------------------------
def attachments(document: Path) -> dict[str, np.ndarray]:
    """The numbers of the 13 files that are attached to the official PDF document; every file is checked with its checksum."""
    raw = Path(document).read_bytes()
    out = {}
    for start in re.finditer(rb"stream\r?\n", raw):
        try:
            text = zlib.decompressobj().decompress(raw[start.end(): start.end() + 200_000])
        except zlib.error:
            continue
        name = _FILES.get(hashlib.sha256(text).hexdigest())
        if name:
            out[name] = np.array(text.split(), dtype=float)
    missing = sorted(set(_FILES.values()) - set(out))
    if missing:
        raise ValueError(f"{document}: {', '.join(missing)} not found; is this issue 1.2 of the document?")
    return out


def load(downloader=None, document=None) -> NeQuickG:
    """The model with the official files, from ``document`` or downloaded."""
    if document is None:
        if downloader is None:
            from pygnsslab.download import Downloader

            downloader = Downloader()
        document = downloader.fetch(URL, "nequick")
    data = attachments(document)
    return NeQuickG({m: data[f"ccir{m + 10}"] for m in range(1, 13)}, data["modip"])
