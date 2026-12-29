"""Noise of real receivers against the formulas of the tracking loops.

    python validation/zero_baseline.py            # downloads one day of two stations (BKG)

WTZS (Septentrio PolaRx5TR) and WTZ2 (Leica GR50) in Wettzell are connected to one antenna.  In the difference between them everything outside the
receivers cancels: satellites, atmosphere, multipath.  The change of this difference from one epoch to the next, 30 seconds later, less the median of
all satellites (receiver clocks), divided by the square root of two, is the noise of both receivers together.  It is compared with the formulas of
``receiver/tracking.py`` for the signal strengths that the two receivers report, and with the settings of the effect ``tracking-noise``.

The formulas give the right dependence on the signal strength, but real receivers follow every signal with other settings, which are not known.  For
every signal a factor at 45 dB-Hz and a slope are therefore adjusted, ``noise = factor * formula(45) * 10^(-slope (C/N0 - 45) / 20)``; a slope of one
is the formula.  They are the source of the table in ``signals/catalog.py``.  The second half of the output compares the effect with these numbers to
the measurement on another day.
"""

import numpy as np
from pygnsslab import io
from pygnsslab.download import Downloader
from pygnsslab.gnss import wavelength

from pygnsssim.receiver.tracking import TrackingNoise

SIGNALS = {"G": ("1C", "2W", "5Q"), "E": ("1C", "5Q", "7Q", "8Q"), "C": ("2I", "6I", "1P", "5P")}


def measured(day: str = "2026-10-12") -> list[tuple]:
    """(signal, C/N0 of both receivers, noise of code [m] and phase [m], number) in bins of 4 dB."""
    loader = Downloader()
    a, b = (io.read_rinex_obs(loader.obs(s, day)) for s in ("WTZS00DEU", "WTZ200DEU"))
    row = {t: i for i, t in enumerate(a.epochs)}
    ia = np.array([row.get(t, -1) for t in b.epochs])
    ib = np.flatnonzero(ia >= 0)
    ia = ia[ib]
    out = []
    for s, signals in SIGNALS.items():
        first, second = [str(x) for x in a.systems[s].sats], [str(x) for x in b.systems[s].sats]
        both = [x for x in first if x in second]
        ca, cb = [first.index(x) for x in both], [second.index(x) for x in both]
        for signal in signals:
            values = []
            for kind, limit in (("C", 5.0), ("L", 0.05)):
                d = a.grid(s, kind + signal)[ia][:, ca] - b.grid(s, kind + signal)[ib][:, cb]
                d = np.diff(d * (wavelength(s, signal[0]) if kind == "L" else 1.0), axis=0)
                d = d - np.nanmedian(d, axis=1)[:, None]
                d[np.abs(d) > limit] = np.nan
                values.append(d / np.sqrt(2.0))
            sa, sb = a.grid(s, "S" + signal)[ia][1:, ca], b.grid(s, "S" + signal)[ib][1:, cb]
            for low in range(26, 58, 4):
                m = (sa >= low) & (sa < low + 4) & np.isfinite(values[0]) & np.isfinite(values[1]) & np.isfinite(sb)
                if m.sum() > 500:
                    out.append((s, signal, np.median(sa[m]), np.median(sb[m]), *(1.4826 * np.median(np.abs(v[m])) for v in values), int(m.sum())))
    return out


def combined(s, signal, sa, sb, noise: TrackingNoise) -> tuple[float, float]:
    """Noise of code and phase [m] of both receivers together after the effect, with the rounding of the files."""
    wave = wavelength(s, signal[0])
    values = [noise.sigma(s, signal, wave, x) for x in (sa, sb)]
    rounding = np.sqrt(2.0 / 12.0) * np.array([1e-3, wave / 1000.0])
    return tuple(float(np.sqrt(values[0][i] ** 2 + values[1][i] ** 2 + rounding[i] ** 2)) for i in (0, 1))


def fit(data, noise: TrackingNoise) -> dict:
    """Factor and slope of code and phase for every signal."""
    out = {}
    for name in dict.fromkeys((d[0], d[1]) for d in data):
        rows = [d for d in data if d[:2] == name]
        wave = wavelength(name[0], name[1][0])
        base = noise.formula(*name, wave, 45.0)
        line = []
        for i in (0, 1):
            best = None
            for slope in np.arange(0.2, 2.01, 0.05):
                model = np.array([base[i] * np.hypot(*(10 ** (-slope * (x - 45.0) / 20.0) for x in d[2:4])) for d in rows])
                seen = np.array([np.sqrt(max(d[4 + i] ** 2 - (wave / 1000.0) ** 2 / 6.0 * i, 1e-10)) for d in rows])
                shift = np.log(seen / model)
                cost = np.sum((shift - shift.mean()) ** 2)
                if best is None or cost < best[0] - 1e-9:
                    best = cost, np.exp(shift.mean()), slope
            line += [best[1], best[2]]
        out[name] = line
    return out


def main() -> None:
    noise = TrackingNoise()
    table = fit(measured("2026-10-12"), noise)
    print(f"Against the formulas for loops of {noise.pll:g} Hz (phase) and {noise.dll:g} Hz (code), spacing {1e9 * noise.spacing:.0f} ns, "
          f"bandwidth {noise.bandwidth / 1e6:.0f} MHz, 2026-10-12")
    print("signal   code: factor slope   phase: factor slope")
    for (s, signal), v in table.items():
        print(f"{s}{signal}            {v[0]:5.2f}  {v[1]:4.2f}           {v[2]:5.2f}  {v[3]:4.2f}")
    data = measured("2026-10-15")
    print("\nThe effect with its defaults on another day, 2026-10-15")
    print("signal  C/N0 of the receivers    code [cm]: measured  model    phase [mm]: measured  model    number")
    ratios = []
    for d in data:
        code, phase = combined(*d[:4], noise)
        ratios.append((code / d[4], phase / d[5]))
        print(f"{d[0]}{d[1]}      {d[2]:5.1f}  {d[3]:5.1f}               {100 * d[4]:8.1f} {100 * code:8.1f}"
              f"               {1e3 * d[5]:8.2f} {1e3 * phase:7.2f}   {d[6]:6d}")
    for name, r in zip(("code", "phase"), np.log(np.array(ratios)).T, strict=True):
        print(f"{name}: model / measurement, median {np.exp(np.median(r)):.2f}, standard deviation {100 * (np.exp(np.std(r)) - 1):.0f} %")


if __name__ == "__main__":
    main()
