"""One page that shows a simulation step by step, from the satellites to the file and to what a user finds in it."""

from __future__ import annotations

import base64
import html
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pygnsslab.io import write_rinex_obs

from .. import __version__
from . import stages, surroundings
from .style import length, name_of
from .words import WORDS, sentence

#: effects that change the strength or the reception and add nothing to the distance
_SILENT = ("channels", "cycle-slips", "data-gaps", "horizon", "interference", "land-mobile", "scintillation", "signal-strength")

_STYLE = """
:root { color-scheme: light; --ink: #191919; --soft: #5f5f5f; --line: #e4e4e4; --plane: #f7f7f6; --accent: #1b64be; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--plane); color: var(--ink); font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 4px; text-wrap: balance; }
h2 { font-size: 22px; margin: 56px 0 4px; padding-top: 20px; border-top: 1px solid var(--line); }
h3 { font-size: 17px; margin: 28px 0 2px; }
p { max-width: 74ch; margin: 6px 0 12px; }
.soft { color: var(--soft); }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, auto)); gap: 16px 24px; margin: 22px 0; padding: 0; }
.facts dt { color: var(--soft); font-size: 13px; }
.facts dd { margin: 0; font-size: 21px; font-weight: 600; }
.stages { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; list-style: none; margin: 14px 0; padding: 0; }
.stages li { background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: 10px 12px; font-size: 14px; }
.stages b { display: block; margin-bottom: 4px; }
.stages span { display: block; color: var(--soft); overflow-wrap: anywhere; }
figure { margin: 10px 0 0; background: #fff; border: 1px solid var(--line); border-radius: 6px; padding: 14px; }
figure img { display: block; max-width: 100%; height: auto; margin: 0 auto; }
.wide { overflow-x: auto; background: #fff; border: 1px solid var(--line); border-radius: 6px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--soft); font-weight: 600; }
td.n, th.n { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
tr.sum td { font-weight: 600; border-top: 2px solid var(--ink); border-bottom: 0; }
pre { margin: 0; padding: 14px; font: 12.5px/1.5 ui-monospace, Consolas, monospace; }
mark { background: #fdecb8; color: inherit; }
nav { display: flex; flex-wrap: wrap; gap: 4px 16px; }
nav a { color: var(--accent); }
@media print { figure, .stages li, .wide { break-inside: avoid; } body { background: #fff; } }
"""


@dataclass
class Step:
    """A picture with its explanation, or a piece of the page without one."""

    title: str
    text: str
    #: name of the file, and the figure
    name: str = ""
    figure: object = None
    #: further content of the page
    body: str = ""


def _attempt(title: str, text: str, name: str, draw, *args, **settings) -> Step:
    """A picture, or the reason why there is none."""
    try:
        return Step(title, text, name, draw(*args, **settings))
    except ValueError as e:
        return Step(title, f"No picture: {e}.")


def excerpt(data, account: dict, satellites: int = 6) -> tuple[str, str]:
    """The lines of the RINEX file with the observation of an :func:`~pygnsssim.pictures.stages.account`: some lines of its header, and its epoch, as HTML."""
    obs = data.observations
    n = int(np.searchsorted(obs.epochs, account["epoch"]))
    with tempfile.TemporaryDirectory() as folder:
        path = write_rinex_obs(obs.select(start=obs.epochs[n], end=obs.epochs[n]), Path(folder) / "one.rnx", 3.05, f"pygnsssim {__version__}", "PyGNSSLab")
        lines = Path(path).read_text(encoding="ascii").splitlines()
    end = next(i for i, line in enumerate(lines) if line[60:].strip() == "END OF HEADER")
    wanted = ("RINEX VERSION / TYPE", "COMMENT", "MARKER NAME", "APPROX POSITION XYZ", "SYS / # / OBS TYPES", "TIME OF FIRST OBS", "END OF HEADER")
    head = [line for line in lines[: end + 1] if line[60:].strip() in wanted]
    body, sat = lines[end + 1 :], account["satellite"]
    at = next(i for i, line in enumerate(body) if line.startswith(sat))
    first = max(1, min(at - satellites // 2, len(body) - satellites))
    out = [html.escape(body[0])] + (["..."] if first > 1 else [])
    for line in body[first : first + satellites]:
        out.append(f"<mark>{html.escape(line)}</mark>" if line.startswith(sat) else html.escape(line))
    return "\n".join(html.escape(v) for v in head), "\n".join(out + (["..."] if first + satellites < len(body) else []))


def _table(account: dict) -> str:
    """The account of one observation as a table."""
    rows, before = [], None
    for stage, name, code, phase in account["steps"]:
        rows.append(
            f"<tr><td class='soft'>{stages.WHERE[stage] if stage != before else ''}</td><td>{name}</td><td class='soft'>{html.escape(sentence(name))}</td>"
            f"<td class='n'>{code:,.4f}</td><td class='n'>{phase:,.4f}</td></tr>"
        )
        before = stage
    waves = account["ambiguity"] * account["wavelength"]
    rows.append(
        f"<tr><td class='soft'></td><td>ambiguity</td><td class='soft'>{account['ambiguity']:,.0f} whole waves of {100 * account['wavelength']:.2f} cm, "
        f"which the receiver cannot know.</td><td class='n'></td><td class='n'>{waves:,.4f}</td></tr>"
    )
    signal = account["signal"]
    rows.append(
        f"<tr class='sum'><td></td><td>sum</td><td>In the file: C{signal} {account['code']:.3f} m, L{signal} {account['phase']:.3f} cycles</td>"
        f"<td class='n'>{account['code']:,.4f}</td><td class='n'>{account['phase'] * account['wavelength']:,.4f}</td></tr>"
    )
    return (
        "<div class='wide'><table><thead><tr><th>where</th><th>step</th><th>what it is</th><th class='n'>code [m]</th><th class='n'>phase [m]</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    ).replace(">-", ">\N{MINUS SIGN}")


def _position(simulation, receiver: str) -> Step:
    title, text = (
        "How far is a position from the truth?",
        (
            "Point positioning with the code alone, computed by pygnsslab from the simulated observations as a user would do it, "
            "less the true position. Better methods (phases, base stations, precise products) are in the command <code>close</code>."
        ),
    )
    from ..analysis.closure import close_spp

    try:
        return Step(title, text, "position", stages.errors(close_spp(simulation, receiver)))
    except (ValueError, RuntimeError) as e:
        return Step(title, f"No position was computed: {html.escape(str(e))}.")


def chapters(simulation, receiver: str | None = None, satellite: str | None = None, column: int = 0, whole: tuple | None = None) -> list[tuple[str, str, list[Step]]]:
    """(title, introduction, steps) of the page for one receiver."""
    data = simulation[receiver] if receiver else simulation.first
    receiver, truth, k = data.config.name, data.truth, data.truth.links
    satellite = satellite or stages.best_satellite(truth, column)
    signal = k.signals[satellite[0]][column]
    account = stages.account(data, satellite, column)
    options = simulation.scenario.effect_options(data.config)
    out = []

    # ---- satellites
    steps = []
    if len(simulation.receivers) > 1 or np.ptp(k.receiver_xyz, axis=0).max() > 1.0:
        if data.config.orbit is None:
            steps.append(Step("Where are the receivers?", "Places and ways in metres east and north of the first receiver.", "places", stages.places(simulation)))
    steps += [
        Step("Which way do the satellites take over the sky?", "The centre is the zenith, the outer circle the horizon.", "sky", stages.sky(data, column)),
        Step(
            "When is every satellite received?",
            "Few satellites, or satellites on one side of the sky only, make the PDOP large and the position weak.",
            "visibility",
            stages.visibility(data, column),
        ),
    ]
    out.append(
        ("Satellites and receiver", "First the simulation computes where every satellite is when it sends, and where the antenna is when the signal arrives.", steps)
    )

    # ---- surroundings
    steps = []
    land = surroundings.landscape_of(simulation, receiver)
    seen = k.notes.get("reflector-height")
    reflecting = seen is not None and np.isfinite(seen).any()
    if land is not None:
        steps.append(
            Step(
                "What is around the antenna?",
                "The surface in three dimensions in the middle of the simulated time, as the effect <code>landscape</code> uses it for the reflections.",
                "relief",
                surroundings.relief(simulation, receiver),
            )
        )
        steps.append(
            Step(
                "How does a reflected wave arrive?",
                "A cut through the same surface. Besides the direct wave the antenna receives one that comes from the surface. Its way is "
                "longer, by twice the height H times the sine of the elevation on level ground.",
                "section",
                surroundings.section(simulation, receiver),
            )
        )
        if any(np.ptp(v) > 1e-6 for v in _tables(land, simulation, whole)):
            steps.append(
                Step(
                    "What changes with time?",
                    "Everything that changes around the antenna. A retrieval from the simulated files should find these curves again.",
                    "changes",
                    surroundings.changes(simulation, receiver, whole),
                )
            )
    if reflecting:
        steps.append(
            _attempt(
                "From where do the reflections come?",
                "Every ellipse is the place from which a satellite at this elevation is reflected (first Fresnel zone). The lower "
                "the satellite, the farther away. The plan has one for every 10° of direction in which satellites rise or set.",
                "footprints",
                surroundings.footprints,
                simulation,
                receiver,
                column=column,
            )
        )
    if "scene" in options:
        steps.append(
            Step(
                "Which satellites do the buildings hide?",
                "Left the buildings with the rays to the satellites, right the sky as the antenna sees it.",
                "buildings",
                surroundings.street(simulation, receiver),
            )
        )
    if steps:
        out.append(("Surroundings", "Then come the things around the antenna, which reflect and hide the signals.", steps))

    # ---- the way of the signal
    e = account["elevation"]
    when = str(account["epoch"])[:19].replace("T", " ")
    ways = [
        Step(
            f"What does every step add to the signal of {satellite}?",
            f"One pass of {name_of(satellite[0])} {satellite}, signal {signal}. Every panel has its own scale, from "
            "kilometres to millimetres. The ionosphere delays the code and advances the phase; most other steps act on both in the same way.",
            "journey",
            stages.journey(data, satellite, column),
        ),
        Step(
            "Which steps are large, which are small?",
            "The typical size of all steps on one scale, on which every line is ten times the one before.",
            "sizes",
            stages.sizes(data, column),
        ),
        Step(
            "One observation, added up",
            f"{satellite} on {when} GPS time, {e:.0f}° above the horizon. The simulation adds up these numbers, and nothing else, to the "
            "distance that the receiver writes into its file.",
            body=_table(account),
        ),
    ]
    out.append(
        (
            "The way of the signal",
            "Every effect adds its own part to the distance that the receiver measures. The simulation keeps all parts, so they can be looked at one by one.",
            ways,
        )
    )

    # ---- receiver
    out.append(
        (
            "Receiver",
            "The receiver has a clock that is wrong, and it measures weak signals less well than strong ones.",
            [
                Step(
                    "How strong are the signals?",
                    "Line: median, band: the middle 80 % of the values. Low satellites are weaker, and reflections make their strength change.",
                    "strength",
                    stages.strength(data),
                ),
                Step(
                    "Which errors does the receiver make?",
                    f"The error of its clock is the same for all satellites. Here the random errors have an RMS of {_spread(data, column)}. Low satellites are worse.",
                    "receiver",
                    stages.receiver(data, column),
                ),
            ],
        )
    )

    # ---- file
    head, body = excerpt(data, account)
    out.append(
        (
            "Observation file",
            "What a program finds in the RINEX file. It has only the sums; the parts are in the truth file.",
            [
                Step(
                    f"The four observations of {satellite}",
                    "Code, phase, Doppler and strength of one signal during the pass.",
                    "observations",
                    stages.observations(data, satellite, column),
                ),
                Step(
                    "The same observation in the file",
                    f"Some lines of the header, and the epoch {when}. The marked line is {satellite}: its values are the sums of the table above.",
                    body=f"<div class='wide'><pre>{head}\n\n{body}</pre></div>",
                ),
            ],
        )
    )

    # ---- use
    steps = []
    if reflecting:
        steps.append(
            _attempt(
                "From the strength to the height of the surface",
                "Direct and reflected wave interfere: the strength oscillates while the satellite rises or sets. The faster, "
                "the higher the antenna is above the surface. This is what ground-based reflectometry (GNSS-IR) uses.",
                "oscillation",
                surroundings.oscillation,
                data,
            )
        )
        steps.append(
            _attempt(
                "Heights from all satellites",
                "The same for all rising and setting satellites, with a simple method and without corrections, for example for a surface "
                "that moves during the pass. The differences to the true height contain the influence of the antenna and of the receiver. "
                "Points far away belong to satellites with a weak oscillation, or with waves from more than one surface.",
                "heights",
                surroundings.heights,
                data,
            )
        )
    steps.append(_position(simulation, receiver))
    steps.append(
        Step(
            "Which step would harm the position most?",
            "Error of a position from the code if nobody corrected this step. Programs correct most of them with models or with a second frequency.",
            "influence",
            stages.influence(data, column),
        )
    )
    out.append(("What can be found from the file", "At last the simulated data are used like real ones, and the results compared with the truth.", steps))
    return out


def _spread(data, column: int) -> str:
    """RMS of the random errors of code and phase as text."""
    use = ~data.truth.lost[:, column]
    code, phase = (length(float(np.sqrt(np.mean(stages.random_part(data.truth, kind, column)[use] ** 2)))).lstrip("+") for kind in ("code", "phase"))
    return f"{code} in the code and {phase} in the phase"


def _tables(land, simulation, whole) -> list[np.ndarray]:
    scenario = simulation.scenario
    duration = whole[1] if whole else float((scenario.epochs[-1] - scenario.origin).astype("timedelta64[ns]").astype(np.int64)) / 1e9
    return list(land.table(np.linspace(0.0, max(duration, 1.0), 200)).values())


def _overview(simulation, data) -> str:
    """The stages with the effects that act in this scenario."""
    k = data.truth.links
    active = simulation.scenario.effect_options(data.config)
    groups = {s: [] for s in stages.STAGES}
    adding = {n for table in (data.truth.code, data.truth.phase) for n, v in table.items() if np.any(np.nan_to_num(v))}
    for name in [n for n in stages.components(data.truth) if n in adding] + [n for n in active if n not in adding]:
        stage = stages.stage_of(name)
        if name in adding or stage == "site" or name in _SILENT or name not in WORDS:  # others are switched on, but have nothing to do here
            groups["geometry" if stage == "site" else stage].append(name)
    titles = {
        "geometry": "1. Distance",
        "space": "2. At the satellite",
        "propagation": "3. On the way",
        "environment": "4. Around the antenna",
        "antenna": "5. At the antennas",
        "receiver": "6. In the receiver",
    }
    items = "".join(
        f"<li><b>{titles[s]}</b>" + ("".join(f'<span title="{html.escape(sentence(n), quote=True)}">{n}</span>' for n in names) or "<span>nothing</span>") + "</li>"
        for s, names in groups.items()
    )
    got = ~data.truth.lost & np.isfinite(k.frequency)
    hours = float(k.seconds[-1]) / 3600.0
    lasts = f"{hours:.0f} h" if hours > 1.95 else f"{60.0 * hours:.0f} min"
    facts = [
        ("Receiver", data.config.name),
        ("Begin, GPS time", str(k.epochs[0])[:16].replace("T", " ")),
        ("Length", f"{lasts}, every {simulation.scenario.interval:g} s"),
        ("Satellites", f"{np.unique(k.sat_index[got.any(axis=1)]).size}"),
        ("Observations", f"{4 * int(got.sum()):,}"),
    ]
    return (
        "<dl class='facts'>"
        + "".join(f"<div><dt>{a}</dt><dd>{html.escape(b)}</dd></div>" for a, b in facts)
        + f"</dl><h3>The steps of this simulation</h3><ol class='stages'>{items}</ol>"
    )


def show(
    simulation, folder="pictures", receiver: str | None = None, satellite: str | None = None, column: int = 0, whole: tuple | None = None, form: str = "png"
) -> list[Path]:
    """Draw all pictures of a simulation and put them on one page, ``index.html``, in the order in which the observations come about.

    ``receiver``: name, default the first one; ``satellite``: the one that is followed through all steps, default one with a long pass; ``column``: number of its signal;
    ``whole``: start and duration [s] of the campaign of which the simulation is a day; ``form`` of the single pictures: ``"png"``, ``"pdf"`` or ``"svg"``.
    Returns the files; the page contains its pictures and can be sent alone.
    """
    if form not in ("png", "pdf", "svg"):
        raise ValueError(f"pictures: {form!r}; png, pdf or svg")
    data = simulation[receiver] if receiver else simulation.first
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parts, links, files, number = [], [], [], 0
    for n, (title, text, steps) in enumerate(chapters(simulation, receiver, satellite, column, whole), 1):
        links.append(f"<a href='#c{n}'>{title}</a>")
        parts.append(f"<section id='c{n}'><h2>{n}. {title}</h2><p>{text}</p>")
        for step in steps:
            parts.append(f"<h3>{step.title}</h3><p class='soft'>{step.text}</p>{step.body}")
            if step.figure is None:
                continue
            number += 1
            files.append(folder / f"{number:02d}_{step.name}.{form}")
            step.figure.savefig(files[-1])
            image = io.BytesIO()
            step.figure.savefig(image, format="png", dpi=150)
            parts.append(
                f'<figure><img style="width: {step.figure.get_figwidth() * 108:.0f}px" alt="{html.escape(step.title, quote=True)}" '
                f'src="data:image/png;base64,{base64.b64encode(image.getvalue()).decode()}"></figure>'
            )
        parts.append("</section>")
    name = html.escape(simulation.scenario.name)
    page = (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>{name}, step by step</title><style>{_STYLE}</style></head><body><main><h1>{name}, step by step</h1>"
        f"<p class='soft'>Simulated data, not measured. pygnsssim {__version__}</p>"
        f"{_overview(simulation, data)}<nav>{''.join(links)}</nav>{''.join(parts)}</main></body></html>\n"
    )
    path = folder / "index.html"
    path.write_text(page, encoding="utf-8")
    return [path, *files]
