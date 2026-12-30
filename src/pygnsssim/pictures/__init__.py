"""Pictures of a simulation: what happens at every step, from the satellites to the file. They need matplotlib.

    import pygnsssim as ps
    from pygnsssim import pictures

    sim = ps.simulate("examples/baseline.toml")
    pictures.show(sim, "pictures")                    # a page with all of them, pictures/index.html
    pictures.journey(sim.first, "G05")                # one of them, a figure of matplotlib

The same from the command line: ``pygnsssim show examples/baseline.toml``.
"""

from . import style  # noqa: F401  (first, because it explains what to do without matplotlib)
from .page import show
from .stages import account, errors, influence, journey, observations, places, receiver, sizes, sky, strength, visibility
from .surroundings import changes, footprints, heights, oscillation, relief, section, street

__all__ = [
    "account",
    "changes",
    "errors",
    "footprints",
    "heights",
    "influence",
    "journey",
    "observations",
    "oscillation",
    "places",
    "receiver",
    "relief",
    "section",
    "show",
    "sizes",
    "sky",
    "street",
    "strength",
    "visibility",
]
