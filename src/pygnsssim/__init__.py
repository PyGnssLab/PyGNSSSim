"""PyGNSSSim: simulation of GNSS observations and of the products that belong to them.

Every effect on the signal is computed and stored apart, see ``docs/models.md`` for the model and the source
behind each of them, and ``docs/conventions.md`` for the signs.
"""

__version__ = "0.14.0"

from .engine import Simulation, simulate
from .scenario.config import Receiver, Scenario, Space
from .world import World

__all__ = ["Receiver", "Scenario", "Simulation", "Space", "World", "__version__", "simulate"]
