"""De novo discovery, sparse catalog matching and mutational signature refitting."""
from functools import cache
from importlib.metadata import version
import platform

from .data import Matrix, Record, fingerprint
from .numerics import SOLVER
from .storage import load, load_diagnostics, read_matrix, save

__version__ = version(__name__)


@cache
def _library_versions():
    return tuple((name, version(name))
                 for name in ("numpy", "scipy", "numba", "llvmlite", "threadpoolctl"))


def provenance() -> dict:
    """Describe Libretto and its numerical dependencies in a fresh mapping."""
    return dict(package=__name__, version=__version__, python=platform.python_version(),
                build=platform.platform(), libraries=dict(_library_versions()),
                solver=SOLVER, arithmetic="binary64")


from .settings import GapMetric, defaults, validate_settings
from .catalog import match, reconstruct, refit
from .discovery import discover, discover_cohort, fit
from .selection import assignment
from .screening import screen
from .verification import verify, verify_cohort

__all__ = ["Matrix", "Record", "GapMetric", "defaults", "validate_settings", "fit", "discover",
           "discover_cohort", "match", "refit", "reconstruct", "assignment", "screen", "verify", "verify_cohort",
           "fingerprint", "provenance", "load", "load_diagnostics", "read_matrix", "save"]
