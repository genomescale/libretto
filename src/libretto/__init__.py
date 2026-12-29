"""De novo discovery, sparse catalog matching and mutational signature refitting."""
from functools import cache
from importlib.metadata import version
import platform

from .data import Matrix, Record, fingerprint
from .storage import load, load_diagnostics, read_matrix, save


@cache
def _versions():
    libraries = ("numpy", "scipy", "numba", "llvmlite", "threadpoolctl")
    return version(__name__), tuple((name, version(name)) for name in libraries)


def provenance() -> dict:
    """Describe Libretto and its numerical dependencies in a fresh mapping."""
    package_version, libraries = _versions()
    return dict(package=__name__, version=package_version, python=platform.python_version(),
                build=platform.platform(), libraries=dict(libraries),
                arithmetic="binary64")


from .settings import defaults, validate_settings
from .catalog import match, reconstruct, refit
from .discovery import analyze, fit
from .selection import assignment
from .screening import screen
from .verification import verify, verify_analysis

__all__ = ["Matrix", "Record", "defaults", "validate_settings", "fit", "analyze",
           "match", "refit", "reconstruct", "assignment", "screen", "verify", "verify_analysis",
           "fingerprint", "provenance", "load", "load_diagnostics", "read_matrix", "save"]
