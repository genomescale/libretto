"""Mutational signature matching, refitting and calibration."""
from importlib.metadata import version

from intermezzo import Matrix, Record, fingerprint, provenance as _provenance, read_matrix
from intermezzo.storage import ResultStore

__version__ = version(__name__)


def provenance() -> dict:
    return _provenance(__name__, __version__)


from .fitting import fit, match, build_panel, expand_panel, refit, UnavailableError, NoPanelError, BootstrapError
from .calibration import calibrate, calibrate_cohort, combine_passes, DEFAULT_GRID

from . import _bundle, tables

_results = ResultStore(__name__, _bundle, tables.summaries)
save = _results.save
load = _results.load
load_diagnostics = _results.load_diagnostics

__all__ = ["Matrix", "Record", "fit", "match", "build_panel", "expand_panel", "refit", "UnavailableError",
           "NoPanelError", "BootstrapError", "calibrate", "calibrate_cohort", "combine_passes",
           "DEFAULT_GRID", "fingerprint", "provenance",
           "load", "load_diagnostics", "read_matrix", "save"]
