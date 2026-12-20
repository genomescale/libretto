"""Numba invalidates cached kernels when their own source file changes."""
import ast
from pathlib import Path
from symtable import symtable

import libretto


def _jit(decorator):
    if isinstance(decorator, ast.Call):
        decorator = decorator.func
    return ast.unparse(decorator) in {"njit", "jit", "numba.njit", "numba.jit"}


def test_cached_kernels_keep_helpers_and_constants_in_the_same_file():
    # An imported helper or constant can change while an unchanged caller
    # continues loading its previous compiled code, even after a restart.
    for path in Path(libretto.__file__).parent.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        module = symtable(source, str(path), "exec")
        imports = {s.get_name() for s in module.get_symbols() if s.is_imported()}
        for fn in ast.parse(source).body:
            if not isinstance(fn, ast.FunctionDef) or not any(map(_jit, fn.decorator_list)):
                continue
            scope = module.lookup(fn.name).get_namespace()
            external = imports.intersection(scope.get_globals()) - {"np", "math"}
            assert not external, (path.name, fn.name, external)
