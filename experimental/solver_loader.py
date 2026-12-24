"""Load SPriBHoS definitions without triggering its module-level run.

The upstream file remains byte-for-byte unchanged. Only definitions and
configuration before the original launch statement are executed. This does
NOT add restart support.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional


LAUNCH_MARKER = "search(2./3.)"


def load_solver_definitions(source_path: Optional[str | Path] = None, *, n_cheb: Optional[int] = None, dt0: Optional[float] = None):
    """Return a namespace containing upstream definitions, without running it."""
    here = Path(__file__).resolve()
    upstream_dir = here.parent.parent / "upstream"
    path = Path(source_path) if source_path is not None else upstream_dir / "SPriBHoS_excision.py"
    source = path.read_text(encoding="utf-8")

    if source.count(LAUNCH_MARKER) != 1:
        raise ValueError("Expected exactly one upstream simulation launch marker")
    definitions = source.split(LAUNCH_MARKER, 1)[0]
    source_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if n_cheb is not None:
        if not isinstance(n_cheb, int) or n_cheb < 16:
            raise ValueError("n_cheb must be an integer >= 16")
        pattern = r"(?m)^N_cheb\s*=\s*1000\s*#Number of chebyshev points used$"
        definitions, count = re.subn(pattern, f"N_cheb = {n_cheb}  # experimental resolution override", definitions)
        if count != 1:
            raise ValueError("Could not apply unique N_cheb resolution override")

    if dt0 is not None:
        if not isinstance(dt0, (int, float)) or not 0 < float(dt0) < 1:
            raise ValueError("dt0 must be a positive number smaller than 1")
        pattern = r"(?m)^dt0\s*=\s*10\*\*\(-3\.\)#initial time-step$"
        definitions, count = re.subn(pattern, f"dt0 = {float(dt0)!r}  # experimental time-step override", definitions)
        if count != 1:
            raise ValueError("Could not apply unique dt0 override")

    upstream_path = str(path.resolve().parent)
    if upstream_path not in sys.path:
        sys.path.insert(0, upstream_path)

    namespace = {
        "__name__": "spribhos_excision_definitions",
        "__file__": str(path.resolve()),
    }
    exec(compile(definitions, str(path), "exec"), namespace)
    namespace["__source_sha256__"] = source_sha256
    namespace["__source_path__"] = str(path.resolve())
    namespace["__runtime_n_cheb__"] = namespace["N_cheb"]
    return SimpleNamespace(**namespace)
