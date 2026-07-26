"""Optional-dependency guards.

The core install carries only numpy/pandas/xarray. Anything needing torch or
lightgbm goes through these helpers so the failure mode is a clear message
pointing at the right install extra, not a bare ImportError deep in a stack.
"""

from __future__ import annotations

from functools import cache


class MissingDependencyError(ImportError):
    def __init__(self, package: str, extra: str):
        super().__init__(
            f"{package!r} is required for this feature. "
            f'Install it with: pip install "weather-forecast[{extra}]"'
        )


@cache
def has_module(name: str) -> bool:
    from importlib.util import find_spec

    return find_spec(name) is not None


def has_torch() -> bool:
    return has_module("torch")


def has_lightgbm() -> bool:
    return has_module("lightgbm")


def require(package: str, extra: str) -> None:
    """Raise a helpful error unless ``package`` is importable."""
    if not has_module(package):
        raise MissingDependencyError(package, extra)
