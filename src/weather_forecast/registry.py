"""Generic plugin registry: decorator registration + entry-point discovery.

The plug-and-play backbone of the framework. Built-in components register via
``@REGISTRY.register("name")`` decorators at import time; third-party packages
expose plugins through the ``weather_forecast.plugins`` entry-point group —
each entry point resolves to a module that performs its own registrations on
import, so external components need zero changes to this repo.
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import metadata
from typing import Generic, TypeVar

T = TypeVar("T")

ENTRY_POINT_GROUP = "weather_forecast.plugins"


class UnknownPluginError(KeyError):
    """Raised when a plugin name is not found in a registry."""

    def __init__(self, kind: str, name: str, available: list[str]):
        self.kind = kind
        self.name = name
        self.available = available
        options = ", ".join(sorted(available)) or "<none registered>"
        super().__init__(f"Unknown {kind} {name!r}. Available: {options}")


class Registry(Generic[T]):
    """A named collection of plugin classes with lazy entry-point discovery."""

    def __init__(self, kind: str, entry_point_group: str = ENTRY_POINT_GROUP):
        self.kind = kind
        self.entry_point_group = entry_point_group
        self._items: dict[str, type[T]] = {}
        self._entry_points_loaded = False

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        """Class decorator: ``@MODELS.register("persistence")``."""

        def decorator(cls: type[T]) -> type[T]:
            if name in self._items and self._items[name] is not cls:
                raise ValueError(
                    f"{self.kind} {name!r} already registered to {self._items[name]!r}"
                )
            self._items[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type[T]:
        self._ensure_loaded()
        try:
            return self._items[name]
        except KeyError:
            raise UnknownPluginError(self.kind, name, self.available()) from None

    def create(self, name: str, /, **kwargs) -> T:
        return self.get(name)(**kwargs)

    def available(self) -> list[str]:
        self._ensure_loaded()
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        self._ensure_loaded()
        return name in self._items

    def _ensure_loaded(self) -> None:
        """Load built-ins and scan entry points once, on first lookup."""
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        # Built-ins first, so their registrations exist before any lookup.
        import weather_forecast

        weather_forecast.load_builtin_plugins()
        for ep in metadata.entry_points(group=self.entry_point_group):
            try:
                ep.load()  # importing the module runs its register() decorators
            except Exception as exc:  # a broken third-party plugin must not brick us
                import warnings

                warnings.warn(
                    f"Failed to load plugin entry point {ep.name!r}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )


DATA_SOURCES: Registry = Registry("data source")
MODELS: Registry = Registry("model")
METRICS: Registry = Registry("metric")
