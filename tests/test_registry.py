import pytest

from weather_forecast.registry import Registry, UnknownPluginError


class Base:
    pass


def test_register_and_create():
    reg: Registry[Base] = Registry("widget")
    reg._entry_points_loaded = True  # isolate from built-ins/entry points

    @reg.register("alpha")
    class Alpha(Base):
        def __init__(self, x=1):
            self.x = x

    assert reg.get("alpha") is Alpha
    assert reg.create("alpha", x=7).x == 7
    assert "alpha" in reg
    assert reg.available() == ["alpha"]


def test_duplicate_registration_rejected():
    reg: Registry[Base] = Registry("widget")
    reg._entry_points_loaded = True

    @reg.register("alpha")
    class Alpha(Base):
        pass

    with pytest.raises(ValueError, match="already registered"):

        @reg.register("alpha")
        class Other(Base):
            pass


def test_reregistering_same_class_is_idempotent():
    reg: Registry[Base] = Registry("widget")
    reg._entry_points_loaded = True

    class Alpha(Base):
        pass

    reg.register("alpha")(Alpha)
    reg.register("alpha")(Alpha)  # same class: no error
    assert reg.available() == ["alpha"]


def test_unknown_plugin_error_lists_available():
    reg: Registry[Base] = Registry("widget")
    reg._entry_points_loaded = True
    reg.register("alpha")(Base)
    with pytest.raises(UnknownPluginError, match="alpha"):
        reg.get("nope")


def test_missing_dependency_error_points_at_extra():
    from weather_forecast.compat import require

    with pytest.raises(ImportError, match=r"weather-forecast\[someextra\]"):
        require("module_that_does_not_exist_xyz", extra="someextra")


def test_builtin_registries_importable():
    from weather_forecast import DATA_SOURCES, METRICS, MODELS

    # Lookup triggers built-in loading without raising.
    for registry in (DATA_SOURCES, MODELS, METRICS):
        assert isinstance(registry.available(), list)
