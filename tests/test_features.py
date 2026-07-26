import numpy as np
import pandas as pd
import pytest

from weather_forecast.data.synthetic import SyntheticSource
from weather_forecast.features import FeatureConfig, TimeSplit, make_supervised


@pytest.fixture(scope="module")
def ds():
    return SyntheticSource(mode="station", n_stations=3, seed=1).load(
        "2023-01-01", "2023-02-28", freq="1h"
    )


def test_shapes_and_index(ds):
    X, y = make_supervised(ds, "t2m", lead_steps=6)
    assert list(X.index.names) == ["time", "station"]
    assert (X.index == y.index).all()
    assert "t2m_lag0" in X and "t2m_lag24" in X and "t2m_roll24" in X and "hour_sin" in X
    # spin-up (24h of lags/rolling) and the 6h tail are dropped
    n_times = ds.sizes["time"]
    assert len(X) == (n_times - 24 - 6) * 3


def test_lag_and_target_values_correct(ds):
    X, y = make_supervised(ds, "t2m", lead_steps=3, config=FeatureConfig(lags=(0, 2), rolling=(), calendar=False))
    t = pd.Timestamp("2023-01-15 10:00")
    s = "s1"
    truth = ds["t2m"].sel(station=s)
    assert X.loc[(t, s), "t2m_lag0"] == pytest.approx(truth.sel(time=t).item())
    assert X.loc[(t, s), "t2m_lag2"] == pytest.approx(truth.sel(time=t - pd.Timedelta("2h")).item())
    assert y.loc[(t, s)] == pytest.approx(truth.sel(time=t + pd.Timedelta("3h")).item())


def test_rolling_window_ends_at_t(ds):
    X, _ = make_supervised(ds, "t2m", lead_steps=1, config=FeatureConfig(lags=(0,), rolling=(3,), calendar=False))
    t = pd.Timestamp("2023-01-10 05:00")
    s = "s0"
    truth = ds["t2m"].sel(station=s).sel(time=slice(t - pd.Timedelta("2h"), t))
    assert X.loc[(t, s), "t2m_roll3"] == pytest.approx(float(truth.mean()))


def test_no_future_leakage(ds):
    """Perturbing all data strictly after time t must not change X rows at <= t."""
    cutoff = pd.Timestamp("2023-02-01 00:00")
    X1, _ = make_supervised(ds, "t2m", lead_steps=6)
    tampered = ds.copy(deep=True)
    future = tampered["time"] > np.datetime64(cutoff)
    tampered["t2m"] = tampered["t2m"].where(~future, tampered["t2m"] + 1000.0)
    X2, y2 = make_supervised(tampered, "t2m", lead_steps=6)
    at_or_before = X1.index.get_level_values("time") <= cutoff
    pd.testing.assert_frame_equal(X1.loc[at_or_before], X2.loc[at_or_before])
    # ...while targets for issue times within 6h of the cutoff DO change
    issue = pd.Timestamp("2023-01-31 22:00")  # +6h = 04:00 next day > cutoff
    assert y2.loc[(issue, "s0")] > 900


def test_calendar_features(ds):
    X, _ = make_supervised(ds, "t2m", lead_steps=1)
    t = pd.Timestamp("2023-01-20 06:00")
    assert X.loc[(t, "s0"), "hour_sin"] == pytest.approx(np.sin(2 * np.pi * 6 / 24))
    assert X.loc[(t, "s0"), "hour_cos"] == pytest.approx(np.cos(2 * np.pi * 6 / 24))


def test_config_validation():
    with pytest.raises(ValueError):
        FeatureConfig(lags=(1, 2))  # missing lag 0
    with pytest.raises(ValueError):
        FeatureConfig(lags=(0, -1))
    with pytest.raises(ValueError):
        FeatureConfig(rolling=(1,))
    with pytest.raises(ValueError):
        make_supervised(None, "t2m", lead_steps=0)


def test_time_split_chronological(ds):
    split = TimeSplit(train=0.6, val=0.2)
    train, val, test = split.split(ds)
    assert train.sizes["time"] + val.sizes["time"] + test.sizes["time"] == ds.sizes["time"]
    assert train["time"].values[-1] < val["time"].values[0] < test["time"].values[0]
    assert test["time"].values[0] > val["time"].values[-1]


def test_time_split_validation():
    with pytest.raises(ValueError):
        TimeSplit(train=0.9, val=0.2)
    with pytest.raises(ValueError):
        TimeSplit(train=0.0)


def test_init_times_respect_max_lead(ds):
    _, _, test = TimeSplit(train=0.6, val=0.2).split(ds)
    max_lead = pd.Timedelta("24h")
    inits = TimeSplit.init_times(test, max_lead, every="6h")
    times = pd.DatetimeIndex(test["time"].values)
    assert len(inits) > 0
    assert inits.isin(times).all()
    assert (inits + max_lead <= times[-1]).all()
    assert (inits.to_series().diff().dropna() == pd.Timedelta("6h")).all()
