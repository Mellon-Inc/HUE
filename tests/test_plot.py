import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

from tshue import Segmentation

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def result(*states, length=100):
    states = np.array(states)
    return Segmentation(np.repeat(states, length), np.arange(1, len(states)) * length, states)


def names(ax):
    return [t.get_text() for t in ax.get_yticklabels()]


def bars(ax):
    """(row, start, end) of every bar."""
    boxes = [p.get_extents() for c in ax.collections for p in c.get_paths() if len(p.vertices) > 2]
    return sorted((round(b.y0 + 0.38), b.x0, b.x1) for b in boxes)


def test_every_segment_is_a_bar_in_the_row_of_its_state():
    signals, states = result(0, 1, 0).plot(np.random.default_rng(0).normal(size=(300, 2)))
    assert names(signals) == ["Channel 0", "Channel 1"]
    assert names(states) == ["State 0", "State 1"]
    assert bars(states) == [(0, 0, 100), (0, 200, 299), (1, 100, 200)]
    signals.figure.canvas.draw()


def test_table_names_the_channels_and_the_clock_time_is_local():
    time = pd.date_range("2026-01-01 09:00", periods=200, freq="s", tz="Asia/Tokyo", name="time")
    X = pd.DataFrame({"pressure": np.arange(200.0), "current": 1.0}, index=time)
    signals, states = result(0, 1).plot(X)
    assert names(signals) == ["pressure", "current"]
    assert states.get_xlabel() == "time"
    states.figure.canvas.draw()
    assert states.get_xticklabels()[0].get_text() == "09:00"


@pytest.mark.parametrize("zone", [None, "Asia/Tokyo"])
def test_clock_time_does_not_depend_on_the_time_zone_of_matplotlib(zone, monkeypatch):
    monkeypatch.setitem(plt.rcParams, "timezone", "America/New_York")
    time = pd.date_range("2026-01-01 09:00", periods=200, freq="min", tz=zone)
    _, states = result(0, 1).plot(pd.Series(np.arange(200.0), index=time))
    states.figure.canvas.draw()
    assert states.get_xticklabels()[0].get_text() == "09:00"


def test_time_axis_is_used_when_the_clocks_go_back():
    time = pd.date_range("2026-10-24", periods=5000, freq="min", tz="Europe/Berlin", name="time")
    _, states = result(0, 1, length=2500).plot(pd.Series(np.arange(5000.0), index=time))
    assert states.get_xlabel() == "time"
    assert np.ptp(states.get_xlim()) == pytest.approx(4999 / 1440)


def test_values_between_gaps_are_joined():
    x = np.full(200, np.nan)
    x[::10] = np.arange(20)
    line = result(0, 1).plot(x)[0].lines[0]
    np.testing.assert_array_equal(line.get_xdata(), np.arange(0, 200, 10))
    assert np.isfinite(line.get_ydata()).all()


def test_named_two_dimensional_array():
    class Named(np.ndarray):
        name = "signals"

    signals, _ = result(0, 1).plot(np.zeros((200, 2)).view(Named))
    assert names(signals) == ["Channel 0", "Channel 1"]


@pytest.mark.parametrize("index", [np.arange(200)[::-1], np.zeros(200), [str(i) for i in range(200)]])
def test_index_that_is_no_time_axis_is_not_used(index):
    _, states = result(0, 1).plot(pd.Series(np.arange(200.0), index=index))
    assert states.get_xlim() == (0, 199)


def test_gaps_constant_channels_and_many_rows():
    X = np.random.default_rng(0).normal(size=(5000, 60))
    X[:, 0], X[:, 1], X[10:20, 2] = np.nan, 3.0, np.nan
    signals, _ = result(*range(50)).plot(X)
    assert signals.figure.get_figheight() < 14
    signals.figure.canvas.draw()


def test_one_sample():
    result(0, length=1).plot([1.0])[0].figure.canvas.draw()


def test_another_series_is_an_error():
    with pytest.raises(ValueError, match="200 labels"):
        result(0, 1).plot(np.zeros(100))


def test_without_matplotlib_the_error_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    with pytest.raises(ImportError, match=r"tshue\[plot\]"):
        result(0).plot(np.zeros(100))
