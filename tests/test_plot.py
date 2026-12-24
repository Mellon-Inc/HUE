import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest

from tshue import Segmentation

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import dates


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
    assert dates.num2date(states.get_xlim()[0]).hour == 9
    states.figure.canvas.draw()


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
