"""The signals of a series, and below them one row for every state."""

from __future__ import annotations

from datetime import timezone

import numpy as np

BAR, INK, GREY = "#008373", "#130012", "#595959"
WIDTH = 9.0  # inches
CHANNEL, STATE = 0.75, 0.3  # height of a row, in inches
CHANNELS, STATES = 6.0, 6.0  # height of all rows together, at most
LABEL = 0.18  # height of a row that has room for its own label


def draw(r, X):
    """Draw ``X`` and the states ``r`` found in it, and return the two axes."""
    try:
        import matplotlib.pyplot as plt
        from matplotlib import dates
    except ImportError as e:
        raise ImportError('plot needs matplotlib: pip install "tshue[plot]"') from e

    names, (time, zone, xlabel) = channel_names(X), time_axis(X)
    X = np.asarray(X, dtype=float)
    X = X[:, None] if X.ndim == 1 else X
    if X.ndim != 2 or len(X) != len(r.labels) or X.shape[1] == 0:
        raise ValueError(f"X must be the series of these {len(r.labels)} labels, got shape {X.shape}")
    is_date = time.dtype.kind == "M"
    time = dates.date2num(time) if is_date else time
    n_channels, n_states = X.shape[1], r.states.max() + 1
    channel, state = min(CHANNEL, CHANNELS / n_channels), min(STATE, STATES / n_states)

    heights = [max(n_channels * channel, 1.2), max(n_states * state, 0.4)]
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(WIDTH, sum(heights) + 0.8), height_ratios=heights, sharex=True, layout="constrained"
    )
    fig.set_facecolor("white")

    for c, x in enumerate(unit_range(X).T):
        seen = np.isfinite(x)  # a gap is a straight line, as in segment
        top.plot(time[seen], 0.9 * x[seen] - c, color=INK, linewidth=0.5, rasterized=True)
    top.set_ylim(0.95 - n_channels, 0.95)
    label_rows(top, 0.45 - np.arange(n_channels), names, channel)

    edges = time[np.r_[0, r.change_points, len(X) - 1]]
    for s in range(n_states):
        if s % 2 == 0:
            bottom.axhspan(s - 0.5, s + 0.5, color=GREY, alpha=0.08, linewidth=0)
        bars = [(a, b - a) for a, b, v in zip(edges, edges[1:], r.states) if v == s]
        bottom.broken_barh(bars, (s - 0.38, 0.76), color=BAR, linewidth=0)
    bottom.set_ylim(n_states - 0.5, -0.5)
    label_rows(bottom, np.arange(n_states), [f"State {s}" for s in range(n_states)], state)

    for ax in (top, bottom):
        ax.set_facecolor("white")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", bottom=False, colors=GREY)
        ax.vlines(edges[1:-1], 0, 1, transform=ax.get_xaxis_transform(), color=GREY, zorder=0,
                  linewidth=0.6 if len(edges) < 40 else 0.25, linestyle=(0, (3, 3)))  # fmt: skip
    bottom.spines["bottom"].set(visible=True, color=GREY)
    bottom.tick_params(axis="x", bottom=True)
    bottom.set_xlabel(xlabel, color=INK)
    if time[0] < time[-1]:
        bottom.set_xlim(time[0], time[-1])
    if is_date:
        ticks = dates.AutoDateLocator(tz=zone)
        bottom.xaxis.set_major_locator(ticks)
        bottom.xaxis.set_major_formatter(dates.ConciseDateFormatter(ticks, tz=zone))
    return top, bottom


def label_rows(ax, at, names, height):
    """Name the rows, or as many of them as fit without overlap."""
    step = int(np.ceil(LABEL / height))
    ax.set_yticks(at[::step], names[::step], color=INK, fontsize=10)
    ax.tick_params(axis="y", left=False)


def unit_range(X):
    """Every channel from 0 to 1; a constant channel is a line in the middle."""
    seen = np.isfinite(X)
    low = np.where(seen, X, np.inf).min(0)
    span = np.where(seen, X, -np.inf).max(0) - low
    return np.where(seen, np.where(span > 0, (X - low) / np.where(span > 0, span, 1), 0.5), np.nan)


def channel_names(X):
    """Column names of a pandas object, or a number for every channel."""
    if hasattr(X, "columns"):
        return [str(c) for c in X.columns]
    if np.ndim(X) == 1 and getattr(X, "name", None) is not None:
        return [str(X.name)]
    n = 1 if np.ndim(X) < 2 else np.shape(X)[1]
    return ["Signal"] if n == 1 else [f"Channel {c}" for c in range(n)]


def time_axis(X):
    """Time of every sample, time zone of its labels, and its name.

    The time is the index of a pandas object if that is a rising number or date (in UTC), else the sample number.
    """
    index = getattr(X, "index", None)
    if hasattr(index, "to_numpy"):
        name, zone = index.name, getattr(index, "tz", None)
        if zone is not None:
            index = index.tz_convert(None)  # UTC keeps rising when the clocks go back
        time = index.to_numpy()
        if time.dtype.kind in "iufM" and (time[1:] > time[:-1]).all():
            unnamed = "" if time.dtype.kind == "M" else "Sample"
            return time, zone or timezone.utc, unnamed if name is None else str(name)
    return np.arange(len(X)), None, "Sample"
