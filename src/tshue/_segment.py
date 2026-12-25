"""From a series to its states.

1. Cut the series into at most ``FRAMES`` frames, so the later steps do not grow with its length.
2. Describe every frame at several time scales (``_features``).
3. At every scale, let each frame pick the one frame most like it that shares no samples with it.
4. Find the cuts and states that make those picks shortest to write (``_code``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from . import _code, _features, _plot

FRAMES = 1000  # upper bound on the number of frames
MIN_HOP = 4  # samples per frame, at least
MIN_FRAMES = 12  # shorter series are returned as one state


@dataclass(frozen=True)
class Segmentation:
    """States of a series, numbered 0, 1, 2, ... in order of appearance.

    labels: state of every time point, shape (n_times,).
    change_points: index of the first time point of every segment but the first.
    states: state of every segment, one more than there are change points.
    """

    labels: NDArray[np.intp]
    change_points: NDArray[np.intp]
    states: NDArray[np.intp]

    def plot(self, X: ArrayLike):
        """Draw ``X``, the series that was segmented, with one row for every state below it.

        A pandas object also gives the names of the channels and, from its index, the time axis.
        Every channel is scaled to its own range, and missing values are bridged by a straight line.
        Needs matplotlib. Returns the axes of the signals and of the states; ``plt.savefig`` saves
        the figure.
        """
        return _plot.draw(self, X)


def segment(X: ArrayLike) -> Segmentation:
    """Split ``X`` into states.

    X: (n_times,) or (n_times, n_channels), evenly sampled. Missing values (NaN) are filled along
    a straight line; the unit and offset of a channel do not matter; constant channels are ignored.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or len(X) == 0:
        raise ValueError(f"X must be (n_times,) or (n_times, n_channels), got shape {X.shape}")
    n = len(X)
    X = _features.standardise(X)
    hop = max(MIN_HOP, -(-n // FRAMES))  # samples per frame
    m = n // hop
    if X.shape[1] == 0 or m < MIN_FRAMES:
        return Segmentation(np.zeros(n, np.intp), np.empty(0, np.intp), np.zeros(1, np.intp))
    longest = -(-_features.reach(n) // hop)  # frames under the longest filter
    cycle = max(1, min(round(1.5 * _features.period(X) / hop), int(0.05 * m)))
    r = min(max(2, round(longest / 2), cycle), m // 3)  # frames closer than r share samples
    picks = [nearest(_features.distances(_features.in_noise(P, r)), r) for P in _features.views(X, hop, m)]
    frames = _code.shortest(sum(picks) / len(picks), r, max(2, longest))
    cuts = np.flatnonzero(np.diff(frames)) + 1
    states = in_order(frames[np.r_[0, cuts]])
    return Segmentation(np.repeat(states, np.diff(np.r_[0, cuts * hop, n])), cuts * hop, states)


def nearest(D, r):
    """(m, m) matrix with a 1 in every row, at the nearest time at least r frames away.

    Equally near times are drawn at random: the first of them would always win otherwise, and the
    visits of a state whose values repeat exactly would not pick each other.
    """
    t = np.arange(len(D))
    D = np.where(np.abs(t[:, None] - t) >= r, D, np.inf)
    picks = np.zeros_like(D)
    ties = D <= D.min(1, keepdims=True) + 1e-9
    picks[t, np.where(ties, np.random.default_rng(0).random(D.shape), -1).argmax(1)] = 1.0
    return picks


def in_order(states):
    """Renumber states 0, 1, 2, ... by first appearance."""
    first = {}
    return np.array([first.setdefault(int(v), len(first)) for v in states], np.intp)
