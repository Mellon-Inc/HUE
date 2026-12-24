"""HUE: split a time series into states, and find the states that come back. No settings.

from tshue import segment
r = segment(X)          # X: (n_times,) or (n_times, n_channels)
r.labels                # state of every time point
r.change_points         # where the state changes
r.states                # state of every segment
r.plot(X)               # the series with its states (needs matplotlib)
"""

from ._segment import Segmentation, segment

__all__ = ["Segmentation", "segment"]
__version__ = "0.1.0"
