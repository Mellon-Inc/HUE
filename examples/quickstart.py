"""A made-up machine that idles, runs, idles again and runs faster: python examples/quickstart.py"""

import numpy as np

from tshue import segment

rng = np.random.default_rng(0)
t = np.arange(1500)
idle, run, fast = 0 * t, np.sin(2 * np.pi * t / 60), 2 * np.sin(2 * np.pi * t / 25)
x = np.concatenate([idle, run, idle, fast]) + 0.1 * rng.normal(size=6000)

r = segment(x)
starts = np.r_[0, r.change_points]
for state, a, b in zip(r.states, starts, np.r_[r.change_points, len(x)]):
    print(f"state {state}: {a:5d} to {b:5d}")
