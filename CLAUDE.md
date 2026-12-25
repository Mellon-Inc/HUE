# HUE

Python package `tshue`: splits a time series into states and finds the states that come back.
Read [docs/PRODUCT.md](docs/PRODUCT.md) before changing behaviour, the API or the README.

## Layout

- `src/tshue/_code.py`: the code length and the search that minimises it
- `src/tshue/_features.py`: features, distances and noise
- `src/tshue/_segment.py`: the public `segment` and `Segmentation`
- `docs/benchmarks.md`: full comparison and measurement conditions

## Working here

- Use `uv` for everything. Do not commit the `uv.lock` that `uv run` creates; this repository does not track one.
- Python 3.10 to 3.13 must work. Runtime dependencies are numpy and numba only.
- `README.md` and `README_ja.md` say the same thing. Change both.
- Releasing publishes to PyPI. Do not create releases or tags unless asked.
- Before saying a change is done, run the `verify` skill.
