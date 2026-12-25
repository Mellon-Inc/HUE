---
name: verify
description: Check a change to HUE end to end. Use before saying that a change to the code, the README or the examples is done, and before opening a pull request.
---

Run from the repository root. The first run compiles numba code and is slower.

1. The checks of CI:

   ```bash
   uv run pytest -q
   uv run python examples/quickstart.py
   uv run ruff check .
   uv run ruff format --check .
   ```

2. `quickstart.py` must print the states 0, 1, 0, 2 with changes at 1500, 3006 and 4500, as the README says:

   ```text
   state 0:     0 to  1500
   state 1:  1500 to  3006
   state 0:  3006 to  4500
   state 2:  4500 to  6000
   ```

   If these numbers change, the method changed. Say so; do not just edit the README.

3. If the change touches `_code.py` or `_features.py`, also run the oldest supported Python:
   `uv run --isolated --python 3.10 pytest -q`.

4. If the README changed, check that `README_ja.md` has the same change and that linked files exist.

5. Remove the untracked `uv.lock` if this run created it.

Report what ran and its result. The benchmark scores are not covered by these checks: if the method
changed, say that the scores in the README and `docs/benchmarks.md` have not been measured again.
