"""numba's njit, which keeps the compiled code on disk where it can."""

import numba


def njit(**options):
    def compile(f):
        try:
            return numba.njit(cache=True, **options)(f)
        except RuntimeError:  # no folder to write to: compile again in every process
            return numba.njit(**options)(f)

    return compile
