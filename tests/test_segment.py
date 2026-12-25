import numba
import numpy as np
import pytest

from tshue import _jit, segment


def sines(freqs, n=1000, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return np.concatenate([np.sin(2 * np.pi * f * t) for f in freqs]) + noise * rng.normal(size=n * len(freqs))


def test_frequency_change_is_found():
    r = segment(sines([1 / 50, 1 / 20]))
    assert np.abs(r.change_points - 1000).min() < 60
    assert r.labels[500] != r.labels[1500]


def test_returning_state_gets_the_same_label():
    r = segment(sines([1 / 50, 1 / 20, 1 / 50]))
    assert r.labels[500] == r.labels[2500] != r.labels[1500]


def test_level_change_in_one_of_three_channels():
    X = np.random.default_rng(1).normal(size=(3000, 3))
    X[1000:2000, 0] += 4
    r = segment(X)
    for c in (1000, 2000):
        assert np.abs(r.change_points - c).min() < 60
    assert r.labels[500] == r.labels[2500] != r.labels[1500]


@pytest.mark.parametrize("scale,shift", [(1000.0, 0.0), (1e-3, 5.0), (1e-12, 0.0), (1.0, 1e9)])
def test_units_do_not_matter(scale, shift):
    x = sines([1 / 50, 1 / 20])
    np.testing.assert_array_equal(segment(x).labels, segment(scale * x + shift).labels)


def test_returning_state_of_exactly_constant_values():
    run = np.sin(2 * np.pi * np.arange(1500) / 60) + 0.1 * np.random.default_rng(0).normal(size=1500)
    r = segment(np.r_[np.zeros(1500), run, np.zeros(1500)])
    assert r.states.tolist() == [0, 1, 0]


def test_import_works_without_a_folder_for_compiled_code(monkeypatch):
    def refuse(cache=False, **options):
        def compile(f):
            if cache:
                raise RuntimeError("cannot cache function: no locator available")
            return f

        return compile

    monkeypatch.setattr(numba, "njit", refuse)
    assert _jit.njit(fastmath=True)(abs)(-1) == 1


def test_gaps_and_constant_channels():
    x = sines([1 / 50, 1 / 20])
    X = np.column_stack([x, np.ones(len(x)), np.full(len(x), np.nan)])
    np.testing.assert_array_equal(segment(X).labels, segment(x).labels)
    X[300:310, 0] = np.nan
    r = segment(X)
    assert np.abs(r.change_points - 1000).min() < 60


def test_input_is_left_alone_and_the_answer_repeats():
    x = sines([1 / 50, 1 / 20])
    x[5] = np.nan
    before = x.copy()
    a, b = segment(x), segment(x)
    np.testing.assert_array_equal(x, before)
    np.testing.assert_array_equal(a.labels, b.labels)


@pytest.mark.parametrize(
    "X",
    [
        np.zeros(500),
        np.arange(5.0),
        np.arange(1000.0),
        np.full((300, 2), np.nan),
        np.repeat([0.0, 1.0], 400),
        np.random.default_rng(3).normal(size=(5003, 2)).cumsum(0),
    ]
    + [np.random.default_rng(n).normal(size=n) for n in (1, 47, 48, 49, 53, 60, 100, 200)],
)
def test_labels_change_points_and_states_agree(X):
    r = segment(X)
    assert len(r.labels) == len(X)
    np.testing.assert_array_equal(np.flatnonzero(np.diff(r.labels)) + 1, r.change_points)
    np.testing.assert_array_equal(r.labels[np.r_[0, r.change_points]], r.states)
    seen = np.unique(r.states, return_index=True)
    assert seen[0].tolist() == list(range(len(seen[0]))) and (np.diff(seen[1]) > 0).all()


@pytest.mark.parametrize("X", [np.empty(0), np.empty((0, 3)), np.zeros((10, 2, 2)), np.float64(1.0)])
def test_wrong_shapes_are_errors(X):
    with pytest.raises(ValueError):
        segment(X)
