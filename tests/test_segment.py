import numpy as np
import pytest

from tshue import segment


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


@pytest.mark.parametrize("scale,shift", [(1000.0, 0.0), (1e-3, 5.0)])
def test_units_do_not_matter(scale, shift):
    x = sines([1 / 50, 1 / 20])
    np.testing.assert_array_equal(segment(x).labels, segment(scale * x + shift).labels)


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
