from math import lgamma, log

import numpy as np
import pytest

from tshue import _code
from tshue._code import allowed, length, shortest
from tshue._features import distances, in_noise, roughness, shrunk, waveform
from tshue._segment import nearest


def picks(truth, seed=0, spread=8.0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(truth), 4)) + spread * rng.normal(size=(truth.max() + 1, 4))[truth]
    return nearest(distances(X), 3)


def test_every_time_picks_its_nearest_time_that_shares_no_samples():
    D = distances(np.random.default_rng(1).normal(size=(80, 3)).cumsum(0))
    A = nearest(D, 5)
    assert (A.sum(1) == 1).all() and set(np.unique(A)) == {0.0, 1.0}
    for t in range(80):
        far = np.flatnonzero(np.abs(np.arange(80) - t) >= 5)
        assert A[t].argmax() == far[np.argmin(D[t, far])]


def test_length_is_the_sum_it_claims_to_be():
    """The formula in the docstring of _code, written out pair by pair."""
    rng = np.random.default_rng(1)
    A = picks(np.repeat([0, 1, 0], 10))
    for _ in range(5):
        lab = np.repeat(rng.integers(0, 3, 10), 3)
        total = 0.0
        for u in set(lab):
            t = np.flatnonzero(lab == u)
            S = sum(A[i, j] for i in t for j in t)
            F = sum(abs(i - j) >= 3 for i in t for j in t)
            G = sum(abs(i - j) >= 3 for i in t for j in range(30))
            n = len(t)
            c = S * log(max(F / n, 0.5)) + (n - S) * log(max((G - F) / n, 0.5))
            total += (c + lgamma(n + 1) + 2 * lgamma(0.5) - lgamma(S + 0.5) - lgamma(n - S + 0.5)) / 3**0.5
        cuts, states = (np.diff(lab) != 0).sum(), len(set(lab))
        total += cuts * log(30) + _code._labels(cuts + 1, states)
        assert length(A, 3, lab) == pytest.approx(total)


def test_answer_is_no_longer_than_the_truth_and_simple_alternatives():
    truth = np.repeat([0, 1, 0, 2], 60)
    A = picks(truth)
    lab = shortest(A, 3, 8)
    for other in (truth, np.zeros(240, int), np.repeat(np.arange(4), 60), np.roll(truth, 5)):
        assert length(A, 3, lab) <= length(A, 3, other) + 1e-6
    assert all(len(set(truth[lab == u])) == 1 for u in set(lab))


def test_compiled_joining_equals_plain_python():
    A = picks(np.repeat([0, 1, 0, 2, 1], 24), spread=2.0)
    S, F, n, _ = _code._blocks(A, allowed(120, 3), np.repeat(np.arange(24), 5))
    touch = np.eye(24, k=1) + np.eye(24, k=-1)
    a, b = (
        f(S.copy(), F.copy(), n.copy(), touch.copy(), np.log(120), 3**0.5) for f in (_code._join, _code._join.py_func)
    )
    np.testing.assert_array_equal(a, b)
    assert len(set(a)) < 24


def test_moving_chunks_never_lengthens_the_code():
    A = picks(np.repeat([0, 1, 0, 2], 30), spread=3.0)
    lab = np.random.default_rng(4).integers(0, 3, 12).repeat(10)
    lab = np.unique(lab, return_inverse=True)[1]
    P, Q = _code._running(A), _code._running(allowed(120, 3))
    new = _code._move(P, Q, lab, 5, np.log(120), 3**0.5, np.array([20, 10, 5, 2, 1]))
    assert length(A, 3, new) < length(A, 3, lab)


def test_waveform_equals_the_filters_written_out():
    x = np.random.default_rng(2).normal(size=(600, 1)).cumsum(0)
    W = waveform(x, 4, 150)
    assert W.shape[:2] == (150, 1) and W.min() >= 0 and W.max() <= 1
    y = np.pad(x[:, 0], 64, mode="reflect").astype(np.float32)
    weights = -np.ones(9)
    weights[[0, 1, 2]] = 2  # the first filter, spacing 2
    i = np.clip(np.arange(len(y))[:, None] + 2 * (np.arange(9) - 4), 0, len(y) - 1)
    out = y[i] @ weights
    limits = np.quantile(out[np.random.default_rng(0).integers(0, len(y), 512)], [0.25, 0.5, 0.75])
    share = (out[64:-64, None] > limits).reshape(150, 4, 3).mean(1)
    np.testing.assert_allclose(W[:, 0, 1, :3], share, atol=0.26)  # rounding may flip one sample of a frame
    assert np.abs(W[:, 0, 1, :3] - share).mean() < 0.01


def test_roughness_is_the_mean_step_over_d_samples():
    x = np.random.default_rng(5).normal(size=(400, 2))
    expected = np.log(np.abs(x[40:44] - x[36:40]).mean(0) + 1e-2)
    np.testing.assert_allclose(roughness(x, 4, 100, 4)[10], expected)


def test_noise_is_measured_and_divided_out():
    rng = np.random.default_rng(6)
    P = rng.normal(size=(4000, 3)) * [1.0, 2.0, 0.5]
    Q = in_noise(P, 4)
    spread = Q.std(0)
    assert spread.max() / spread.min() < 1.3
    assert np.linalg.eigvalsh(shrunk(rng.normal(size=(5, 20)), 1)).min() > 0
