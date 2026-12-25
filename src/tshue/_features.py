"""What a frame looks like at each time scale, and how far apart two frames are."""

import itertools

import numpy as np

from ._jit import njit

# the 84 filters of MiniRocket (Dempster et al. 2021): length 9, three weights of +2 and six of -1
KERNELS = np.array(list(itertools.combinations(range(9), 3)), np.int64)
SPACINGS = (1, 2, 4, 8, 16)  # samples between the weights of a filter: the time scales
QUANTILES = np.array([0.25, 0.5, 0.75])


def standardise(X):
    """Fill gaps, drop constant channels, scale the others to mean 0 and spread 1."""
    X = np.where(np.isfinite(X), X, np.nan)
    X = X[:, ~np.isnan(X).all(0)]
    t = np.arange(len(X))
    for c in np.flatnonzero(np.isnan(X).any(0)):
        ok = ~np.isnan(X[:, c])
        X[:, c] = np.interp(t, t[ok], X[ok, c])
    s = X.std(0)
    keep = s > 8 * np.finfo(float).eps * np.abs(X).max(0, initial=0)  # more than rounding error
    return (X[:, keep] - X[:, keep].mean(0)) / s[keep]


def spacings(n):
    """The time scales that a series of n samples is long enough for."""
    return [d for d in SPACINGS if 8 * d < n / 10] or [1]


def reach(n):
    """Samples from the first to the last weight of the longest filter."""
    return 8 * spacings(n)[-1]


def views(X, hop, m):
    """One (m, features) table for every time scale."""
    level = X[: m * hop].reshape(m, hop, -1)
    level = np.hstack([level.mean(1), np.log(level.std(1) + 1e-2)])
    shape = waveform(X, hop, m)
    return [
        np.hstack(
            [components(shape[:, :, i].reshape(m, -1), 40), components(np.hstack([level, roughness(X, hop, m, d)]), 15)]
        )
        for i, d in enumerate(spacings(len(X)))
    ]


def roughness(X, hop, m, d):
    """(m, channels): log of how far a sample is on average from the one d before it."""
    before = np.pad(X, ((d, 0), (0, 0)), mode="edge")[: len(X)]
    return np.log(np.abs(X - before)[: m * hop].reshape(m, hop, -1).mean(1) + 1e-2)


def waveform(X, hop, m):
    """(m, channels, spacings, filters * quantiles): share of each frame where a filter exceeds its quantiles.

    The series is continued past its ends by reflection, so that its first and last frames look like the others.
    """
    pad = -(-min(4 * max(SPACINGS), len(X) - 1) // hop) * hop
    skip = pad // hop if pad < len(X) else 0  # frames added in front; none if the series is too short to reflect
    if skip:
        X = np.pad(X, ((pad, pad), (0, 0)), mode="reflect")
    X = X.astype(np.float32)
    pick = np.random.default_rng(0).integers(0, len(X), 512)  # samples that the quantiles are taken from
    out = [
        [_share_above(X[:, c], d, hop, m + 2 * skip, QUANTILES, pick) for d in spacings(len(X))]
        for c in range(X.shape[1])
    ]
    return np.array(out)[:, :, skip : skip + m].transpose(2, 0, 1, 3)


@njit(fastmath=True)
def _share_above(x, d, hop, m, quantiles, pick):
    n, K, Q = len(x), len(KERNELS), len(quantiles)
    out = np.zeros((m, K * Q), np.float32)
    base = np.zeros(n, np.float32)  # all nine weights at -1; three of them get +3 on top
    y = np.empty(n, np.float32)
    for j in range(9):
        for i in range(n):
            base[i] -= x[min(max(i + (j - 4) * d, 0), n - 1)]
    for k in range(K):
        a, b, c = (KERNELS[k, 0] - 4) * d, (KERNELS[k, 1] - 4) * d, (KERNELS[k, 2] - 4) * d
        for i in range(n):
            y[i] = base[i] + 3 * (
                x[min(max(i + a, 0), n - 1)] + x[min(max(i + b, 0), n - 1)] + x[min(max(i + c, 0), n - 1)]
            )
        limits = np.quantile(y[pick], quantiles)
        for f in range(m):
            for q in range(Q):
                s = 0
                for i in range(f * hop, (f + 1) * hop):
                    s += y[i] > limits[q]
                out[f, k * Q + q] = s / hop
    return out


def components(F, k):
    """First ``k`` principal components, scaled to total variance 1."""
    F = F - F.mean(0)
    if F.shape[1] > F.shape[0]:
        w, U = np.linalg.eigh(F @ F.T)
        P = U[:, ::-1][:, :k] * np.sqrt(np.maximum(w[::-1][:k], 0))
    else:
        w, V = np.linalg.eigh(F.T @ F)
        P = F @ V[:, ::-1][:, :k]
    return (P / np.sqrt((P**2).sum() / len(P) + 1e-12)).astype(float)


def period(X, chunks=8, strength=0.2):
    """Median dominant period, in samples, over ``chunks`` pieces of the series; 0 if none has one."""
    size = len(X) // chunks
    found = []
    for a in range(0, chunks * size, max(size, 1)):
        x = X[a : a + size]
        x = x - x.mean(0)
        p = np.abs(np.fft.rfft(x, 2 * size, axis=0)) ** 2
        r = np.fft.irfft(p, axis=0)[: max(size // 4, 1)]  # autocorrelation
        r = r[:, r[0] > 1e-9]
        if r.shape[1] == 0:
            continue
        r = (r / r[0]).mean(1)
        negative = np.flatnonzero(r < 0)
        if len(negative):
            j = negative[0] + int(np.argmax(r[negative[0] :]))
            if r[j] > strength:
                found.append(j)
    return float(np.median(found)) if found else 0.0


def in_noise(P, r):
    """P in coordinates in which the noise has covariance 1.

    Two adjacent means over r frames mostly differ by noise, so their differences give its covariance.
    """
    S = np.vstack([np.zeros(P.shape[1]), np.cumsum(P, 0)])
    mean = (S[r:] - S[:-r]) / r
    return P @ np.linalg.cholesky(np.linalg.inv(shrunk((mean[r:] - mean[:-r]) / np.sqrt(2), r)))


def shrunk(R, r):
    """Covariance pulled towards a sphere by the OAS formula (Chen et al. 2010); r rows in a row count as one."""
    n, p = len(R) / r, R.shape[1]
    N = R.T @ R / len(R)
    t, t2 = np.trace(N), (N * N).sum()
    a = min(1.0, ((1 - 2 / p) * t2 + t * t) / ((n + 1 - 2 / p) * (t2 - t * t / p) + 1e-300))
    return (1 - a) * N + (a * t / p + 1e-12) * np.eye(p)


@njit(fastmath=True)
def distances(P):
    """(m, m) Euclidean distances between the rows of P."""
    m, d = P.shape
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i):
            s = 0.0
            for q in range(d):
                s += (P[i, q] - P[j, q]) ** 2
            D[i, j] = D[j, i] = s**0.5
    return D
