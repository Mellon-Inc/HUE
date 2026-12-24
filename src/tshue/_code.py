"""The code: how short the picks can be written once the states are known.

Every time has picked times that look like it. Whoever knows the states can write a pick in
two short parts: does it stay inside the state, and which time in there is it. Good states
keep the picks inside and are small, so the picks become short to write. Cuts, states and
their number are whatever makes

    L = 1/sqrt(r) * sum over states u of
            S_u log(F_u / n_u)  +  (n_u - S_u) log((G_u - F_u) / n_u)  +  B(S_u, n_u - S_u)
        + cuts * log m  +  labels

shortest. r: how many times in a row share samples; their picks repeat each other and count
less, by a rule that lies between "all new" (1) and "all the same" (1/r). n_u: times in u.
S_u: picks that stay in u. F_u: pairs inside u that could have been picked. G_u: all pairs
that could have been picked from u. B: the price of learning the share that stays,
Beta(1/2, 1/2). No distribution is assumed for the values in a state.
"""

from math import lgamma, log, sqrt

import numpy as np
from numba import njit

MAX_PIECES = 300  # that the search starts from
FINITE_OR_INF = {"nnan", "nsz", "arcp", "contract", "afn", "reassoc"}  # fast math that still knows infinity


def allowed(m, r):
    """(m, m) matrix with a 1 where two times share no samples."""
    t = np.arange(m)
    return (np.abs(t[:, None] - t) >= r).astype(float)


def shortest(A, r, least):
    """State of every frame with the shortest code found, starting from short pieces of two sizes."""
    m = len(A)
    B = allowed(m, r)
    PA, PB = _running(A), _running(B)
    found = []
    for size in (least, int(0.7 * least)):
        size = max(size, -(-m // MAX_PIECES), 2)
        lab = np.minimum(np.arange(m) // size, max(m // size, 1) - 1)
        found.append(_settle(A, B, PA, PB, lab, least, sqrt(r)))
    return min(found, key=lambda f: f[1])[0]


def length(A, r, lab):
    """The code length L of a labelling."""
    return _length(A, allowed(len(A), r), np.asarray(lab), sqrt(r)) / sqrt(r)


def _length(A, B, lab, unit):
    """L times ``unit`` = sqrt(r): picks at full length, cuts and labels ``unit`` times as dear."""
    S, F, n, lab = _blocks(A, B, lab)
    segments = (np.diff(lab) != 0).sum() + 1
    states = sum(_state(S[u, u], F[u, u], F[u].sum(), n[u]) for u in range(len(n)))
    return states + unit * ((segments - 1) * log(len(lab)) + _labels(segments, len(n)))


def _blocks(A, B, lab):
    lab = np.unique(lab, return_inverse=True)[1]
    one = np.eye(lab.max() + 1)[lab]
    return one.T @ A @ one, one.T @ B @ one, one.sum(0), lab


@njit(cache=True, fastmath=True)
def _state(S, F, G, n):
    """Length of the picks made by the n frames of a state."""
    S = min(max(S, 0.0), n)
    share = lgamma(n + 1.0) + 2 * lgamma(0.5) - lgamma(S + 0.5) - lgamma(n - S + 0.5)
    return S * log(max(F / n, 0.5)) + (n - S) * log(max((G - F) / n, 0.5)) + share


@njit(cache=True)
def _labels(segments, states):
    """Every segment opens a new state or returns to an old one (share learned); returning, it says to which."""
    new = lgamma(segments + 1.0) + 2 * lgamma(0.5) - lgamma(states + 0.5) - lgamma(segments - states + 0.5)
    return new + (segments - states) * log(states)


def _settle(A, B, PA, PB, lab, least, unit, rounds=8):
    """Join states, move chunks of time between them, and repeat while the code gets shorter."""
    best = _length(A, B, lab, unit)
    sizes = {max(1, least // 4), max(1, least // 2)}
    size = least
    while size <= len(lab) // 2:
        sizes.add(size)
        size = int(np.ceil(size * 1.5))
    sizes = np.array(sorted(sizes, reverse=True))
    for _ in range(rounds):
        S, F, n, new = _blocks(A, B, lab)
        touch = np.zeros((len(n), len(n)))
        for t in np.flatnonzero(np.diff(new)):
            touch[new[t], new[t + 1]] += 1
            touch[new[t + 1], new[t]] += 1
        new = np.unique(_join(S, F, n, touch, log(len(new)), unit)[new], return_inverse=True)[1]
        new = _move(PA, PB, new, least, log(len(new)), unit, sizes)
        c = _length(A, B, new, unit)
        if c >= best - 1e-6:
            break
        best, lab = c, new
    return lab, best


@njit(cache=True, fastmath=FINITE_OR_INF)
def _join(S, F, n, touch, price, unit):
    """Join the two states that shorten the code most until nothing does. Returns the new state of each."""
    K = len(n)
    G = F.sum(1)
    to = np.arange(K)
    alive = np.ones(K, np.bool_)
    own = np.array([_state(S[u, u], F[u, u], G[u], n[u]) for u in range(K)])
    gain = np.full((K, K), np.inf)

    def joined(u, v):
        s = S[u, u] + S[v, v] + S[u, v] + S[v, u]
        f = F[u, u] + F[v, v] + 2 * F[u, v]
        return _state(s, f, G[u] + G[v], n[u] + n[v]) - own[u] - own[v] - unit * price * touch[u, v]

    for u in range(K):
        for v in range(u):
            gain[u, v] = gain[v, u] = joined(u, v)
    k, segments = K, touch.sum() / 2 + 1
    while k > 1:
        best, u, v = np.inf, 0, 0
        for x in range(K):
            if alive[x]:
                for y in range(x):
                    if alive[y] and gain[x, y] < np.inf:
                        c = gain[x, y] + unit * _labels(segments - touch[x, y], k - 1)
                        if c < best:
                            best, u, v = c, x, y
        if best >= unit * _labels(segments, k):
            break
        segments -= touch[u, v]
        k -= 1
        # written out: numba 0.6x miscompiles these updates inside a loop over the three arrays
        S[u] += S[v]
        S[:, u] += S[:, v]
        F[u] += F[v]
        F[:, u] += F[:, v]
        touch[u] += touch[v]
        touch[:, u] += touch[:, v]
        G[u] += G[v]
        n[u] += n[v]
        touch[u, u] = 0
        touch[v] = 0
        touch[:, v] = 0
        alive[v] = False
        to[to == v] = u
        own[u] = _state(S[u, u], F[u, u], G[u], n[u])
        for x in range(K):
            if alive[x] and x != u:
                gain[u, x] = gain[x, u] = joined(u, x)
    return to


@njit(cache=True)
def _running(A):
    """P[i, j]: sum of A[:i, :j], so that the sum over any rectangle takes four look-ups."""
    m = len(A)
    P = np.zeros((m + 1, m + 1))
    for i in range(m):
        s = 0.0
        for j in range(m):
            s += A[i, j]
            P[i + 1, j + 1] = P[i, j + 1] + s
    return P


@njit(cache=True, fastmath=True)
def _tally(PA, PB, lab, K):
    """Sums per state, and running sums over time of what each frame shares with each state."""
    m = len(lab)
    RA, RB = np.zeros((m + 1, K)), np.zeros((m + 1, K))
    S, F, G, n, code = np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K), np.zeros(K)
    ends = [0]
    for t in range(1, m + 1):
        if t == m or lab[t] != lab[t - 1]:
            ends.append(t)
    for k in range(len(ends) - 1):
        a, b = ends[k], ends[k + 1]
        u = lab[a]
        n[u] += b - a
        G[u] += PB[b, m] - PB[a, m]
        for t in range(m + 1):
            RA[t, u] += PA[t, b] - PA[t, a] + PA[b, t] - PA[a, t]
            RB[t, u] += 2 * (PB[t, b] - PB[t, a])
    for k in range(len(ends) - 1):
        a, b = ends[k], ends[k + 1]
        u = lab[a]
        S[u] += (RA[b, u] - RA[a, u]) / 2
        F[u] += (RB[b, u] - RB[a, u]) / 2
    for u in range(K):
        if n[u] > 0:
            code[u] = _state(S[u], F[u], G[u], n[u])
    return RA, RB, S, F, G, n, code, len(ends) - 1, int((n > 0).sum())


@njit(cache=True, fastmath=True)
def _move(PA, PB, lab, least, price, unit, sizes):
    """Give chunks of time to another state, old or new, wherever that shortens the code. One pass per chunk size.

    No piece shorter than ``least`` is left behind; a shorter chunk may only go to the state next to it.
    """
    m = len(lab)
    lab = lab.copy()
    K = lab.max() + 2
    RA, RB, S, F, G, n, code, segments, k = _tally(PA, PB, lab, K)
    for size in sizes:
        for a in range(m - size + 1):
            b = a + size
            u = lab[a]
            s, e = a, a
            while s > 0 and lab[s - 1] == u:
                s -= 1
            while e < m and lab[e] == u:
                e += 1
            if e < b or 0 < a - s < least or 0 < e - b < least:
                continue
            left = lab[a - 1] if a == s and a > 0 else -1
            right = lab[b] if b == e and b < m else -1
            sa = PA[b, b] - PA[a, b] - PA[b, a] + PA[a, a]
            sb = PB[b, b] - PB[a, b] - PB[b, a] + PB[a, a]
            g = PB[b, m] - PB[a, m]
            rest = n[u] - size
            without = 0.0
            if rest > 0:
                without = _state(S[u] - RA[b, u] + RA[a, u] + sa, F[u] - RB[b, u] + RB[a, u] + sb, G[u] - g, rest)
            best, to, fresh = -1e-6, -1, True
            for v in range(K):
                if v == u or (size < least and v != left and v != right):
                    continue
                if n[v] == 0:
                    if rest == 0 or not fresh:
                        continue
                    fresh = False
                pieces = segments + (a > s) + (b < e) - (left == v) - (right == v)
                states = k + (n[v] == 0) - (rest == 0)
                with_ = _state(S[v] + RA[b, v] - RA[a, v] + sa, F[v] + RB[b, v] - RB[a, v] + sb, G[v] + g, n[v] + size)
                d = without - code[u] + with_ - code[v]
                d += unit * ((pieces - segments) * price + _labels(pieces, states) - _labels(segments, k))
                if d < best:
                    best, to = d, v
            if to >= 0:
                lab[a:b] = to
                RA, RB, S, F, G, n, code, segments, k = _tally(PA, PB, lab, K)
                if k == K:
                    return lab  # no empty state left to offer; the next round makes room
    return lab
