"""Independent streams of random numbers for every effect, receiver, satellite and signal.

A stream is identified by names.  Its generator is seeded with the seed of the scenario and a hash of these names, so

* the same scenario gives the same numbers in every run, on every computer, and in any order of evaluation;
* an effect that is switched off, or a satellite that is left out, does not change the numbers of the others.

This makes controlled experiments possible: two simulations differ in one effect only.

References
----------
* O'Neill (2014): PCG, the generator behind :func:`numpy.random.default_rng`
* Harris et al. (2020): NumPy; its documentation explains the seeding with ``SeedSequence``
* Gelb (1974): Gauss-Markov processes

Full entries: ``docs/references.md``.
"""

from __future__ import annotations

import hashlib

import numpy as np


class RandomStreams:
    """Random number generators by name.

    Parameters
    ----------
    seed : seed of the scenario, a non-negative integer
    path : names that all streams of this object share

    >>> streams = RandomStreams(42)
    >>> a = streams("noise", "ISTA", "G05").normal()
    >>> a == RandomStreams(42).child("noise")("ISTA", "G05").normal()
    True
    """

    def __init__(self, seed: int, path: tuple[str, ...] = (), lasting: tuple[str, ...] | None = None):
        if int(seed) != seed or seed < 0:
            raise ValueError(f"the seed must be a non-negative integer, not {seed!r}")
        self.seed = int(seed)
        self.path = tuple(str(p) for p in path)
        self._lasting = self.path if lasting is None else tuple(str(p) for p in lasting)

    def child(self, *names) -> RandomStreams:
        """The streams below ``names``."""
        more = tuple(str(n) for n in names)
        return RandomStreams(self.seed, self.path + more, self._lasting + more)

    @property
    def lasting(self) -> RandomStreams:
        """The streams for numbers that stay the same on all days of a campaign, such as the power of a satellite; without a campaign the same streams."""
        return RandomStreams(self.seed, self._lasting)

    def __call__(self, *names) -> np.random.Generator:
        """A new generator at the beginning of the stream ``names``."""
        path = self.path + tuple(str(n) for n in names)
        # the length of every name goes into the hash: ("ab", "c") and ("a", "bc") are different streams
        text = "".join(f"{len(p)}:{p}" for p in path).encode()
        words = np.frombuffer(hashlib.blake2b(text, digest_size=16).digest(), dtype="<u4")
        return np.random.default_rng(np.random.SeedSequence([self.seed, *(int(w) for w in words)]))

    def __repr__(self) -> str:
        return f"<RandomStreams seed={self.seed} path={'/'.join(self.path) or '-'}>"


def correlated_noise(rng: np.random.Generator, seconds: np.ndarray, sigma: float, correlation_time: float) -> np.ndarray:
    """First-order Gauss-Markov process at the times ``seconds`` (ascending).

    The process has the standard deviation ``sigma`` and the covariance ``sigma^2 exp(-|dt| / correlation_time)``; the
    steps follow from its exact discrete form, so the statistics do not depend on the sampling (Gelb, 1974).
    """
    t = np.asarray(seconds, dtype=float)
    w = rng.normal(size=t.size)
    if t.size == 0:
        return w
    if correlation_time <= 0.0:
        return sigma * w
    keep = np.exp(-np.diff(t) / correlation_time)
    drive = np.sqrt(1.0 - keep**2)
    out = np.empty(t.size)
    out[0] = w[0]
    for k in range(1, t.size):
        out[k] = keep[k - 1] * out[k - 1] + drive[k - 1] * w[k]
    return sigma * out


def smooth_noise(rng: np.random.Generator, seconds: np.ndarray, time: float, number: int = 1) -> np.ndarray:
    """``number`` independent smooth random processes (n, number) with the standard deviation one and the covariance ``(1 + x) exp(-x)``, ``x = |dt| / time``.

    It is white noise after two equal filters of the first order; in contrast to :func:`correlated_noise` it has a derivative.  The state is the value and its
    derivative, with the exact transition for any interval (Gelb, 1974).
    """
    t, b = np.asarray(seconds, dtype=float), 1.0 / time
    w = rng.normal(size=(t.size, 2, number))
    if t.size == 0:
        return w[:, 0]
    stationary = np.diag([1.0, b**2])
    state = np.sqrt(stationary) @ w[0]
    out = np.empty((t.size, number))
    out[0], last = state[0], None
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        if dt != last:
            step = np.exp(-b * dt) * np.array([[1.0 + b * dt, dt], [-(b**2) * dt, 1.0 - b * dt]])
            rest = stationary - step @ stationary @ step.T
            values, vectors = np.linalg.eigh(0.5 * (rest + rest.T))
            noise, last = vectors * np.sqrt(np.maximum(values, 0.0)), dt
        state = step @ state + noise @ w[k]
        out[k] = state[0]
    return out
