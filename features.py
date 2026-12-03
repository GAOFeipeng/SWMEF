"""Reference tables and the 68-dimensional SWMEF representation for G.723.1."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np


_CHANNELS = range(3)
_PAIRS = tuple(combinations(_CHANNELS, 2))
_TAU = 5.0
_EPS = 1e-6


def _families():
    # A slot is 3 * frame offset + channel. Each family yields a cover/stego pair.
    yield _PAIRS, 1
    for d in (1, 2, 3, 4):
        yield [(i, 3 * d + j) for i, j in product(_CHANNELS, repeat=2)], 2
    yield [(0, 1, 2)], 1
    for d in (1, 2, 3, 4):
        yield [(i, 3 * d + j, 3 * d + k) for i in _CHANNELS for j, k in _PAIRS], 1
    for d in (1, 2, 3, 4):
        yield [(i, j, 3 * d + k) for i, j in _PAIRS for k in _CHANNELS], 1
    for d in (1, 2):
        yield [(i, 3 * d + j, 6 * d + k) for i, j, k in product(_CHANNELS, repeat=3)], 1


_FAMILIES = tuple(_families())
_FREQUENCY = (
    [(i,) for i in _CHANNELS]
    + [(i, j) for i in _CHANNELS for j in _CHANNELS if i != j]
    + [(i, 3 + j) for i in _CHANNELS for j in _CHANNELS]
)


def _clips(samples):
    x = np.asarray(samples)
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1] < 5 or x.shape[2] != 3:
        raise ValueError("Expected (number of clips, frames, 3), with at least five frames.")
    if x.dtype.kind not in "iu" or x.min() < 0 or x.max() > 255:
        raise ValueError("G.723.1 codeword indices must be integers in [0, 255].")
    return x.astype(np.uint8, copy=False)


def _events(clips, rule):
    """Pack the selected bytes into one key per valid window within each clip."""
    n = clips.shape[1] - max(rule) // 3
    keys = np.zeros((len(clips), n), dtype=np.int32)
    for slot in rule:
        offset, channel = divmod(slot, 3)
        keys <<= 8
        keys |= clips[:, offset:offset + n, channel]
    return keys


@dataclass
class _Weights:
    keys: np.ndarray
    values: np.ndarray

    def lookup(self, query):
        if self.keys.size == 0:
            return np.zeros(query.shape, dtype=np.float64)
        index = np.minimum(np.searchsorted(self.keys, query), self.keys.size - 1)
        return np.where(self.keys[index] == query, self.values[index], 0.0)


def _exclusive(keys, counts, other_keys):
    keep = ~np.isin(keys, other_keys, assume_unique=True)
    n = counts[keep]
    return _Weights(keys[keep], n / (n + _TAU))


def _probability(keys, counts, order):
    # For directed pairs, the first byte indexes the conditioning codeword.
    if order == 1:
        table = np.zeros(256)
        table[keys] = counts / (counts.sum() + _EPS)
    else:
        table = np.zeros((256, 256))
        table.ravel()[keys] = counts
        table /= table.sum(axis=1, keepdims=True) + _EPS
    return table.ravel()


@dataclass
class Reference:
    """Class-specific lookup tables for one embedding condition and clip length."""
    frames: int
    weights: dict
    probabilities: dict


def fit_reference(cover, stego):
    """Build fixed reference tables from two (clips, frames, 3) arrays in P."""
    cover, stego = _clips(cover), _clips(stego)
    if cover.shape[1] != stego.shape[1]:
        raise ValueError("Cover and stego reference clips must have the same length.")

    structural = {rule for family, _ in _FAMILIES for rule in family}
    weights, probabilities = {}, {}
    for rule in sorted(structural.union(_FREQUENCY)):
        c, nc = np.unique(_events(cover, rule), return_counts=True)
        s, ns = np.unique(_events(stego, rule), return_counts=True)
        if rule in structural:
            weights[rule] = (_exclusive(c, nc, s), _exclusive(s, ns, c))
        if rule in _FREQUENCY:
            probabilities[rule] = (_probability(c, nc, len(rule)),
                                   _probability(s, ns, len(rule)))
    return Reference(cover.shape[1], weights, probabilities)


def extract_features(reference, clips):
    """Return rows ordered as H (28), interleaved common/difference (36), U (4)."""
    clips = _clips(clips)
    if clips.shape[1] != reference.frames:
        raise ValueError("Query clip length must match the reference clip length.")

    output = np.zeros((len(clips), 68), dtype=np.float64)
    for start in range(0, len(clips), 256):
        batch = clips[start:start + 256]
        rows = output[start:start + len(batch)]
        for group, (family, multiplicity) in enumerate(_FAMILIES):
            # The last two families form U, after the frequency coordinates.
            col = 2 * group if group < 14 else 64 + 2 * (group - 14)
            for rule in family:
                events = _events(batch, rule)
                for y, table in enumerate(reference.weights[rule]):
                    rows[:, col + y] += multiplicity * table.lookup(events).sum(axis=1)
        for r, rule in enumerate(_FREQUENCY):
            events = _events(batch, rule)
            p0, p1 = reference.probabilities[rule]
            s0 = np.cumsum(p0[events], axis=1)[:, -1]
            s1 = np.cumsum(p1[events], axis=1)[:, -1]
            rows[:, 28 + 2 * r] = (s0 + s1) / np.sqrt(2.0)
            rows[:, 29 + 2 * r] = (s1 - s0) / np.sqrt(2.0)
    return output
