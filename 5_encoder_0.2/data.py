"""Il testo e i buchi: un token nascosto, i token attorno con la loro posizione."""

import numpy as np

import config


def offsets(side=config.SIDE):
    """Posizione rispetto al buco: −side … −1, 1 … side."""
    return np.concatenate([np.arange(-side, 0), np.arange(1, side + 1)])


def holes(tokens, many, rng, side=config.SIDE):
    """`many` buchi a caso: (token attorno, token nascosto)."""
    centre = rng.integers(side, len(tokens) - side, many)
    return tokens[centre[:, None] + offsets(side)].astype(np.int64), tokens[centre].astype(np.int64)


def load():
    """(testo visto, testo mai visto)."""
    with np.load(config.TOKENS) as saved:
        return saved["seen"], saved["unseen"]


def rare(seen, vocabulary=config.VOCABULARY, common=config.COMMON):
    """Vero per i token fuori dai più frequenti che coprono `common` del testo."""
    frequency = np.bincount(seen, minlength=vocabulary).astype(np.float64)
    order = np.argsort(-frequency)
    covered = np.cumsum(frequency[order]) / frequency.sum()
    found = np.ones(vocabulary, bool)
    found[order[:np.searchsorted(covered, common) + 1]] = False
    return found, frequency
