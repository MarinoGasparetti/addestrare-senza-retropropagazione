"""Il testo, le finestre e i buchi (come encoder_0.3).

Una finestra = 2·SIDE + 1 token di seguito. Un buco = un pezzo di seguito nascosto: il modello lo deve riempire tutto.
    uno     il buco è il solo token di centro (come encoder_0.2)
    pezzi   il buco ha lunghezza a caso fra 1 e SIDE, in un punto a caso della finestra
"""

import numpy as np

import config

WINDOW = 2 * config.SIDE + 1


def windows(tokens, many, rng):
    start = rng.integers(0, len(tokens) - WINDOW, many)
    return tokens[start[:, None] + np.arange(WINDOW)].astype(np.int64)


def centre(many):
    hidden = np.zeros((many, WINDOW), bool)
    hidden[:, config.SIDE] = True
    return hidden


def pieces(many, rng):
    length = rng.integers(1, config.SIDE + 1, many)
    start = rng.integers(0, WINDOW - length + 1)
    places = np.arange(WINDOW)
    return (places >= start[:, None]) & (places < (start + length)[:, None])


def middle(many, length):
    """Un pezzo di lunghezza fissa attorno al centro (per l'esame)."""
    start = config.SIDE - length // 2
    hidden = np.zeros((many, WINDOW), bool)
    hidden[:, start:start + length] = True
    return hidden


def load():
    with np.load(config.TOKENS) as saved:
        return saved["seen"], saved["unseen"]


def rare(seen, vocabulary=config.VOCABULARY, common=config.COMMON):
    """Vero per i token fuori dai più frequenti che coprono `common` del testo; e la frequenza."""
    frequency = np.bincount(seen, minlength=vocabulary).astype(np.float64)
    order = np.argsort(-frequency)
    covered = np.cumsum(frequency[order]) / frequency.sum()
    found = np.ones(vocabulary, bool)
    found[order[:np.searchsorted(covered, common) + 1]] = False
    return found, frequency
