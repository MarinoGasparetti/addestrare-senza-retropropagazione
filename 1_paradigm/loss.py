"""L'errore: quanto era inatteso il token vero (entropia incrociata)."""

import numpy as np


def loss(scores, wanted):
    """(errore medio in nat, parte di token indovinati, pendenza rispetto ai punteggi)."""
    flat, wanted = scores.reshape(-1, scores.shape[-1]), wanted.ravel()
    rows = np.arange(len(wanted))
    chance = np.exp(flat - flat.max(1, keepdims=True))
    chance /= chance.sum(1, keepdims=True)
    error = -float(np.log(np.maximum(chance[rows, wanted], 1e-30)).mean())
    right = float((flat.argmax(1) == wanted).mean())
    chance[rows, wanted] -= 1
    return error, right, (chance / len(wanted)).reshape(scores.shape)
