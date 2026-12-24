"""Le misure sull'esame (testo mai visto)."""

import numpy as np

from data import offsets
from hiding import block

DISTANCES = (1, 2, 3, 4, 8, 16)
BANDS = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16))  # fasce di distanza per dire dove guarda


def bits(model, around, wanted, hide=None):
    """Bit persi e giusto/sbagliato, per ogni buco."""
    scores = model.forward(around, hide)[0]
    shifted = scores - scores.max(1, keepdims=True)
    lost = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(wanted)), wanted]
    return lost / np.log(2), scores.argmax(1) == wanted


def short(model, around, wanted, rare):
    lost, right = bits(model, around, wanted)
    return {"bit": lost.mean(), "giusti": right.mean(), "bit rari": lost[rare].mean(), "giusti rari": right[rare].mean()}


def full(model, around, wanted, rare):
    found = short(model, around, wanted, rare)
    places = offsets(model.side)
    many = len(wanted)
    only = lambda keep: np.broadcast_to(~keep, (many, len(places)))
    found["solo sinistra"] = bits(model, around, wanted, only(places < 0))[0].mean()
    found["solo destra"] = bits(model, around, wanted, only(places > 0))[0].mean()
    found["distanza"] = {d: bits(model, around, wanted, np.broadcast_to(np.abs(places) == d, (many, len(places))))[0].mean()
                         - found["bit"] for d in DISTANCES}
    alpha = model.look(around)
    mass = (alpha / alpha.sum(1, keepdims=True)).mean(0)
    found["sguardo"] = {band: float(mass[(np.abs(places) >= band[0]) & (np.abs(places) <= band[1])].sum())
                        for band in BANDS}
    blocked = block(alpha, np.random.default_rng(7))
    found["col blocco"] = bits(model, around, wanted, blocked)[0].mean()
    return found
