"""Le misure sull'esame (testo mai visto). Tutto a pezzi di CHUNK finestre, per la memoria."""

import numpy as np

import config
import data

LENGTHS = (1, 2, 4, 8, 16)  # buchi di lunghezza fissa al centro, per l'esame
DISTANCES = (1, 2, 4, 8, 16)


def lost(model, read, hidden, asked=None):
    """Bit persi e giusto/sbagliato per ogni posto chiesto (in fila, finestra per finestra)."""
    asked = hidden if asked is None else asked
    bits, right = [], []
    for start in range(0, len(read), config.CHUNK):
        part = slice(start, start + config.CHUNK)
        scores = model.forward(read[part], hidden[part], asked[part])
        wanted = read[part][asked[part]]
        shifted = scores - scores.max(-1, keepdims=True)
        bits.append((np.log(np.exp(shifted).sum(-1)) - shifted[np.arange(len(wanted)), wanted]) / np.log(2))
        right.append(scores.argmax(-1) == wanted)
    return np.concatenate(bits), np.concatenate(right)


def short(model, read, rare):
    """Il buco di un token al centro: bit, giusti, e sui token rari."""
    bits, right = lost(model, read, data.centre(len(read)))
    hard = rare[read[:, config.SIDE]]
    return {"bit": bits.mean(), "giusti": right.mean(), "bit rari": bits[hard].mean(), "giusti rari": right[hard].mean()}


def full(model, read, rare):
    found = short(model, read, rare)
    many, centre = len(read), data.centre(len(read))
    distance = np.abs(np.arange(data.WINDOW) - config.SIDE)
    found["pezzi"] = {length: lost(model, read, data.middle(many, length))[0].mean() for length in LENGTHS}
    found["distanza"] = {}
    for d in DISTANCES:
        hidden = centre | (distance == d)[None]
        found["distanza"][d] = lost(model, read, hidden, centre)[0].mean() - found["bit"]
    found["solo vicini"] = lost(model, read, centre | (distance > 2)[None], centre)[0].mean()
    found["senza vicini"] = lost(model, read, centre | ((distance >= 1) & (distance <= 2))[None], centre)[0].mean()
    return found
