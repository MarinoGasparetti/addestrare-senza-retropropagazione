"""Le misure sull'esame (testo mai visto). Tutto a pezzi di CHUNK finestre, per la memoria.

`loops` = numero di giri fissato; `loops=None` = il modello si ferma da sé (settle): allora si contano anche i giri.
"""

import numpy as np

import config
import data

LENGTHS = (1, 2, 4, 8, 16)  # buchi di lunghezza fissa al centro, per l'esame
DISTANCES = (1, 2, 4, 8, 16)
FIXED = (1, 2, 4, 8, 16, 32, 64)  # giri fissati, per vedere se pensare di più aiuta (in addestramento: ~4)


def lost(model, read, hidden, asked=None, loops=config.LOOPS):
    """Bit persi e giusto/sbagliato per ogni posto chiesto (in fila); giri fatti da ogni finestra; cambio per giro."""
    asked = hidden if asked is None else asked
    bits, right, used, changes = [], [], [], []
    for start in range(0, len(read), config.CHUNK):
        part = slice(start, start + config.CHUNK)
        if loops is None:
            scores, turns, change = model.settle(read[part], hidden[part], asked[part])
            changes.append(change)
        else:
            scores, turns = model.forward(read[part], hidden[part], asked[part], loops=loops), np.full(len(read[part]), loops)
        wanted = read[part][asked[part]]
        shifted = scores - scores.max(-1, keepdims=True)
        bits.append((np.log(np.exp(shifted).sum(-1)) - shifted[np.arange(len(wanted)), wanted]) / np.log(2))
        right.append(scores.argmax(-1) == wanted)
        used.append(turns)
    return np.concatenate(bits), np.concatenate(right), np.concatenate(used), changes


def short(model, read, rare, loops=config.LOOPS):
    """Il buco di un token al centro: bit, giusti, e sui token rari."""
    bits, right, _, _ = lost(model, read, data.centre(len(read)), loops=loops)
    hard = rare[read[:, config.SIDE]]
    return {"bit": bits.mean(), "giusti": right.mean(), "bit rari": bits[hard].mean(), "giusti rari": right[hard].mean()}


def full(model, read, rare):
    """Come encoder_0.3 (a LOOPS giri), più: giri fissati, e il modello che si ferma da sé."""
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
    few = read[:config.FINAL]
    found["giri fissi"] = {loops: {length: lost(model, few, data.middle(len(few), length), loops=loops)[0].mean()
                                   for length in (1, 8, 16)} for loops in FIXED}
    found["da sé"] = {}
    for length in LENGTHS:
        bits, right, used, changes = lost(model, few, data.middle(len(few), length), loops=None)
        longest = max(len(c) for c in changes)
        curve = np.nanmean([c + [np.nan] * (longest - len(c)) for c in changes], 0)
        found["da sé"][length] = {"bit": bits.mean(), "giusti": right.mean(), "giri": used.mean(),
                                  "giri max": int(used.max()), "cambio": curve}
    return found
