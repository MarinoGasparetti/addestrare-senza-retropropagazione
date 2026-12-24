"""Prova di scrittura: il modello riempie un pezzo nascosto di una frase vera, un token alla volta.

A ogni passo il modello vota tutti i posti ancora nascosti e scrive quello di cui è più sicuro; poi rilegge e continua.
Stessi buchi, due modi di pensare: 1 giro solo, e «da sé» (gira finché lo stato si calma; si dicono i giri medi).

Servono output/loop.npz e output/tokenizer.json.

    python3 -B look.py [quanti] [lunghezza]        (8 buchi da 6 token se non detto)
"""

import json
import sys

import numpy as np

import config
import data
from loop import Loop


def pieces():
    found = [b""] + [bytes([value]) for value in range(256)]
    for first, second in json.loads(config.TOKENIZER.read_text()):
        found.append(found[first] + found[second])
    return found


def text(names, tokens):
    return b"".join(names[t] for t in tokens).decode(errors="replace").replace("\n", " ⏎ ")


def fill(model, read, hidden, loops):
    """Riempie i posti nascosti uno alla volta, dal più sicuro. (finestra scritta, sicurezza media, giri medi)."""
    read, hidden, sure, turns = read.copy(), hidden.copy(), [], []
    while hidden.any():
        if loops is None:
            scores, used, _ = model.settle(read[None], hidden[None])
            turns.append(int(used[0]))
        else:
            scores = model.forward(read[None], hidden[None], loops=loops)
            turns.append(loops)
        chance = np.exp(scores - scores.max(-1, keepdims=True))
        chance /= chance.sum(-1, keepdims=True)
        places = np.flatnonzero(hidden)
        best = int(chance.max(-1).argmax())
        read[places[best]] = int(chance[best].argmax())
        hidden[places[best]] = False
        sure.append(chance[best].max())
    return read, float(np.mean(sure)), float(np.mean(turns))


def main():
    many = int(sys.argv[1]) if sys.argv[1:] else 8
    length = int(sys.argv[2]) if sys.argv[2:] else 6
    names = pieces()
    model = Loop().load(config.OUTPUT / "loop.npz")
    _, unseen = data.load()
    read = data.windows(unseen, many, np.random.default_rng(23))  # gli stessi buchi di encoder_0.3/look.py
    hidden = data.middle(many, length)
    start = config.SIDE - length // 2
    for row in range(many):
        before, after = text(names, read[row, :start]), text(names, read[row, start + length:])
        print(f"\n…{before} [___] {after}…")
        print(f"  {'vero':<7}[{text(names, read[row, start:start + length])}]")
        for name, loops in (("1 giro", 1), ("da sé", None)):
            written, sure, turns = fill(model, read[row], hidden[row], loops)
            print(f"  {name:<7}[{text(names, written[start:start + length])}]   (sicura {sure:.0%}, giri {turns:.1f})")


if __name__ == "__main__":
    main()
