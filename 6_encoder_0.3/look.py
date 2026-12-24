"""Prova di scrittura: il modello riempie un pezzo nascosto di una frase vera, un token alla volta.

A ogni passo il modello vota tutti i posti ancora nascosti e scrive quello di cui è più sicuro; poi rilegge e continua.
Si confrontano i modelli salvati (uno e pezzi) sugli stessi buchi; accanto, il testo vero.

Servono output/tokenizer.json e almeno uno fra output/encoder_uno.npz e output/encoder_pezzi.npz (usa quelli che ci sono).

    python3 -B look.py [quanti] [lunghezza] [seme]        (8 buchi da 6 token, seme 23, se non detto)

Stesso seme = stesse frasi e stessi buchi (confronto fra modelli); seme diverso = frasi nuove.
"""

import json
import sys

import numpy as np

import config
import data
from encoder import Encoder

MODELS = ("uno", "pezzi")


def pieces():
    found = [b""] + [bytes([value]) for value in range(256)]
    for first, second in json.loads(config.TOKENIZER.read_text()):
        found.append(found[first] + found[second])
    return found


def text(names, tokens):
    return b"".join(names[t] for t in tokens).decode(errors="replace").replace("\n", " ⏎ ")


def fill(model, read, hidden):
    """Riempie i posti nascosti uno alla volta, dal più sicuro. Ritorna la finestra scritta e la sicurezza media."""
    read, hidden, sure = read.copy(), hidden.copy(), []
    while hidden.any():
        scores = model.forward(read[None], hidden[None])
        chance = np.exp(scores - scores.max(-1, keepdims=True))
        chance /= chance.sum(-1, keepdims=True)
        places = np.flatnonzero(hidden)
        best = int(chance.max(-1).argmax())
        read[places[best]] = int(chance[best].argmax())
        hidden[places[best]] = False
        sure.append(chance[best].max())
    return read, float(np.mean(sure))


def main():
    many = int(sys.argv[1]) if sys.argv[1:] else 8
    length = int(sys.argv[2]) if sys.argv[2:] else 6
    seed = int(sys.argv[3]) if sys.argv[3:] else 23
    names = pieces()
    models = {mode: Encoder().load(config.OUTPUT / f"encoder_{mode}.npz") for mode in MODELS
              if (config.OUTPUT / f"encoder_{mode}.npz").exists()}
    _, unseen = data.load()
    read = data.windows(unseen, many, np.random.default_rng(seed))
    hidden = data.middle(many, length)
    start = config.SIDE - length // 2
    for row in range(many):
        before, after = text(names, read[row, :start]), text(names, read[row, start + length:])
        print(f"\n…{before} [___] {after}…")
        print(f"  {'vero':<7}[{text(names, read[row, start:start + length])}]")
        for mode, model in models.items():
            written, sure = fill(model, read[row], hidden[row])
            print(f"  {mode:<7}[{text(names, written[start:start + length])}]   (sicura {sure:.0%})")


if __name__ == "__main__":
    main()
