"""Prova a occhio: i buchi dell'esame riempiti dai due modelli salvati (libero e blocco), uno accanto all'altro.

Metà buchi a caso (qualità normale); metà dove il contesto lontano serve di più: quelli in cui vedere solo i vicini
(distanza 1–2) costa più bit che vedere tutto, in media fra i due modelli (nessun modello è favorito).

Servono output/encoder_libero.npz, output/encoder_blocco.npz, output/tokenizer.json.

    python3 -B look.py [quanti]        (quanti per tipo; 10 se non detto)
"""

import json
import sys

import numpy as np

import config
import data
import measure
from encoder import Encoder

MODELS = ("libero", "blocco")
NEAR = 2  # i vicini, per scegliere i buchi dove il lontano serve: solo per la scelta, non per il modello


def pieces():
    found = [b""] + [bytes([value]) for value in range(256)]
    for first, second in json.loads((config.OUTPUT / "tokenizer.json").read_text()):
        found.append(found[first] + found[second])
    return found


def text(names, tokens):
    return b"".join(names[token] for token in tokens).decode(errors="replace").replace("\n", " ⏎ ")


def word(names, token):
    return "«fine»" if token == 0 else f"«{names[token].decode(errors='replace').strip() or '␣'}»"


def load(mode):
    model = Encoder()
    with np.load(config.OUTPUT / f"encoder_{mode}.npz") as saved:
        for name in model.weights:
            model.weights[name] = saved[name]
    return model


def show(names, models, around, wanted, rows, title):
    print(f"\n=== {title}")
    side = config.SIDE
    for row in rows:
        print(f"\n…{text(names, around[row, :side])} ___ {text(names, around[row, side:])}…")
        line = f"  vero: {word(names, wanted[row])}"
        for mode, model in models.items():
            scores = model.forward(around[row:row + 1])[0][0]
            chance = np.exp(scores - scores.max())
            chance /= chance.sum()
            top = np.argsort(-chance)[:3]
            line += f"   {mode}: " + " ".join(f"{word(names, t)} {chance[t]:.0%}" for t in top)
        print(line)


def main():
    many = int(sys.argv[1]) if sys.argv[1:] else 10
    names = pieces()
    models = {mode: load(mode) for mode in MODELS}
    _, unseen = data.load()
    around, wanted = data.holes(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))
    places = data.offsets()
    near_only = np.broadcast_to(np.abs(places) > NEAR, around.shape)
    far_help = np.mean([measure.bits(model, around, wanted, near_only)[0] - measure.bits(model, around, wanted)[0]
                        for model in models.values()], 0)
    rng = np.random.default_rng(11)
    show(names, models, around, wanted, rng.choice(len(wanted), many, replace=False), "buchi a caso")
    show(names, models, around, wanted, np.argsort(-far_help)[:many],
         f"buchi dove il lontano serve di più (vedere solo i vicini 1–{NEAR} costa più bit)")
    for mode, model in models.items():
        lost, right = measure.bits(model, around, wanted)
        hard = np.argsort(-far_help)[:len(wanted) // 10]
        print(f"\n{mode}: tutti i buchi {lost.mean():.3f} bit {right.mean():.1%}; "
              f"il 10% dove il lontano serve di più {lost[hard].mean():.3f} bit {right[hard].mean():.1%}")


if __name__ == "__main__":
    main()
