"""Controlla che i quattro cambi siano scritti giusti, in pochi secondi. Se qualcosa non torna si ferma qui.

1. back (classico), con matrici piene e a rango basso: le pendenze sono quelle vere (spostando un peso alla volta).
2. dfa: il blocco in cima e la norma finale ricevono le pendenze vere (come back); i blocchi sotto no.
3. local: il blocco in cima come back; un blocco sotto ha le pendenze vere del suo errore locale e di nessun altro.
   local2: un blocco sotto ha le pendenze vere del suo errore locale più quello del blocco sopra.
4. La squadra di fili trova le stesse pendenze di un filo solo, in tutti e tre i modi.
5. Adafactor: tiene r + c numeri per matrice; un suo passo abbassa l'errore.

    python3 -B check.py
"""

import numpy as np

from loss import loss
from model import Transformer
from optimizer import Adafactor
from team import Team

SHIFT = 1e-5


def small(rank=0, only_forth=False):
    chance = np.random.default_rng(3)
    model = Transformer(11, 6, 8, 2, 3, seed=3, kind=np.float64, rank=rank, only_forth=only_forth)
    for weight in model.weights:  # lontano dalla partenza, dove quasi tutto è zero
        weight.value += chance.normal(0, 0.3, weight.value.shape)
    return model, chance.integers(0, 11, (3, 6)), chance.integers(0, 11, (3, 6))


def slopes(model, read, wanted, way):
    for weight in model.weights:
        weight.slope[...] = 0
    model.learn(read, wanted, way)
    return [weight.slope.copy() for weight in model.weights]


def numeric(model, weights, error):
    """Lo scarto massimo fra pendenze calcolate e vere, su 8 pesi a caso di ogni matrice data."""
    chance, worst = np.random.default_rng(5), 0.0
    for weight in weights:
        flat, slope = weight.value.reshape(-1), weight.slope.reshape(-1)
        for place in chance.choice(flat.size, min(8, flat.size), replace=False):
            kept = flat[place]
            flat[place] = kept + SHIFT
            above = error()
            flat[place] = kept - SHIFT
            below = error()
            flat[place] = kept
            worst = max(worst, abs((above - below) / (2 * SHIFT) - slope[place]))
    return worst


def main():
    worst = 0.0
    for rank, only_forth in ((0, False), (4, False), (4, True)):
        model, read, wanted = small(rank, only_forth)
        slopes(model, read, wanted, "back")
        worst = max(worst, numeric(model, model.weights[:-4], lambda: loss(model.forward(read), wanted)[0]))
    assert worst < 1e-7, f"back: pendenze sbagliate, scarto {worst:.1e}"

    model, read, wanted = small()
    true = slopes(model, read, wanted, "back")
    top = [model.weights.index(weight) for weight in model.blocks[-1].weights + model.last.weights]
    low = [model.weights.index(weight) for weight in model.blocks[0].weights]
    for way in ("dfa", "local", "local2"):
        found = slopes(model, read, wanted, way)
        assert all(np.allclose(found[place], true[place]) for place in top), f"{way}: il blocco in cima non ha le pendenze vere"
        assert not all(np.allclose(found[place], true[place]) for place in low), f"{way}: i blocchi sotto hanno le pendenze di back"
    slopes(model, read, wanted, "local")
    local = numeric(model, model.blocks[0].weights + model.heads[0].weights, lambda: model.local_errors(read, wanted)[0])
    assert local < 1e-7, f"local: pendenze del blocco sotto sbagliate, scarto {local:.1e}"
    slopes(model, read, wanted, "local2")
    shared = numeric(model, model.blocks[0].weights, lambda: sum(model.local_errors(read, wanted)[:2]))
    assert shared < 1e-7, f"local2: pendenze del blocco sotto sbagliate, scarto {shared:.1e}"

    for way in ("back", "dfa", "local", "local2"):
        alone = slopes(model, read, wanted, way)
        for weight in model.weights:
            weight.slope[...] = 0
        Team(model, 2).read(read, wanted, way)
        assert all(np.allclose(weight.slope, slope, atol=1e-12) for weight, slope in zip(model.weights, alone)), f"{way}: la squadra sbaglia"

    model, read, wanted = small()
    teacher, team = Adafactor(model.weights, 0.0, 1e9), Team(model, 2)
    expected = sum(w.value.shape[0] + w.value.shape[1] if w.value.ndim > 1 else w.value.size for w in model.weights)
    assert teacher.memory == expected, "adafactor: memoria sbagliata"
    before = loss(model.forward(read), wanted)[0]
    team.read(read, wanted)
    teacher.step(1e-3, team)
    after = loss(model.forward(read), wanted)[0]
    assert after < before, "adafactor: un passo non abbassa l'errore"
    print(f"controllo passato: back giusto con matrici piene e a rango basso (scarto {worst:.0e}); dfa e local danno "
          f"pendenze vere in cima e diverse sotto; local giusto sul suo errore (scarto {local:.0e}), local2 sul suo più quello sopra (scarto {shared:.0e}); squadra uguale al "
          f"filo solo nei tre modi; adafactor {teacher.memory} numeri invece di {2 * sum(w.value.size for w in model.weights)}, "
          f"errore {before:.4f} → {after:.4f}")


if __name__ == "__main__":
    main()
