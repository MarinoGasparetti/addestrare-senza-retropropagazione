"""Controllo: pendenze contro differenze finite, su un loop minuscolo in float64 (3 giri, ritorno da tutti e 3),
con un buco a pezzo. Poi: i gemelli usano davvero gli stessi pesi; il ritorno corto (2 giri su 3) gira."""

import numpy as np

from loop import Loop


def check():
    rng = np.random.default_rng(3)
    model = Loop(vocabulary=13, window=7, width=8, heads=2, kind=np.float64, seed=5)
    for weight in model.weights:  # punto di partenza non banale
        weight.value += rng.normal(0, 0.3, weight.value.shape)
    read = rng.integers(0, 13, (3, 7))
    hidden = np.zeros((3, 7), bool)
    hidden[0, 2:5], hidden[1, 0], hidden[2, 6] = True, True, True
    model.zero()
    model.loss(read, hidden, loops=3, back=3)
    gap = 0.0
    for weight in model.weights:
        for place in rng.choice(weight.value.size, min(weight.value.size, 6), replace=False):
            index = np.unravel_index(place, weight.value.shape)
            keep = weight.value[index]
            weight.value[index] = keep + 1e-6
            up = model.forward_loss(read, hidden, loops=3)
            weight.value[index] = keep - 1e-6
            down = model.forward_loss(read, hidden, loops=3)
            weight.value[index] = keep
            gap = max(gap, abs((up - down) / 2e-6 - weight.slope[index]))
    shared = all(a is b for twin in [model.spare] + model.copies for a, b in zip(twin.weights, model.turn.weights))
    model.zero()
    model.loss(read, hidden, loops=3, back=2)
    short = all(np.isfinite(weight.slope).all() for weight in model.weights)
    scores, used, _ = model.settle(read, hidden, most=50)
    passed = gap < 1e-6 and shared and short and np.isfinite(scores).all()
    print(f"controllo {'passato' if passed else 'FALLITO'}: pendenze contro numeri, scarto {gap:.0e}; gemelli sugli "
          f"stessi pesi: {'sì' if shared else 'NO'}; ritorno corto: {'sì' if short else 'NO'}; "
          f"fermata da sé: giri {used.tolist()}")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
