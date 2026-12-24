"""Controllo: pendenze contro differenze finite, su un encoder minuscolo in float64, con un buco a pezzo."""

import numpy as np

from encoder import Encoder


def check():
    rng = np.random.default_rng(3)
    model = Encoder(vocabulary=13, window=7, width=8, heads=2, rounds=2, kind=np.float64, seed=5)
    for weight in model.weights:  # punto di partenza non banale
        weight.value += rng.normal(0, 0.3, weight.value.shape)
    read = rng.integers(0, 13, (3, 7))
    hidden = np.zeros((3, 7), bool)
    hidden[0, 2:5], hidden[1, 0], hidden[2, 6] = True, True, True
    model.zero()
    model.loss(read, hidden)
    gap = 0.0
    for weight in model.weights:
        for place in rng.choice(weight.value.size, min(weight.value.size, 6), replace=False):
            index = np.unravel_index(place, weight.value.shape)
            keep = weight.value[index]
            weight.value[index] = keep + 1e-6
            up = model.forward_loss(read, hidden)
            weight.value[index] = keep - 1e-6
            down = model.forward_loss(read, hidden)
            weight.value[index] = keep
            gap = max(gap, abs((up - down) / 2e-6 - weight.slope[index]))
    passed = gap < 1e-6
    print(f"controllo {'passato' if passed else 'FALLITO'}: pendenze contro numeri, scarto {gap:.0e}")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
