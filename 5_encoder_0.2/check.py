"""Controlli: pendenze contro differenze finite (con e senza posti nascosti); il blocco nasconde ciò che è guardato."""

import numpy as np

from encoder import Encoder
from hiding import block


def slopes_gap(model, around, wanted, hide, rng):
    _, slopes = model.loss(around, wanted, hide)
    gap = 0.0
    for name, value in model.weights.items():
        for place in rng.choice(value.size, min(value.size, 12), replace=False):
            index = np.unravel_index(place, value.shape)
            keep = value[index]
            value[index] = keep + 1e-6
            up = model.loss(around, wanted, hide)[0]
            value[index] = keep - 1e-6
            down = model.loss(around, wanted, hide)[0]
            value[index] = keep
            gap = max(gap, abs((up - down) / 2e-6 - slopes[name][index]))
    return gap


def check():
    rng = np.random.default_rng(3)
    model = Encoder(vocabulary=23, side=3, width=6, inner=9, dtype=np.float64, seed=5)
    model.weights["near"] += rng.standard_normal(6) * 0.3
    around, wanted = rng.integers(0, 23, (7, 6)), rng.integers(0, 23, 7)
    hide = rng.random((7, 6)) < 0.4
    hide[0, :3] = True  # un lato tutto nascosto
    free, hidden = slopes_gap(model, around, wanted, None, rng), slopes_gap(model, around, wanted, hide, rng)
    alpha = model.look(around)
    blocked = block(alpha, np.random.default_rng(1))
    top = alpha.argmax(1)
    always_top = bool(blocked[np.arange(len(top)), top].all())
    ordered = all(alpha[row][blocked[row]].min() >= alpha[row][~blocked[row]].max() - 1e-12
                  for row in range(len(alpha)) if (~blocked[row]).any())
    passed = free < 1e-6 and hidden < 1e-6 and always_top and ordered
    print(f"controllo {'passato' if passed else 'FALLITO'}: pendenze scarto {free:.0e}, con posti nascosti {hidden:.0e}; "
          f"il blocco nasconde sempre il più guardato: {'sì' if always_top else 'NO'}, "
          f"e solo i più guardati: {'sì' if ordered else 'NO'}")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
