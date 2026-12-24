"""Il blocco delle comodità: si nasconde proprio ciò su cui il modello si appoggia.

Per ogni buco: si guarda dove il modello guarda (i pesi dell'attenzione), si prende a caso una parte u fra 0 e 1, e si
nascondono i posti più guardati, dal più guardato in giù, finché coprono almeno u dello sguardo (almeno uno).
Nessun numero fisso: quanto nascondere lo decide il caso, cosa nascondere lo decidono le abitudini del modello.
Se si appoggia ai vicini, perde i vicini; se poi si appoggia a 5 posti, perde quelli.
"""

import numpy as np


def block(alpha, rng):
    """alpha: buchi × posti (ogni lato somma a 1). Ritorna hide: buchi × posti, vero = nascosto."""
    many, places = alpha.shape
    mass = alpha / alpha.sum(1, keepdims=True)
    order = np.argsort(-mass, 1)
    ranked = np.take_along_axis(mass, order, 1)
    before = np.cumsum(ranked, 1) - ranked  # sguardo già coperto prima di ogni posto
    wanted = rng.random((many, 1))
    hide_ranked = before < wanted  # il primo sempre (before = 0), poi finché non si copre u
    hide = np.zeros((many, places), bool)
    np.put_along_axis(hide, order, hide_ranked, 1)
    return hide
