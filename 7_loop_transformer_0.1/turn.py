"""Un giro del loop: lo stesso a ogni ripetizione, stessi pesi.

    z      = stato + domanda                 la domanda (il testo con i buchi) rientra a ogni giro: non si perde
    stato' = stato + Δ(z)                    Δ = ciò che il blocco aggiunge (attenzione in due direzioni + rete)

La domanda entra in ogni giro ma non si accumula nello stato: lo stato porta solo ciò che i giri hanno trovato.
Niente norme sul flusso (provate: con norme e unione a matrice non imparava, vedi le note).
`twin` fa un gemello che usa gli stessi pesi ma tiene la sua memoria dei conti (serve per tornare indietro giro per giro).
"""

import copy

from block import Block


class Turn:
    def __init__(self, chance, width, heads, kind, spread):
        self.block = Block(chance, width, heads, kind, spread)
        self.weights = self.block.weights

    def forward(self, state, given):
        z = state + given
        return state + self.block.forward(z) - z

    def backward(self, slope):
        """Pendenza → (verso lo stato di prima, verso la domanda)."""
        through = self.block.backward(slope) - slope  # pendenza di Δ rispetto a z
        return slope + through, through

    def twin(self):
        return copy.deepcopy(self, {id(weight): weight for weight in self.weights})
