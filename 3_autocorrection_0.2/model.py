"""Il Transformer intero (GPT): token e posti → blocchi → un punteggio per ogni token che può seguire.

La matrice che legge i token è la stessa che dà i punteggi in uscita. Si impara con la retropropagazione classica.
`memory` = (lato, candidate, metà chiave): nel penultimo blocco la rete diventa la memoria a righe (memory.py).
`values`: righe già fatte (per i fili gemelli: le righe sono 2 GB, non si rifanno).
Senza `memory` è il classico di `paradigm`, numero per numero.
"""

import numpy as np

from block import Block
from layers import Norm, Weight
from loss import loss


class Transformer:
    def __init__(self, vocabulary, context, width, heads, layers, seed, kind=np.float32, memory=None, values=None):
        self.shape, self.memory = (vocabulary, context, width, heads, layers), memory
        chance = np.random.default_rng(seed)
        self.tokens = Weight(chance.normal(0, 0.02, (vocabulary, width)).astype(kind))
        self.places = Weight(chance.normal(0, 0.02, (context, width)).astype(kind))
        spread = 0.02 / (2 * layers) ** 0.5  # ogni blocco somma due volte: si parte più piccoli
        self.at = layers - 2 if memory else None  # il blocco con la memoria
        self.blocks = [Block(chance, width, heads, context, kind, spread, *((memory, values) if place == self.at else ()))
                       for place in range(layers)]
        self.last = Norm(width, kind)
        self.heads = [Norm(width, kind) for _ in range(layers - 1)]  # come in paradigm: stessi pesi, stessa partenza
        self.weights = [self.tokens, self.places] + [weight for block in self.blocks for weight in block.weights] + self.last.weights
        self.weights += [weight for head in self.heads for weight in head.weights]

    @property
    def rows(self):
        """La memoria a righe, o None."""
        return None if self.at is None else self.blocks[self.at].forth

    def twin(self):
        """Un altro modello sugli stessi pesi (righe comprese), con pendenze sue: per un altro filo."""
        values = None if self.rows is None else self.rows.values
        other = Transformer(*self.shape, seed=0, kind=self.tokens.value.dtype, memory=self.memory, values=values)
        for mine, its in zip(self.weights, other.weights):
            its.value = mine.value
        if self.rows is not None:
            other.rows.search = self.rows.search
        return other

    @property
    def size(self):
        """Parametri del nucleo che servono a scrivere (senza le righe e senza le norme non usate)."""
        return sum(weight.value.size for weight in self.weights) - sum(head.gain.value.size * 2 for head in self.heads)

    def forward(self, read):
        """`read`: gruppo × posti. Restituisce gruppo × posti × vocabolario."""
        self.read = read
        x = self.tokens.value[read] + self.places.value[:read.shape[1]]
        for block in self.blocks:
            x = block.forward(x)
        self.x = self.last.forward(x)
        return (self.x.reshape(-1, self.x.shape[-1]) @ self.tokens.value.T).reshape(*x.shape[:-1], -1)

    def backward(self, slope):
        flat = slope.reshape(-1, slope.shape[-1])
        self.tokens.slope += flat.T @ self.x.reshape(-1, self.x.shape[-1])
        slope = self.last.backward((flat @ self.tokens.value).reshape(self.x.shape))
        for block in reversed(self.blocks):
            slope = block.backward(slope)
        np.add.at(self.tokens.slope, self.read.ravel(), slope.reshape(-1, slope.shape[-1]))
        self.places.slope[:slope.shape[1]] += slope.sum(0)

    def learn(self, read, wanted, way="back", share=1.0):
        """Un giro avanti e le pendenze. Restituisce (errore in nat, indovinati)."""
        error, right, slope = loss(self.forward(read), wanted)
        self.backward(slope * share)
        return error, right

    def save(self, path):
        rows = {} if self.rows is None else {"rows": self.rows.values}
        np.savez(path, shape=self.shape, memory=self.memory or (), **rows,
                 **{f"w{place}": weight.value for place, weight in enumerate(self.weights)})

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            memory = tuple(saved["memory"].tolist()) or None
            model = cls(*saved["shape"].tolist(), seed=0, memory=memory)
            for place, weight in enumerate(model.weights):
                weight.value[...] = saved[f"w{place}"]
            if memory:
                model.rows.values[...] = saved["rows"]
        return model
