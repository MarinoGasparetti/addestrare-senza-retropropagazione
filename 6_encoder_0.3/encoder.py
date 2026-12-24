"""L'encoder 0.3: la finestra (con i posti nascosti) → due giri di attenzione → il voto di ogni posto nascosto.

    x = token (o «buco» se nascosto) + posto
    x = giro(giro(x))                       ogni posto guarda tutta la finestra, con domande nate dal testo
    voto = uscita(norma(x)) solo nei posti nascosti

I token nascosti non si vedono: al loro posto c'è un solo vettore «buco», uguale per tutti (imparato).
"""

import numpy as np

import config
from block import Block
from data import WINDOW
from layers import Linear, Norm, Weight


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class Encoder:
    def __init__(self, vocabulary=config.VOCABULARY, window=WINDOW, width=config.WIDTH, heads=config.HEADS,
                 rounds=config.ROUNDS, kind=np.float32, seed=config.SEED):
        chance = np.random.default_rng(seed)
        spread = 0.02 / (2 * rounds) ** 0.5  # ciò che entra nelle somme parte piccolo
        self.tokens = Weight(chance.normal(0, 0.02, (vocabulary, width)).astype(kind))
        self.hole = Weight(chance.normal(0, 0.02, width).astype(kind))
        self.places = Weight(chance.normal(0, 0.02, (window, width)).astype(kind))
        self.blocks = [Block(chance, width, heads, kind, spread) for _ in range(rounds)]
        self.last, self.head = Norm(width, kind), Linear(chance, width, vocabulary, kind)
        self.weights = [self.tokens, self.hole, self.places] + [w for b in self.blocks for w in b.weights] \
            + self.last.weights + self.head.weights

    def forward(self, read, hidden, asked=None):
        """read: finestre × posti (token); hidden: finestre × posti (vero = nascosto); asked: i posti da votare
        (se non detto, tutti i nascosti). Voti dei posti chiesti, in fila."""
        asked = hidden if asked is None else asked
        self.read, self.hidden, self.asked = read, hidden, asked
        x = np.where(hidden[..., None], self.hole.value, self.tokens.value[read]) + self.places.value
        for block in self.blocks:
            x = block.forward(x)
        return self.head.forward(self.last.forward(x)[asked])

    def backward(self, slope):
        many, long = self.read.shape
        flat = self.head.backward(slope)
        full = np.zeros((many, long, flat.shape[1]), flat.dtype)
        full[self.asked] = flat
        x = self.last.backward(full)
        for block in reversed(self.blocks):
            x = block.backward(x)
        self.places.slope += x.sum(0)
        self.hole.slope += x[self.hidden].sum(0)
        np.add.at(self.tokens.slope, self.read[~self.hidden], x[~self.hidden])

    def loss(self, read, hidden):
        """Errore medio (nat) sui token nascosti; accumula le pendenze."""
        scores = self.forward(read, hidden)
        wanted = read[hidden]
        chances = softmax(scores)
        error = float(-np.log(chances[np.arange(len(wanted)), wanted] + 1e-30).mean())
        chances[np.arange(len(wanted)), wanted] -= 1
        self.backward(chances / len(wanted))
        return error

    def forward_loss(self, read, hidden):
        """Solo l'errore, senza toccare le pendenze."""
        scores = self.forward(read, hidden)
        wanted = read[hidden]
        shifted = scores - scores.max(-1, keepdims=True)
        return float((np.log(np.exp(shifted).sum(-1)) - shifted[np.arange(len(wanted)), wanted]).mean())

    def zero(self):
        for weight in self.weights:
            weight.slope[...] = 0

    def save(self, path):
        np.savez(path, *[weight.value for weight in self.weights])

    def load(self, path):
        with np.load(path) as saved:
            for place, weight in enumerate(self.weights):
                weight.value[...] = saved[f"arr_{place}"]
        return self
