"""Attenzione a più teste che guarda in tutte e due le direzioni (encoder: tutta la finestra è già scritta).

    A = softmax(Q·Kᵀ / √h)      uscita = A·V, le teste affiancate, poi una matrice le mescola

La domanda Q nasce da ciò che c'è in ogni posto: ciò che cerca dipende dal testo (non è fissa come in encoder_0.2).
"""

import numpy as np

from layers import Linear


class Attention:
    def __init__(self, chance, width, heads, kind, spread):
        assert width % heads == 0, "la larghezza deve dividersi fra le teste"
        self.heads = heads
        self.into = Linear(chance, width, 3 * width, kind)  # Q, K e V in una matrice sola
        self.out = Linear(chance, width, width, kind, spread)
        self.weights = self.into.weights + self.out.weights

    def forward(self, x):
        many, long, width = x.shape
        size = width // self.heads
        each = self.into.forward(x).reshape(many, long, 3, self.heads, size).transpose(2, 0, 3, 1, 4)
        self.query, self.key, self.value = (np.ascontiguousarray(part) for part in each)
        self.scale = size ** -0.5
        score = self.query @ self.key.transpose(0, 1, 3, 2) * self.scale
        score = np.exp(score - score.max(-1, keepdims=True))
        self.share = score / score.sum(-1, keepdims=True)
        return self.out.forward((self.share @ self.value).transpose(0, 2, 1, 3).reshape(many, long, width))

    def backward(self, slope):
        many, long, width = slope.shape
        slope = np.ascontiguousarray(self.out.backward(slope).reshape(many, long, self.heads, -1).transpose(0, 2, 1, 3))
        value = self.share.transpose(0, 1, 3, 2) @ slope
        score = slope @ self.value.transpose(0, 1, 3, 2)
        score = self.share * (score - (score * self.share).sum(-1, keepdims=True)) * self.scale
        query, key = score @ self.key, score.transpose(0, 1, 3, 2) @ self.query
        each = np.stack([query, key, value], 2)
        return self.into.backward(each.transpose(0, 3, 2, 1, 4).reshape(many, long, 3 * width))
