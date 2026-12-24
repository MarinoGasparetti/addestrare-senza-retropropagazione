"""Attenzione a più teste, che guarda solo indietro.

    A = softmax(Q·Kᵀ / √h)      ciò che sta dopo vale −∞ prima della softmax
    uscita = A·V                le teste affiancate, poi una matrice le mescola
"""

import numpy as np

from layers import linear


class Attention:
    def __init__(self, chance, width, heads, context, kind, spread, rank=0):
        assert width % heads == 0, "la larghezza deve dividersi fra le teste"
        self.heads = heads
        self.into = linear(chance, width, 3 * width, kind, rank=rank)  # Q, K e V in una matrice sola
        self.out = linear(chance, width, width, kind, spread, rank)
        self.after = np.triu(np.full((context, context), -np.inf, kind), 1)
        self.weights = self.into.weights + self.out.weights

    def forward(self, x):
        many, long, width = x.shape
        size = width // self.heads
        each = self.into.forward(x).reshape(many, long, 3, self.heads, size).transpose(2, 0, 3, 1, 4)
        self.query, self.key, self.value = (np.ascontiguousarray(part) for part in each)
        self.scale = size ** -0.5
        score = self.query @ self.key.transpose(0, 1, 3, 2) * self.scale + self.after[:long, :long]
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
        each = np.stack([query, key, value], 2)  # gruppo × testa × (Q, K, V) × posto × numeri
        return self.into.backward(each.transpose(0, 3, 2, 1, 4).reshape(many, long, 3 * width))
