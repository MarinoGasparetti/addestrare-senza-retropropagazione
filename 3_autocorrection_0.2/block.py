"""Un blocco: x + attenzione(norma(x)), poi x + rete(norma(x)). Le somme lasciano passare ciò che c'era.
Con `memory` (lato, candidate, metà chiave) la rete è sostituita dalla memoria a righe; `values`: righe già fatte."""

from attention import Attention
from feed_forward import FeedForward
from layers import Norm
from memory import Memory


class Block:
    def __init__(self, chance, width, heads, context, kind, spread, memory=None, values=None):
        self.before = Norm(width, kind)
        self.attention = Attention(chance, width, heads, context, kind, spread)
        self.between = Norm(width, kind)
        self.forth = Memory(chance, width, *memory, kind, spread, values) if memory else FeedForward(chance, width, kind, spread)
        self.weights = self.before.weights + self.attention.weights + self.between.weights + self.forth.weights

    def forward(self, x):
        x = x + self.attention.forward(self.before.forward(x))
        return x + self.forth.forward(self.between.forward(x))

    def backward(self, slope):
        slope = slope + self.between.backward(self.forth.backward(slope))
        return slope + self.before.backward(self.attention.backward(slope))
