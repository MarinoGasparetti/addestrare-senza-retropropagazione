"""Un giro: x + attenzione(norma(x)), poi x + rete(norma(x)). Le somme lasciano passare ciò che c'era."""

from attention import Attention
from feed_forward import FeedForward
from layers import Norm


class Block:
    def __init__(self, chance, width, heads, kind, spread):
        self.before, self.attention = Norm(width, kind), Attention(chance, width, heads, kind, spread)
        self.between, self.forth = Norm(width, kind), FeedForward(chance, width, kind, spread)
        self.weights = self.before.weights + self.attention.weights + self.between.weights + self.forth.weights

    def forward(self, x):
        x = x + self.attention.forward(self.before.forward(x))
        return x + self.forth.forward(self.between.forward(x))

    def backward(self, slope):
        slope = slope + self.between.backward(self.forth.backward(slope))
        return slope + self.before.backward(self.attention.backward(slope))
