"""La rete dopo l'attenzione: ogni posto per conto suo, allarga di 4, curva, stringe."""

from layers import Gelu, linear


class FeedForward:
    def __init__(self, chance, width, kind, spread, rank=0):
        self.steps = [linear(chance, width, 4 * width, kind, rank=rank), Gelu(), linear(chance, 4 * width, width, kind, spread, rank)]
        self.weights = [weight for step in self.steps for weight in step.weights]

    def forward(self, x):
        for step in self.steps:
            x = step.forward(x)
        return x

    def backward(self, slope):
        for step in reversed(self.steps):
            slope = step.backward(slope)
        return slope
