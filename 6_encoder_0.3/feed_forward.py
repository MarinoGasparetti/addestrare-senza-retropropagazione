"""La rete dopo l'attenzione: ogni posto per conto suo, allarga di 4, curva, stringe."""

from layers import Gelu, Linear


class FeedForward:
    def __init__(self, chance, width, kind, spread):
        self.steps = [Linear(chance, width, 4 * width, kind), Gelu(), Linear(chance, 4 * width, width, kind, spread)]
        self.weights = [weight for step in self.steps for weight in step.weights]

    def forward(self, x):
        for step in self.steps:
            x = step.forward(x)
        return x

    def backward(self, slope):
        for step in reversed(self.steps):
            slope = step.backward(slope)
        return slope
