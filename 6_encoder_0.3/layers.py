"""I pezzi elementari. Ognuno ha `forward`, che calcola, e `backward`, che riceve la pendenza dell'errore
rispetto a ciò che ha dato, accumula quella dei suoi pesi e restituisce quella rispetto a ciò che ha ricevuto.
"""

import numpy as np


class Weight:
    """Una matrice di pesi e la pendenza dell'errore rispetto a ognuno."""

    def __init__(self, value):
        self.value, self.slope = value, np.zeros_like(value)


class Linear:
    """y = x·W + b"""

    def __init__(self, chance, inputs, outputs, kind, spread=0.02):
        self.matrix = Weight(chance.normal(0, spread, (inputs, outputs)).astype(kind))
        self.bias = Weight(np.zeros(outputs, kind))
        self.weights = [self.matrix, self.bias]

    def forward(self, x):
        self.x = x.reshape(-1, x.shape[-1])
        return (self.x @ self.matrix.value + self.bias.value).reshape(*x.shape[:-1], -1)

    def backward(self, slope):
        flat = slope.reshape(-1, slope.shape[-1])
        self.matrix.slope += self.x.T @ flat
        self.bias.slope += flat.sum(0)
        return (flat @ self.matrix.value.T).reshape(*slope.shape[:-1], -1)


class Norm:
    """LayerNorm: ogni vettore portato a media 0 e ampiezza 1, poi riscalato con pesi imparati."""

    def __init__(self, width, kind):
        self.gain, self.bias = Weight(np.ones(width, kind)), Weight(np.zeros(width, kind))
        self.weights = [self.gain, self.bias]

    def forward(self, x):
        apart = x - x.mean(-1, keepdims=True)
        self.wide = np.sqrt((apart * apart).mean(-1, keepdims=True) + 1e-5)
        self.flat = apart / self.wide
        return self.flat * self.gain.value + self.bias.value

    def backward(self, slope):
        self.gain.slope += (slope * self.flat).sum((0, 1))
        self.bias.slope += slope.sum((0, 1))
        slope = slope * self.gain.value
        return (slope - slope.mean(-1, keepdims=True) - self.flat * (slope * self.flat).mean(-1, keepdims=True)) / self.wide


class Gelu:
    """La curva di GPT-2: ½x·(1 + tanh(√(2/π)·(x + 0,044715x³)))"""

    weights = []
    SCALE = (2 / 3.141592653589793) ** 0.5

    def forward(self, x):
        self.x, self.square = x, x * x
        self.bend = np.tanh(self.SCALE * x * (1 + 0.044715 * self.square))
        return 0.5 * x * (1 + self.bend)

    def backward(self, slope):
        steep = self.SCALE * (1 + 3 * 0.044715 * self.square)
        return slope * 0.5 * (1 + self.bend + self.x * (1 - self.bend * self.bend) * steep)
