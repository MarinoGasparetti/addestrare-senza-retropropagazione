"""Adam, con la correzione tagliata a grandezza CLIP, e il passo lungo la corsa."""

import numpy as np

import config


class Adam:
    def __init__(self, weights):
        self.weights = weights
        self.first = [np.zeros_like(w.value) for w in weights]
        self.second = [np.zeros_like(w.value) for w in weights]
        self.turn = 0

    def step(self, rate):
        self.turn += 1
        size = np.sqrt(sum(float((w.slope * w.slope).sum()) for w in self.weights))
        cut = min(1.0, config.CLIP / (size + 1e-12))
        for w, first, second in zip(self.weights, self.first, self.second):
            slope = w.slope * cut
            first *= 0.9
            first += 0.1 * slope
            second *= 0.999
            second += 0.001 * slope * slope
            w.value -= rate * (first / (1 - 0.9 ** self.turn)) / (np.sqrt(second / (1 - 0.999 ** self.turn)) + 1e-8)


def rate_at(step, steps):
    if step < config.WARMUP:
        return config.RATE * (step + 1) / config.WARMUP
    done = (step - config.WARMUP) / max(1, steps - config.WARMUP)
    return config.LOWEST + (config.RATE - config.LOWEST) * 0.5 * (1 + np.cos(np.pi * done))
