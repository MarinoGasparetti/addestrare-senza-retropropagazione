"""Adam e il passo lungo la corsa."""

import numpy as np

import config


class Adam:
    def __init__(self, weights):
        self.first = {name: np.zeros_like(value) for name, value in weights.items()}
        self.second = {name: np.zeros_like(value) for name, value in weights.items()}
        self.turn = 0

    def step(self, weights, slopes, rate):
        self.turn += 1
        for name, slope in slopes.items():
            self.first[name] = 0.9 * self.first[name] + 0.1 * slope
            self.second[name] = 0.999 * self.second[name] + 0.001 * slope * slope
            first = self.first[name] / (1 - 0.9 ** self.turn)
            second = self.second[name] / (1 - 0.999 ** self.turn)
            weights[name] -= rate * first / (np.sqrt(second) + 1e-8)


def rate_at(step, steps):
    if step < config.WARMUP:
        return config.RATE * (step + 1) / config.WARMUP
    done = (step - config.WARMUP) / max(1, steps - config.WARMUP)
    return config.LOWEST + (config.RATE - config.LOWEST) * 0.5 * (1 + np.cos(np.pi * done))
