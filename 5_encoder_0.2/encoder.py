"""L'encoder: i token attorno al buco → un vettore → il voto di ogni token per il buco.

Lettura come il modo E di levels_0.1/encoder_0.2.py (il migliore: 4,140 bit): sinistra e destra separate; in ogni lato
il peso di un token lo decidono il token stesso e la sua posizione (attenzione verso il buco):
    α_i ∝ exp(token_i · a_lato + r_i)      lato = Σ α_i token_i      vettore = [sinistra ; destra]
Poi una rete (larghezza → interno → larghezza) e il voto dei token.

`hide` (buchi × posti, vero = nascosto): quei posti non esistono per il modello (niente peso, niente valore).
Un lato tutto nascosto vale zero.
"""

import numpy as np

import config


def softmax(z, axis):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


class Encoder:
    def __init__(self, vocabulary=config.VOCABULARY, side=config.SIDE, width=config.WIDTH, inner=config.INNER,
                 dtype=np.float32, seed=config.SEED):
        rng = np.random.default_rng(seed)
        normal = lambda *shape, spread: (rng.standard_normal(shape) * spread).astype(dtype)
        self.side, self.dtype = side, dtype
        self.weights = {
            "tokens": normal(vocabulary, width, spread=1.0),
            "ask": normal(2, width, spread=width ** -0.5),  # a: cosa cerca ogni lato
            "near": np.zeros(2 * side, dtype),  # r: quanto conta ogni posizione
            "w1": normal(2 * width, inner, spread=(2 * width) ** -0.5), "b1": np.zeros(inner, dtype),
            "w2": normal(inner, width, spread=inner ** -0.5), "b2": np.zeros(width, dtype),
            "out": normal(width, vocabulary, spread=width ** -0.5), "bias": np.zeros(vocabulary, dtype),
        }

    def sides(self):
        return [slice(0, self.side), slice(self.side, 2 * self.side)]

    def attention(self, seen, hide):
        """Il peso di ogni posto, per lato (ogni lato somma a 1, o a 0 se tutto nascosto). buchi × posti."""
        w, alpha = self.weights, np.zeros(seen.shape[:2], self.dtype)
        for lato, part in enumerate(self.sides()):
            score = seen[:, part] @ w["ask"][lato] + w["near"][part]
            if hide is None:
                alpha[:, part] = softmax(score, 1)
                continue
            gone = hide[:, part]
            score = np.where(gone, -np.inf, score)
            empty = gone.all(1, keepdims=True)
            alpha[:, part] = np.where(gone, 0, softmax(np.where(empty, 0, score), 1)) * ~empty
        return alpha

    def look(self, around, hide=None):
        """Solo i pesi: dove il modello guarda per ogni buco (serve a decidere cosa nascondere)."""
        return self.attention(self.weights["tokens"][around], hide)

    def forward(self, around, hide=None):
        w = self.weights
        seen = w["tokens"][around]
        alpha = self.attention(seen, hide)
        joined = np.concatenate([np.einsum("bi,bid->bd", alpha[:, part], seen[:, part]) for part in self.sides()], 1)
        inside = joined @ w["w1"] + w["b1"]
        active = np.maximum(inside, 0)
        meant = active @ w["w2"] + w["b2"]
        return meant @ w["out"] + w["bias"], (seen, alpha, joined, inside, active, meant)

    def loss(self, around, wanted, hide=None):
        """(errore in nat, pendenze)."""
        w, many = self.weights, len(wanted)
        scores, (seen, alpha, joined, inside, active, meant) = self.forward(around, hide)
        chances = softmax(scores, 1)
        error = float(-np.log(chances[np.arange(many), wanted] + 1e-30).mean())
        chances[np.arange(many), wanted] -= 1
        d_scores = chances / many
        slopes = {"out": meant.T @ d_scores, "bias": d_scores.sum(0)}
        d_meant = d_scores @ w["out"].T
        slopes["w2"], slopes["b2"] = active.T @ d_meant, d_meant.sum(0)
        d_inside = (d_meant @ w["w2"].T) * (inside > 0)
        slopes["w1"], slopes["b1"] = joined.T @ d_inside, d_inside.sum(0)
        d_joined = d_inside @ w["w1"].T
        width = seen.shape[2]
        d_seen = np.zeros_like(seen)
        slopes["ask"], slopes["near"] = np.zeros_like(w["ask"]), np.zeros_like(w["near"])
        for lato, part in enumerate(self.sides()):
            d_part = d_joined[:, lato * width:(lato + 1) * width]
            a = alpha[:, part]
            d_alpha = np.einsum("bd,bid->bi", d_part, seen[:, part])
            d_score = a * (d_alpha - (a * d_alpha).sum(1, keepdims=True))  # zero dove nascosto (a = 0)
            d_seen[:, part] = a[:, :, None] * d_part[:, None] + d_score[:, :, None] * w["ask"][lato]
            slopes["ask"][lato] = np.einsum("bi,bid->d", d_score, seen[:, part])
            slopes["near"][part] = d_score.sum(0)
        slopes["tokens"] = np.zeros_like(w["tokens"])
        np.add.at(slopes["tokens"], around, d_seen)
        return error, slopes

    def save(self, path):
        np.savez(path, **self.weights)
