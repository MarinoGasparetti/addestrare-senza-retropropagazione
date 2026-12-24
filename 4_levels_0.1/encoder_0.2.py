"""Encoder 0.2: prima di rimettere i codici, l'encoder deve dimostrare di usare l'ordine delle parole.

Compito come 0.1: si nasconde un token, il modello legge 16 + 16 token attorno e vota cosa va nel buco. Niente codici
(solo il modo continuo): si cambia SOLO come i 32 token attorno diventano un vettore. Tutto il resto è uguale.

    A  media (come 0.1: ogni token ritoccato dalla sua posizione, poi media) — riferimento
    B  pesatura per distanza: α_i ∝ exp(−|i|/τ), τ imparato
    C  sinistra e destra separate: [media sinistra ; media destra]
    D  sinistra e destra separate, ognuna pesata per distanza (τ suo, imparato)
    E  come D, ma il peso lo decide anche il token: α_i ∝ exp(token_i · a + r_i), per lato (attenzione verso il buco)
    F  ogni posizione ha i suoi pesi: Σ_i token_i · M_i (rete a finestra, Bengio 2003)

Nessuna regola scritta a mano: τ, a, r, M li impara il modello.

Misure, su testo italiano vero mai visto: bit, token giusti; bit e giusti sui token rari (quelli fuori dai più
frequenti che coprono il 90% del testo); quanto si perde nascondendo i token a distanza d; solo sinistra, solo destra.
Riferimento: i bit della sola frequenza dei token (senza leggere niente).

    python3 -B encoder_0.2.py controllo
    python3 -B encoder_0.2.py [passi] D E ...       (senza lettere: tutti)
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # regola dei 4 fili

import numpy as np

VOCABULARY = 4096
SIDE = 16
WIDTH = 128
INNER = 512
BATCH = 256
STEPS = 20000
WARMUP = 200
RATE = 1e-3
LOWEST = 1e-4
MARKS = 10
EXAM = 8192
COMMON = 0.90  # i token più frequenti che coprono questa parte del testo; gli altri sono «rari»
SEED = 1
MODES = "ABCDEF"

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
TOKENS = OUTPUT / "tokens.npz"
OFFSETS = np.concatenate([np.arange(-SIDE, 0), np.arange(1, SIDE + 1)])  # posizione rispetto al buco


def holes(tokens, many, rng, side=SIDE):
    centre = rng.integers(side, len(tokens) - side, many)
    around = np.concatenate([np.arange(-side, 0), np.arange(1, side + 1)])
    return tokens[centre[:, None] + around].astype(np.int64), tokens[centre].astype(np.int64)


def softmax(z, axis):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)


class Encoder:
    def __init__(self, mode, vocabulary=VOCABULARY, side=SIDE, width=WIDTH, inner=INNER, dtype=np.float32, seed=SEED):
        rng = np.random.default_rng(seed)
        normal = lambda *shape, spread: (rng.standard_normal(shape) * spread).astype(dtype)
        self.mode, self.side, self.dtype = mode, side, dtype
        self.distance = np.abs(np.concatenate([np.arange(-side, 0), np.arange(1, side + 1)])).astype(dtype)
        joined = 2 * width if mode in "CDE" else width  # i due lati restano separati
        w = {"tokens": normal(vocabulary, width, spread=1.0)}
        if mode == "A":
            w["places"] = 1.0 + normal(2 * side, width, spread=0.1)
        if mode in "BD":
            w["reach"] = np.zeros(2 if mode == "D" else 1, dtype)  # log τ (per lato in D); parte da τ = 1
        if mode == "E":
            w["ask"] = normal(2, width, spread=width ** -0.5)  # a, per lato
            w["near"] = np.zeros(2 * side, dtype)  # r_i
        if mode == "F":
            w["each"] = normal(2 * side, width, width, spread=(2 * side * width) ** -0.5)
        w.update({"w1": normal(joined, inner, spread=joined ** -0.5), "b1": np.zeros(inner, dtype),
                  "w2": normal(inner, width, spread=inner ** -0.5), "b2": np.zeros(width, dtype),
                  "out": normal(width, vocabulary, spread=width ** -0.5), "bias": np.zeros(vocabulary, dtype)})
        self.weights = w

    def gather(self, around, hide):
        """I 32 token attorno → un vettore. hide: posti nascosti (vettore zero; in E esclusi dal peso)."""
        w, mode, side = self.weights, self.mode, self.side
        seen = w["tokens"][around]
        if hide is not None:
            seen = seen * (~hide)[None, :, None]
        if mode == "A":
            return (seen * w["places"]).mean(1), (seen,)
        if mode == "C":
            return np.concatenate([seen[:, :side].mean(1), seen[:, side:].mean(1)], 1), (seen,)
        if mode in "BD":
            parts = [slice(0, 2 * side)] if mode == "B" else [slice(0, side), slice(side, 2 * side)]
            alphas, joined = [], []
            for part, reach in zip(parts, w["reach"]):
                alpha = softmax(-self.distance[part] * np.exp(-reach), 0)
                alphas.append(alpha)
                joined.append(np.einsum("i,bid->bd", alpha, seen[:, part]))
            return np.concatenate(joined, 1), (seen, alphas)
        if mode == "E":
            alphas, joined = [], []
            for lato, part in enumerate([slice(0, side), slice(side, 2 * side)]):
                score = seen[:, part] @ w["ask"][lato] + w["near"][part]
                if hide is not None:
                    score = np.where(hide[part][None], -np.inf, score)
                alpha = np.nan_to_num(softmax(np.where(np.isinf(score).all(1, keepdims=True), 0, score), 1)
                                      * ~np.isinf(score))
                alphas.append(alpha)
                joined.append(np.einsum("bi,bid->bd", alpha, seen[:, part]))
            return np.concatenate(joined, 1), (seen, alphas)
        flat = seen.reshape(len(seen), -1)  # F: una matrice sola, posti uno dopo l'altro
        return flat @ w["each"].reshape(flat.shape[1], -1), (seen,)

    def gather_back(self, around, d_joined, kept, slopes):
        w, mode, side = self.weights, self.mode, self.side
        seen = kept[0]
        if mode == "A":
            d_seen = d_joined[:, None] * w["places"] / seen.shape[1]
            slopes["places"] = (d_joined[:, None] * seen).sum(0) / seen.shape[1]
        elif mode == "C":
            width = seen.shape[2]
            d_seen = np.concatenate([np.repeat(d_joined[:, None, :width], side, 1),
                                     np.repeat(d_joined[:, None, width:], side, 1)], 1) / side
        elif mode in "BD":
            parts = [slice(0, 2 * side)] if mode == "B" else [slice(0, side), slice(side, 2 * side)]
            width, d_seen, slopes["reach"] = seen.shape[2], np.zeros_like(seen), np.zeros_like(w["reach"])
            for lato, (part, reach, alpha) in enumerate(zip(parts, w["reach"], kept[1])):
                d_part = d_joined[:, lato * width:(lato + 1) * width]
                d_seen[:, part] = alpha[None, :, None] * d_part[:, None]
                d_alpha = np.einsum("bd,bid->i", d_part, seen[:, part])
                d_score = alpha * (d_alpha - (alpha * d_alpha).sum())
                slopes["reach"][lato] = (d_score * self.distance[part] * np.exp(-reach)).sum()
        elif mode == "E":
            width, d_seen = seen.shape[2], np.zeros_like(seen)
            slopes["ask"], slopes["near"] = np.zeros_like(w["ask"]), np.zeros_like(w["near"])
            for lato, (part, alpha) in enumerate(zip([slice(0, side), slice(side, 2 * side)], kept[1])):
                d_part = d_joined[:, lato * width:(lato + 1) * width]
                d_alpha = np.einsum("bd,bid->bi", d_part, seen[:, part])
                d_score = alpha * (d_alpha - (alpha * d_alpha).sum(1, keepdims=True))
                d_seen[:, part] = alpha[:, :, None] * d_part[:, None] + d_score[:, :, None] * w["ask"][lato]
                slopes["ask"][lato] = np.einsum("bi,bid->d", d_score, seen[:, part])
                slopes["near"][part] = d_score.sum(0)
        else:  # F
            each = w["each"].reshape(-1, w["each"].shape[2])
            d_seen = (d_joined @ each.T).reshape(seen.shape)
            slopes["each"] = (seen.reshape(len(seen), -1).T @ d_joined).reshape(w["each"].shape)
        slopes["tokens"] = np.zeros_like(w["tokens"])
        np.add.at(slopes["tokens"], around, d_seen)

    def forward(self, around, hide=None):
        w = self.weights
        joined, kept = self.gather(around, hide)
        inside = joined @ w["w1"] + w["b1"]
        active = np.maximum(inside, 0)
        meant = active @ w["w2"] + w["b2"]
        return meant @ w["out"] + w["bias"], (joined, kept, inside, active, meant)

    def loss(self, around, wanted):
        w, many = self.weights, len(wanted)
        scores, (joined, kept, inside, active, meant) = self.forward(around)
        chances = softmax(scores, 1)
        error = float(-np.log(chances[np.arange(many), wanted] + 1e-30).mean())
        chances[np.arange(many), wanted] -= 1
        d_scores = chances / many
        slopes = {"out": meant.T @ d_scores, "bias": d_scores.sum(0)}
        d_meant = d_scores @ w["out"].T
        slopes["w2"], slopes["b2"] = active.T @ d_meant, d_meant.sum(0)
        d_inside = (d_meant @ w["w2"].T) * (inside > 0)
        slopes["w1"], slopes["b1"] = joined.T @ d_inside, d_inside.sum(0)
        self.gather_back(around, d_inside @ w["w1"].T, kept, slopes)
        return error, slopes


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
    if step < WARMUP:
        return RATE * (step + 1) / WARMUP
    done = (step - WARMUP) / max(1, steps - WARMUP)
    return LOWEST + (RATE - LOWEST) * 0.5 * (1 + np.cos(np.pi * done))


def check():
    """Pendenze contro differenze finite, in float64, per ogni modo."""
    rng = np.random.default_rng(3)
    worst = {}
    for mode in MODES:
        model = Encoder(mode, vocabulary=23, side=3, width=6, inner=9, dtype=np.float64, seed=5)
        for name in ("reach", "near"):  # punto di partenza non banale
            if name in model.weights:
                model.weights[name] += rng.standard_normal(model.weights[name].shape) * 0.3
        around, wanted = rng.integers(0, 23, (7, 6)), rng.integers(0, 23, 7)
        _, slopes = model.loss(around, wanted)
        gap = 0.0
        for name, value in model.weights.items():
            for place in rng.choice(value.size, min(value.size, 12), replace=False):
                index = np.unravel_index(place, value.shape)
                keep = value[index]
                value[index] = keep + 1e-6
                up = model.loss(around, wanted)[0]
                value[index] = keep - 1e-6
                down = model.loss(around, wanted)[0]
                value[index] = keep
                gap = max(gap, abs((up - down) / 2e-6 - slopes[name][index]))
        worst[mode] = gap
    passed = all(gap < 1e-6 for gap in worst.values())
    print("controllo " + ("passato" if passed else "FALLITO") + ": " +
          ", ".join(f"{mode} {gap:.0e}" for mode, gap in worst.items()))
    return passed


def measure(model, around, wanted, hide=None):
    scores = model.forward(around, hide)[0]
    shifted = scores - scores.max(1, keepdims=True)
    lost = np.log(np.exp(shifted).sum(1)) - shifted[np.arange(len(wanted)), wanted]
    return lost / np.log(2), scores.argmax(1) == wanted


def report(model, around, wanted, rare, frequency):
    bits, right = measure(model, around, wanted)
    found = {"bit": bits.mean(), "giusti": right.mean(), "bit rari": bits[rare].mean(), "giusti rari": right[rare].mean()}
    side = model.side
    left, right_side = np.arange(2 * side) < side, np.arange(2 * side) >= side
    found["solo sinistra"] = measure(model, around, wanted, right_side)[0].mean()
    found["solo destra"] = measure(model, around, wanted, left)[0].mean()
    found["distanza"] = {}
    for d in (1, 2, 3, 4, 8, 16):
        hide = np.abs(OFFSETS) == d
        found["distanza"][d] = measure(model, around, wanted, hide)[0].mean() - found["bit"]
    return found


def run(mode, steps, seen, unseen, frequency, rare_tokens):
    model, rng = Encoder(mode), np.random.default_rng(SEED)
    optimizer = Adam(model.weights)
    test_around, test_wanted = holes(unseen, EXAM, np.random.default_rng(SEED + 1))
    rare = rare_tokens[test_wanted]
    print(f"\n== {mode}: {sum(value.size for value in model.weights.values()):,} parametri".replace(",", "."), flush=True)
    started, marks = time.perf_counter(), {round(steps * (part + 1) / MARKS) for part in range(MARKS)}
    for step in range(steps):
        around, wanted = holes(seen, BATCH, rng)
        _, slopes = model.loss(around, wanted)
        optimizer.step(model.weights, slopes, rate_at(step, steps))
        if step + 1 in marks:
            bits, right = measure(model, test_around, test_wanted)
            line = f"  {step + 1:>6}  {bits.mean():.3f} bit  {right.mean():5.1%}  rari {bits[rare].mean():.3f} bit {right[rare].mean():5.1%}"
            if mode in "BD":
                line += "  τ " + " ".join(f"{np.exp(r):.2f}" for r in model.weights["reach"])
            print(line + f"  {time.perf_counter() - started:.0f} s", flush=True)
    found = report(model, test_around, test_wanted, rare, frequency)
    found.update({"modo": mode, "buchi/s": steps * BATCH / (time.perf_counter() - started),
                  "minuti": (time.perf_counter() - started) / 60})
    print("  perdita nascondendo i token a distanza d (bit in più): " +
          "  ".join(f"d{d} +{gain:.3f}" for d, gain in found["distanza"].items()))
    print(f"  solo sinistra {found['solo sinistra']:.3f} bit, solo destra {found['solo destra']:.3f} bit", flush=True)
    OUTPUT.mkdir(exist_ok=True)
    np.savez(OUTPUT / f"encoder_{mode}.npz", **model.weights)
    return found


def main():
    if sys.argv[1:2] == ["controllo"]:
        sys.exit(0 if check() else 1)
    if not check():
        sys.exit(1)
    numbers = [word for word in sys.argv[1:] if word.isdigit()]
    steps = int(numbers[0]) if numbers else STEPS
    modes = [word for word in sys.argv[1:] if not word.isdigit()] or list(MODES)
    with np.load(TOKENS) as saved:
        seen, unseen = saved["seen"], saved["unseen"]
    frequency = np.bincount(seen, minlength=VOCABULARY).astype(np.float64)
    order = np.argsort(-frequency)
    covered = np.cumsum(frequency[order]) / frequency.sum()
    rare_tokens = np.ones(VOCABULARY, bool)
    rare_tokens[order[:np.searchsorted(covered, COMMON) + 1]] = False
    _, test_wanted = holes(unseen, EXAM, np.random.default_rng(SEED + 1))
    plain = -np.log2((frequency[test_wanted] + 1) / (frequency.sum() + VOCABULARY)).mean()
    print(f"Encoder 0.2: buco fra {SIDE} + {SIDE} token, {steps} correzioni da {BATCH} buchi; testo {len(seen):,} token; "
          f"esame {EXAM} buchi mai visti, {rare_tokens[test_wanted].mean():.0%} rari "
          f"({int((~rare_tokens).sum())} token coprono il {COMMON:.0%} del testo)".replace(",", "."))
    print(f"riferimento: sola frequenza dei token {plain:.3f} bit")
    results = [run(mode, steps, seen, unseen, frequency, rare_tokens) for mode in modes]
    print(f"\n{'modo':<6}{'bit':>8}{'giusti':>8}{'bit rari':>10}{'giusti rari':>12}{'solo sx':>9}{'solo dx':>9}"
          f"{'d1':>8}{'d2':>8}{'d4':>8}{'d16':>8}{'buchi/s':>9}{'min':>6}")
    for f in results:
        d = f["distanza"]
        print(f"{f['modo']:<6}{f['bit']:>8.3f}{f['giusti']:>8.1%}{f['bit rari']:>10.3f}{f['giusti rari']:>12.1%}"
              f"{f['solo sinistra']:>9.3f}{f['solo destra']:>9.3f}{d[1]:>+8.3f}{d[2]:>+8.3f}{d[4]:>+8.3f}{d[16]:>+8.3f}"
              f"{f['buchi/s']:>9.0f}{f['minuti']:>6.1f}")
    print(f"(sola frequenza {plain:.3f} bit; d = bit in più nascondendo i token a quella distanza)")


if __name__ == "__main__":
    main()
