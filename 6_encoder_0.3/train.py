"""Encoder 0.3: buchi lunghi e domande che nascono dal testo. Due modi, stesso encoder (due giri di attenzione):

    uno     il buco è un token solo, al centro (riferimento: stesso compito di encoder_0.2)
    pezzi   il buco è un pezzo di lunghezza a caso (1…SIDE) in un punto a caso: dentro il pezzo i vicini non ci sono,
            il lontano diventa necessario. Il caso sceglie, il modello non può barare.

Esame su testo mai visto: buco di un token (bit, giusti, rari); pezzi di lunghezza 1, 2, 4, 8, 16 al centro (bit a
token, tutto il pezzo insieme); bit in più nascondendo anche la distanza d; solo i vicini (1–2) e senza i vicini.

    python3 -B train.py [passi] [uno] [pezzi]
"""

import os
import sys
import time

import config

os.environ.setdefault("OPENBLAS_NUM_THREADS", str(config.THREADS))

import numpy as np

import data
import measure
from check import check
from encoder import Encoder
from optimizer import Adam, rate_at

MODES = ("uno", "pezzi")


def run(mode, steps, seen, unseen, rare_tokens):
    model, rng = Encoder(), np.random.default_rng(config.SEED)
    optimizer = Adam(model.weights)
    exam = data.windows(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))
    print(f"\n== {mode}: {sum(w.value.size for w in model.weights):,} parametri".replace(",", "."), flush=True)
    started, marks = time.perf_counter(), {round(steps * (part + 1) / config.MARKS) for part in range(config.MARKS)}
    for step in range(steps):
        read = data.windows(seen, config.BATCH, rng)
        hidden = data.centre(config.BATCH) if mode == "uno" else data.pieces(config.BATCH, rng)
        model.zero()
        model.loss(read, hidden)
        optimizer.step(rate_at(step, steps))
        if step + 1 in marks:
            found = measure.short(model, exam, rare_tokens)
            pieces = measure.lost(model, exam, data.middle(len(exam), 8))[0].mean()
            print(f"  {step + 1:>6}  buco di 1: {found['bit']:.3f} bit {found['giusti']:5.1%}  "
                  f"rari {found['bit rari']:.3f} {found['giusti rari']:5.1%}  pezzo di 8: {pieces:.3f} bit a token  "
                  f"{time.perf_counter() - started:.0f} s", flush=True)
    found = measure.full(model, exam, rare_tokens)
    found.update({"modo": mode, "minuti": (time.perf_counter() - started) / 60})
    print("  pezzi al centro, bit a token: " + "  ".join(f"{n}: {b:.3f}" for n, b in found["pezzi"].items()))
    print("  bit in più nascondendo anche la distanza d: " +
          "  ".join(f"d{d} +{g:.3f}" for d, g in found["distanza"].items()))
    print(f"  solo i vicini (1–2) {found['solo vicini']:.3f} bit, senza i vicini {found['senza vicini']:.3f} bit", flush=True)
    config.OUTPUT.mkdir(exist_ok=True)
    model.save(config.OUTPUT / f"encoder_{mode}.npz")
    return found


def main():
    if not check():
        sys.exit(1)
    numbers = [word for word in sys.argv[1:] if word.isdigit()]
    steps = int(numbers[0]) if numbers else config.STEPS
    modes = [word for word in sys.argv[1:] if word in MODES] or list(MODES)
    seen, unseen = data.load()
    rare_tokens, _ = data.rare(seen)
    print(f"Encoder 0.3: finestra di {data.WINDOW} token, {config.ROUNDS} giri da {config.WIDTH}, {config.HEADS} teste; "
          f"{steps} correzioni da {config.BATCH} finestre; esame {config.EXAM} finestre mai viste "
          f"(riferimento encoder_0.2 libero: buco di 1 = 4,140 bit, 40,1%)")
    results = [run(mode, steps, seen, unseen, rare_tokens) for mode in modes]
    head = f"{'modo':<7}{'bit':>7}{'giusti':>8}{'rari':>7}{'g. rari':>8}" + "".join(f"{f'p{n}':>7}" for n in measure.LENGTHS)
    head += "".join(f"{f'd{d}':>7}" for d in measure.DISTANCES) + f"{'vicini':>8}{'senza':>7}{'min':>6}"
    print("\n" + head)
    for f in results:
        print(f"{f['modo']:<7}{f['bit']:>7.3f}{f['giusti']:>8.1%}{f['bit rari']:>7.2f}{f['giusti rari']:>8.1%}"
              + "".join(f"{f['pezzi'][n]:>7.3f}" for n in measure.LENGTHS)
              + "".join(f"{f['distanza'][d]:>+7.3f}" for d in measure.DISTANCES)
              + f"{f['solo vicini']:>8.3f}{f['senza vicini']:>7.3f}{f['minuti']:>6.1f}")
    print("(bit = buco di 1 al centro; pN = pezzo di N al centro, bit a token; dN = bit in più nascondendo anche la "
          "distanza N; vicini = vede solo 1–2; senza = non vede 1–2)")


if __name__ == "__main__":
    main()
