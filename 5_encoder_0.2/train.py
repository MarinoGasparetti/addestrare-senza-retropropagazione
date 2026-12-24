"""Encoder 0.2: il blocco delle comodità. Due modi, stesso encoder, stesse correzioni:

    libero    nessun blocco (riferimento: è il modo E di levels_0.1, 4,140 bit)
    blocco    a ogni correzione si nasconde ciò su cui il modello si appoggia (hiding.py)

L'esame è sempre sul testo intero (niente nascosto) più una prova col blocco.

    python3 -B train.py [passi] [libero] [blocco]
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
from hiding import block
from optimizer import Adam, rate_at

MODES = ("libero", "blocco")


def run(mode, steps, seen, unseen, rare_tokens):
    model, rng = Encoder(), np.random.default_rng(config.SEED)
    optimizer, hiding = Adam(model.weights), np.random.default_rng(config.SEED + 2)
    around_test, wanted_test = data.holes(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))
    rare = rare_tokens[wanted_test]
    print(f"\n== {mode}: {sum(v.size for v in model.weights.values()):,} parametri".replace(",", "."), flush=True)
    started = time.perf_counter()
    marks = {round(steps * (part + 1) / config.MARKS) for part in range(config.MARKS)}
    hidden = 0.0
    for step in range(steps):
        around, wanted = data.holes(seen, config.BATCH, rng)
        hide = block(model.look(around), hiding) if mode == "blocco" else None
        if hide is not None:
            hidden += hide.sum(1).mean()
        _, slopes = model.loss(around, wanted, hide)
        optimizer.step(model.weights, slopes, rate_at(step, steps))
        if step + 1 in marks:
            found = measure.short(model, around_test, wanted_test, rare)
            line = (f"  {step + 1:>6}  {found['bit']:.3f} bit  {found['giusti']:5.1%}  "
                    f"rari {found['bit rari']:.3f} bit {found['giusti rari']:5.1%}")
            if mode == "blocco":
                line += f"  nascosti in media {hidden / (step + 1):.1f} posti"
            print(line + f"  {time.perf_counter() - started:.0f} s", flush=True)
    found = measure.full(model, around_test, wanted_test, rare)
    found.update({"modo": mode, "buchi/s": steps * config.BATCH / (time.perf_counter() - started),
                  "minuti": (time.perf_counter() - started) / 60})
    print("  bit in più nascondendo la distanza d: " +
          "  ".join(f"d{d} +{gain:.3f}" for d, gain in found["distanza"].items()))
    print("  dove guarda (parte dello sguardo): " +
          "  ".join(f"{a}–{b}: {share:.0%}" if a != b else f"{a}: {share:.0%}" for (a, b), share in found["sguardo"].items()))
    print(f"  solo sinistra {found['solo sinistra']:.3f}, solo destra {found['solo destra']:.3f}, "
          f"col blocco {found['col blocco']:.3f} bit", flush=True)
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
    rare_tokens, frequency = data.rare(seen)
    _, wanted = data.holes(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))
    plain = -np.log2((frequency[wanted] + 1) / (frequency.sum() + config.VOCABULARY)).mean()
    print(f"Encoder 0.2 (blocco delle comodità): buco fra {config.SIDE} + {config.SIDE} token, {steps} correzioni da "
          f"{config.BATCH} buchi; esame {config.EXAM} buchi mai visti; sola frequenza {plain:.3f} bit")
    results = [run(mode, steps, seen, unseen, rare_tokens) for mode in modes]
    head = f"{'modo':<8}{'bit':>7}{'giusti':>8}{'bit rari':>9}{'giusti rari':>12}{'col blocco':>11}"
    head += "".join(f"{f'd{d}':>7}" for d in (1, 2, 4, 8)) + "".join(f"{f'{a}–{b}':>7}" for a, b in measure.BANDS)
    print("\n" + head + f"{'min':>6}")
    for f in results:
        print(f"{f['modo']:<8}{f['bit']:>7.3f}{f['giusti']:>8.1%}{f['bit rari']:>9.3f}{f['giusti rari']:>12.1%}"
              f"{f['col blocco']:>11.3f}" + "".join(f"{f['distanza'][d]:>+7.2f}" for d in (1, 2, 4, 8))
              + "".join(f"{f['sguardo'][band]:>7.0%}" for band in measure.BANDS) + f"{f['minuti']:>6.1f}")
    print("(d = bit in più nascondendo i token a quella distanza; fasce = parte dello sguardo a quelle distanze)")


if __name__ == "__main__":
    main()
