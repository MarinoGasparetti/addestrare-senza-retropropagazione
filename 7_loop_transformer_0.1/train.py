"""Loop transformer 0.1: un giro solo ripetuto, sul compito «pezzi» di encoder_0.3 (buco di lunghezza a caso 1…SIDE
in un punto a caso). A ogni correzione i giri sono 1 + Poisson(LOOPS − 1); la correzione passa dagli ultimi BACK.

Esame su testo mai visto (le stesse finestre di encoder_0.3):
    a LOOPS giri: la tabella di encoder_0.3 (riferimento encoder_0.3 pezzi: 7,092 bit; p8 8,685; p16 9,147)
    a giri fissati 1…64: pensare più a lungo aiuta? (buco di 1, pezzo di 8, pezzo di 16)
    da sé: il modello gira finché lo stato si calma; quanti giri usa per buchi corti e lunghi, e i bit

    python3 -B train.py [passi]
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
from loop import Loop
from optimizer import Adam, rate_at


def main():
    if not check():
        sys.exit(1)
    numbers = [word for word in sys.argv[1:] if word.isdigit()]
    steps = int(numbers[0]) if numbers else config.STEPS
    seen, unseen = data.load()
    rare_tokens, _ = data.rare(seen)
    model, rng = Loop(), np.random.default_rng(config.SEED)
    optimizer = Adam(model.weights)
    exam = data.windows(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))
    size = sum(w.value.size for w in model.weights)
    print(f"Loop transformer 0.1: finestra di {data.WINDOW} token, un giro da {config.WIDTH} ({config.HEADS} teste) "
          f"ripetuto ~{config.LOOPS} volte (ritorno dagli ultimi {config.BACK}); {size:,} parametri;".replace(",", ".") + f" "
          f"{steps} correzioni da {config.BATCH} finestre, compito pezzi (encoder_0.3 pezzi: 1.453.824 parametri, "
          f"7,092 bit)", flush=True)
    started, marks, turns = time.perf_counter(), {round(steps * (part + 1) / config.MARKS) for part in range(config.MARKS)}, 0
    for step in range(steps):
        read = data.windows(seen, config.BATCH, rng)
        hidden = data.pieces(config.BATCH, rng)
        loops = 1 + int(rng.poisson(config.LOOPS - 1))
        turns += loops
        model.zero()
        model.loss(read, hidden, loops=loops)
        optimizer.step(rate_at(step, steps))
        if step + 1 in marks:
            found = measure.short(model, exam, rare_tokens)
            pieces = measure.lost(model, exam, data.middle(len(exam), 8))[0].mean()
            print(f"  {step + 1:>6}  buco di 1: {found['bit']:.3f} bit {found['giusti']:5.1%}  "
                  f"rari {found['bit rari']:.3f} {found['giusti rari']:5.1%}  pezzo di 8: {pieces:.3f} bit a token  "
                  f"(giri medi {turns / (step + 1):.2f})  {time.perf_counter() - started:.0f} s", flush=True)
    config.OUTPUT.mkdir(exist_ok=True)
    model.save(config.OUTPUT / "loop.npz")  # prima dell'esame lungo: se l'esame cade, la mente resta
    found = measure.full(model, exam, rare_tokens)
    minutes = (time.perf_counter() - started) / 60

    print(f"\na {config.LOOPS} giri (come in addestramento):")
    print(f"  buco di 1 {found['bit']:.3f} bit {found['giusti']:.1%}, rari {found['bit rari']:.3f} {found['giusti rari']:.1%}")
    print("  pezzi al centro, bit a token: " + "  ".join(f"{n}: {b:.3f}" for n, b in found["pezzi"].items()))
    print("  bit in più nascondendo anche la distanza d: " +
          "  ".join(f"d{d} +{g:.3f}" for d, g in found["distanza"].items()))
    print(f"  solo i vicini (1–2) {found['solo vicini']:.3f} bit, senza i vicini {found['senza vicini']:.3f} bit")
    print(f"\ngiri fissati (bit a token, prime {config.FINAL} finestre dell'esame):\n  giri   buco 1   pezzo 8  pezzo 16")
    for loops, row in found["giri fissi"].items():
        print(f"  {loops:>4}  {row[1]:>7.3f}  {row[8]:>8.3f}  {row[16]:>8.3f}")
    print(f"\nda sé (gira finché lo stato si calma; prime {config.FINAL} finestre):\n  pezzo    bit  giusti  giri medi  giri max   cambio dal giro n al n+1, n = 1, 2, 4, 8, 16, 32")
    for length, row in found["da sé"].items():
        curve = "  ".join(f"{row['cambio'][i - 1]:.3f}" if i <= len(row["cambio"]) else "  —  " for i in (1, 2, 4, 8, 16, 32))
        print(f"  {length:>5}  {row['bit']:>6.3f}  {row['giusti']:>5.1%}  {row['giri']:>9.1f}  {row['giri max']:>8}   {curve}")
    print(f"\n{minutes:.1f} minuti")


if __name__ == "__main__":
    main()
