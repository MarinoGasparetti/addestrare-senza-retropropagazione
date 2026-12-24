"""Encoder 0.3 su più corpi insieme: una mente in porzioni (lo schema della notte del 15–16/12).

Ogni corpo ha la sua parte del testo visto (un quarto, se i corpi sono 4) e impara per conto suo, con il suo Adam.
Ogni EVERY correzioni i corpi si scambiano i pesi e tutti prendono la media (post.py). Stesso programma ovunque.
Esami dopo la fusione (stessi pesi, stesso esame su tutti i corpi: stessi numeri); alla fine l'esame completo,
come train.py, e la mente salvata in output/encoder_{modo}.npz.

    python3 -B together.py IO CORREZIONI IP0 IP1 … [uno|pezzi]      (pezzi se non detto)
"""

import os
import sys
import time

import config

os.environ.setdefault("OPENBLAS_NUM_THREADS", str(config.THREADS))

import numpy as np

import data
import measure
from encoder import Encoder
from optimizer import Adam, rate_at
from post import Post, fuse

EVERY = 250  # correzioni fra una fusione e l'altra


def main():
    me, steps = int(sys.argv[1]), int(sys.argv[2])
    mode = sys.argv[-1] if sys.argv[-1] in ("uno", "pezzi") else "pezzi"
    places = [word for word in sys.argv[3:] if word not in ("uno", "pezzi")]
    many = len(places)
    post = Post(me, places)
    seen, unseen = data.load()
    rare_tokens, _ = data.rare(seen)  # dal testo intero: lo stesso su tutti i corpi
    mine = seen[me * len(seen) // many:(me + 1) * len(seen) // many]
    model, rng = Encoder(), np.random.default_rng(config.SEED + 1 + me)
    optimizer = Adam(model.weights)
    exam = data.windows(unseen, config.EXAM, np.random.default_rng(config.SEED + 1))  # lo stesso di train.py
    marks = {round(steps * (part + 1) / config.MARKS) for part in range(config.MARKS)}
    print(f"Encoder 0.3 insieme, modo {mode}: corpo {me} ({places[me]}) di {many}; {len(mine) / 1e6:.1f} M token suoi; "
          f"{steps} correzioni da {config.BATCH} finestre, fusione ogni {EVERY}; "
          f"in tutto {steps * config.BATCH * many / 1e6:.1f} M finestre (encoder_0.2 libero: 5,1 M; train.py: 1,3 M)",
          flush=True)
    post.send("pronto", b"")
    post.gather("pronto")

    started = time.time()
    for step in range(steps):
        read = data.windows(mine, config.BATCH, rng)
        hidden = data.centre(config.BATCH) if mode == "uno" else data.pieces(config.BATCH, rng)
        model.zero()
        model.loss(read, hidden)
        optimizer.step(rate_at(step, steps))
        done = step + 1
        if done % EVERY == 0 or done == steps:
            fuse(post, f"fusione-{done}", model.weights)
        if done in marks:
            found = measure.short(model, exam, rare_tokens)
            pieces = measure.lost(model, exam, data.middle(len(exam), 8))[0].mean()
            spent = time.time() - started
            print(f"  {done:>6}  buco di 1: {found['bit']:.3f} bit {found['giusti']:5.1%}  "
                  f"rari {found['bit rari']:.3f} {found['giusti rari']:5.1%}  pezzo di 8: {pieces:.3f} bit a token  "
                  f"{spent / 3600:.2f} h, fine fra {spent * (steps - done) / done / 3600:.2f} h  {time.strftime('%H:%M')}",
                  flush=True)

    config.OUTPUT.mkdir(exist_ok=True)
    model.save(config.OUTPUT / f"encoder_{mode}.npz")  # ogni corpo tiene la mente
    if me:
        print("fine (l'esame completo lo fa il corpo 0)")
        return
    found = measure.full(model, exam, rare_tokens)
    print("  pezzi al centro, bit a token: " + "  ".join(f"{n}: {b:.3f}" for n, b in found["pezzi"].items()))
    print("  bit in più nascondendo anche la distanza d: " +
          "  ".join(f"d{d} +{g:.3f}" for d, g in found["distanza"].items()))
    print(f"  solo i vicini (1–2) {found['solo vicini']:.3f} bit, senza i vicini {found['senza vicini']:.3f} bit")
    print(f"fine: {(time.time() - started) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
