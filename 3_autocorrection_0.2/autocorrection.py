"""Autocorrezione, passo 1b: memoria a righe con norma sulla domanda e sparsemax, schedario grande, ricerca sulla scheda.

Domanda
    Rispetto ad autocorrection_0.1 (65.536 righe, 8 lette a token, metà delle letture in 148 righe):
    con la norma sulla domanda e sparsemax (quante righe leggere lo decidono i punteggi) e 4.194.304 righe,
    il modello usa tutto lo schedario? Scrive almeno come il classico? E la ricerca fra le chiavi sulla scheda grafica,
    nello stesso momento del processore, quanto fa guadagnare?

Come
    Stesso Transformer piccolo (4 blocchi da 128, contesto 64), stessi testi, stesso seme, 10.000 correzioni.
    Nel penultimo blocco la memoria: SIDE² righe (config.py). Il nucleo impara con retropropagazione + AdamW,
    le righe solo dove sono state lette (memory.Rows). Dove si cercano le chiavi (MODO):
        scheda       sulla scheda grafica
        processore   sul processore
        auto         prova tutte e due all'inizio, sulla grandezza vera, e tiene la più svelta
    All'inizio di ogni modo, se c'è la scheda, si misurano le due ricerche e si dice quanto guadagna la scheda.

Esce
    a correzioni che raddoppiano: bit e indovinati su testi mai visti, righe lette a token (media e massimo),
    token tagliati dal tetto POOL, righe lette almeno una volta. In fondo: righe che prendono metà delle letture,
    secondi passati a cercare, token al secondo, minuti. Il modello va in output/model_righe.npz (2,1 GB, sul tmpfs).

    python3 -B autocorrection.py [CORREZIONI] [MODO ...]   (cartella con output/tokens.npz del Transformer di base; senza MODO: auto)
"""

import os
import sys
import threading
import time
from math import log
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # prima di numpy: i fili li occupa la squadra
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "1_paradigm"))

import numpy as np

import config
from data import batches
from memory import OnProcessor, Rows
from model import Transformer
from optimizer import AdamW, rate
from team import Team

WAYS = ("auto", "scheda", "processore")


def dots(number):
    return f"{number:,}".replace(",", ".")


class Timed:
    """Una ricerca che conta il tempo passato dentro (sommato su tutti i fili)."""

    def __init__(self, search):
        self.search, self.name, self.spent, self.lock = search, search.name, 0.0, threading.Lock()

    def __call__(self, query, keys):
        started = time.perf_counter()
        found = self.search(query, keys)
        with self.lock:
            self.spent += time.perf_counter() - started
        return found


def card():
    """La ricerca sulla scheda, o None se il corpo non la apre."""
    try:
        from memory import OnCard
        return OnCard(config.SIDE, config.HALF)
    except (SystemExit, OSError) as reason:
        print(f"  scheda assente: {str(reason)[:80]}", flush=True)
        return None


def measure(searches, keys, turns=20):
    """Millisecondi a ricerca di ogni modo, su 4 finestre da 64 token (il pezzo di un filo); e lo scarto fra i due."""
    query = np.random.default_rng(0).standard_normal((4 * config.CONTEXT, 2, config.HALF)).astype(np.float32)
    found, times = [], []
    for search in searches:
        search(query, keys)  # la prima volta prepara
        started = time.perf_counter()
        for _ in range(turns):
            result = search(query, keys)
        times.append((time.perf_counter() - started) / turns * 1000)
        found.append(result)
    gap = float(np.abs(found[0] - found[-1]).max())
    return times, gap


def run(where, seen, exam):
    model = Transformer(config.VOCABULARY, config.CONTEXT, config.WIDTH, config.HEADS, config.LAYERS, config.SEED,
                        memory=(config.SIDE, config.POOL, config.HALF))
    memory, lines = model.rows, len(model.rows.values)
    keys = np.stack([key.value for key in memory.keys])
    on_card = card() if where != "processore" else None
    if on_card is not None:
        (processor, board), gap = measure([OnProcessor(), on_card], keys)
        print(f"  ricerca di {4 * config.CONTEXT} token fra {dots(2 * config.SIDE)} chiavi: processore {processor:.2f} ms, "
              f"scheda {board:.2f} ms (×{processor / board:.2f}; scarto {gap:.0e}); scheda: {on_card.card.name}", flush=True)
        if where == "auto" and processor <= board:
            on_card = None
    elif where == "scheda":
        raise SystemExit("modo scheda: la scheda non si apre")
    memory.search = Timed(on_card if on_card is not None else OnProcessor())
    team, teacher, rows = Team(model, config.THREADS), AdamW(model.weights, config.DECAY, config.CLIP), Rows(memory)
    stream = batches(seen, config.CONTEXT, config.BATCH, config.SEED)
    marks = {config.STEPS} | {125 * 2 ** place for place in range(20) if 125 * 2 ** place < config.STEPS}
    found, spent, last = [], 0.0, (0, 0, 0)
    print(f"\n== {where} (ricerca sul {memory.search.name}): nucleo {dots(model.size)} parametri, "
          f"righe {dots(lines)} da {config.WIDTH} ({dots(memory.values.size)} numeri), {config.POOL} candidate per metà", flush=True)
    for step in range(config.STEPS):
        started = time.perf_counter()
        read, wanted = next(stream)
        team.read(read, wanted)
        pace = rate(step, config.STEPS, config.WARMUP, config.RATE, config.LOWEST)
        teacher.step(pace, team)
        rows.step(pace, [each.rows for each in team.models])
        spent += time.perf_counter() - started
        if step + 1 in marks:
            error, right = team.examine(exam)
            now = tuple(sum(getattr(each.rows, name) for each in team.models) for name in ("tokens", "read", "cuts"))
            tokens, read_rows, cuts = (a - b for a, b in zip(now, last))
            last, most = now, max(each.rows.most for each in team.models)
            found.append((step + 1, error / log(2), right))
            print(f"  {step + 1:>5}  {error / log(2):.3f} bit  {right:.1%}  righe a token {read_rows / tokens:.1f} "
                  f"(massimo {most})  tagliati {cuts / tokens:.2%}  righe lette {np.count_nonzero(rows.reads) / lines:.1%}  "
                  f"{time.strftime('%H:%M:%S')}", flush=True)
    team.pool.shutdown()
    config.OUTPUT.mkdir(exist_ok=True)
    model.save(config.OUTPUT / "model_righe.npz")
    order = np.sort(rows.reads)[::-1]
    half = int(np.searchsorted(np.cumsum(order), order.sum() / 2)) + 1
    speed = config.STEPS * config.BATCH * config.CONTEXT / spent
    return (where, memory.search.name, found, model.size, np.count_nonzero(rows.reads) / lines, half,
            memory.search.spent, speed, spent / 60)


def main():
    arguments = sys.argv[1:]
    if arguments and arguments[0].isdigit():
        config.STEPS = int(arguments.pop(0))
    names = arguments or ["auto"]
    assert all(name in WAYS for name in names), f"MODO: {', '.join(WAYS)}"
    with np.load(config.TOKENS) as saved:
        seen, unseen = saved["seen"], saved["unseen"]
    exam = batches(unseen, config.CONTEXT, config.BATCH, config.SEED)
    exam = [next(exam) for _ in range(config.EXAM)]
    print(f"Transformer piccolo: {config.LAYERS} blocchi da {config.WIDTH}, {config.HEADS} teste, contesto {config.CONTEXT}; "
          f"{config.STEPS} correzioni da {config.BATCH} finestre; {config.THREADS} fili")
    found = []
    for name in names:
        found.append(run(name, seen, exam))

    print(f"\n{'modo':<11} {'ricerca':<11} {'bit':>7} {'indovinati':>11} {'nucleo':>11} {'righe lette':>12} "
          f"{'metà letture in':>16} {'s a cercare':>12} {'token/s':>8} {'minuti':>7}")
    for where, searched, rows, size, used, half, search, speed, minutes in found:
        bits, right = rows[-1][1], rows[-1][2]
        print(f"{where:<11} {searched:<11} {bits:>7.3f} {right:>11.1%} {dots(size):>11} {used:>12.1%} "
              f"{dots(half) + ' righe':>16} {search:>12.0f} {speed:>8.0f} {minutes:>7.1f}")
    print("riferimento a 10.000 correzioni: classico 5,738 bit, 27,1%; autocorrection_0.1 5,724 bit, 27,1%, "
          "metà letture in 148 righe, 5.121 token/s")


if __name__ == "__main__":
    main()
