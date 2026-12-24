"""Autocorrezione, passo 1: un nucleo e una memoria a righe, addestrati insieme da zero.

Domanda
    Il Transformer piccolo con la memoria a righe al posto della rete del penultimo blocco impara quanto il
    classico, a pari letture? E la memoria la usa davvero (quante righe, quanto sparse)?
    Serve per il passo dopo: correggere solo le righe che hanno risposto quando chi lo usa dice «hai sbagliato».

Come
    Stesso Transformer di `paradigm` (4 blocchi da 128, contesto 64), stessi testi, stesso seme, stesse correzioni.
        classico   la rete in tutti i blocchi (deve ridare 5,738 bit a 10.000 correzioni, come in paradigm)
        righe      nel penultimo blocco la memoria: SIDE² righe, READ lette a token (config.py)
    Il nucleo impara con retropropagazione + AdamW; le righe solo dove sono state lette (memory.Rows).

Esce
    bit e indovinati su testi mai visti a correzioni che raddoppiano; parametri del nucleo e righe; righe lette
    almeno una volta; quante righe prendono metà delle letture; token al secondo e minuti. Il modello va in
    output/model_<modo>.npz (per il passo 2).

    python3 -B autocorrection.py [CORREZIONI] [MODO ...]   (cartella con output/tokens.npz del Transformer di base; senza MODO: righe)
"""

import os
import sys
import time
from math import log
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # prima di numpy: i fili li occupa la squadra
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "1_paradigm"))

import numpy as np

import config
from data import batches
from memory import Rows
from model import Transformer
from optimizer import AdamW, rate
from team import Team

WAYS = {"classico": None, "righe": (config.SIDE, config.READ, config.HALF)}


def dots(number):
    return f"{number:,}".replace(",", ".")


def run(name, seen, exam):
    model = Transformer(config.VOCABULARY, config.CONTEXT, config.WIDTH, config.HEADS, config.LAYERS, config.SEED,
                        memory=WAYS[name])
    team, teacher = Team(model, config.THREADS), AdamW(model.weights, config.DECAY, config.CLIP)
    rows = Rows(model.rows) if model.rows is not None else None
    stream = batches(seen, config.CONTEXT, config.BATCH, config.SEED)
    marks = {config.STEPS} | {125 * 2 ** place for place in range(20) if 125 * 2 ** place < config.STEPS}
    found, spent = [], 0.0
    lines = 0 if rows is None else len(model.rows.values)
    print(f"\n== {name}: nucleo {dots(model.size)} parametri"
          + (f", righe {dots(lines)} da {config.WIDTH} ({dots(model.rows.values.size)} numeri), {config.READ} lette a token"
             if rows else ""), flush=True)
    for step in range(config.STEPS):
        started = time.perf_counter()
        read, wanted = next(stream)
        team.read(read, wanted)
        pace = rate(step, config.STEPS, config.WARMUP, config.RATE, config.LOWEST)
        teacher.step(pace, team)
        if rows:
            rows.step(pace, [each.rows for each in team.models])
        spent += time.perf_counter() - started
        if step + 1 in marks:
            error, right = team.examine(exam)
            used = f"  righe lette {np.count_nonzero(rows.reads) / lines:.1%}" if rows else ""
            found.append((step + 1, error / log(2), right))
            print(f"  {step + 1:>5}  {error / log(2):.3f} bit  {right:.1%}{used}  {time.strftime('%H:%M:%S')}", flush=True)
    config.OUTPUT.mkdir(exist_ok=True)
    model.save(config.OUTPUT / f"model_{name}.npz")
    usage = None
    if rows:
        order = np.sort(rows.reads)[::-1]
        half = int(np.searchsorted(np.cumsum(order), order.sum() / 2)) + 1
        usage = (np.count_nonzero(rows.reads), half, lines)
    speed = config.STEPS * config.BATCH * config.CONTEXT / spent
    return name, found, model.size, lines * config.WIDTH, usage, speed, spent / 60


def main():
    arguments = sys.argv[1:]
    if arguments and arguments[0].isdigit():
        config.STEPS = int(arguments.pop(0))
    names = arguments or ["righe"]
    assert all(name in WAYS for name in names), f"MODO: {', '.join(WAYS)}"
    with np.load(config.TOKENS) as saved:
        seen, unseen = saved["seen"], saved["unseen"]
    exam = batches(unseen, config.CONTEXT, config.BATCH, config.SEED)
    exam = [next(exam) for _ in range(config.EXAM)]
    print(f"Transformer piccolo: {config.LAYERS} blocchi da {config.WIDTH}, {config.HEADS} teste, contesto {config.CONTEXT}; "
          f"{config.STEPS} correzioni da {config.BATCH} finestre; {config.THREADS} fili")
    found = [run(name, seen, exam) for name in names]

    print(f"\n{'modo':<10} {'bit':>7} {'indovinati':>11} {'nucleo':>11} {'righe':>11} {'righe lette':>12} "
          f"{'metà letture in':>16} {'token/s':>8} {'minuti':>7}")
    for name, rows, size, numbers, usage, speed, minutes in found:
        bits, right = rows[-1][1], rows[-1][2]
        used = (f"{usage[0] / usage[2]:>12.1%} {dots(usage[1]) + ' righe':>16}") if usage else f"{'—':>12} {'—':>16}"
        print(f"{name:<10} {bits:>7.3f} {right:>11.1%} {dots(size):>11} {dots(numbers):>11} {used} {speed:>8.0f} {minutes:>7.1f}")
    print("riferimento (paradigm, 10.000 correzioni): classico 5,738 bit, 27,1%")


if __name__ == "__main__":
    main()
