"""Prova: cambiare la matematica dell'addestramento, un cambio alla volta e poi insieme, su un Transformer piccolo.

Domanda
    Togliendo ciò che fa dell'addestramento classico un lavoro da GPU, quanto si perde in bit e quanto si guadagna in
    memoria e in tempo sul processore?

Come
    Lo stesso Transformer piccolo (config.py: 4 blocchi da 128, contesto 64), stessi testi, stesso seme, stesse
    correzioni e stesso passo. Cambia solo il modo:
        classico         retropropagazione + AdamW + matrici piene               (il riferimento)
        dfa              cambio 1: Direct Feedback Alignment al posto della retropropagazione
        adafactor        cambio 2: Adafactor al posto di AdamW
        rango            cambio 3: matrici dei blocchi a rango basso (config.RANK)
        locale           cambio 4: errore locale per ogni blocco
        dfa+tutto        1 + 2 + 3
        locale+tutto     4 + 2 + 3
    (dfa e locale si escludono: sono due modi diversi di non usare la retropropagazione.)

Esce
    per ogni modo: bit e indovinati su testi mai visti a correzioni che raddoppiano; parametri; numeri tenuti
    dall'ottimizzatore; token al secondo e minuti. In fondo la tabella di tutti i modi fatti.

    Seconda prova (16/12), lunga (~30 minuti a corpo, CORREZIONI = 10000): classico, A, B, C, D (vedi WAYS).

    python3 -B paradigm.py [CORREZIONI] [MODO ...]   (cartella con output/tokens.npz del Transformer di base; senza MODO: i primi 7)
"""

import os
import sys
import time
from math import log

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # prima di numpy: i fili li occupa la squadra

import numpy as np

import config
from data import batches
from model import Transformer
from optimizer import Adafactor, AdamW, rate
from team import Team

WAYS = {  # modo: (come si impara, ottimizzatore, rango, rango solo nella rete)
    "classico": ("back", AdamW, 0, False),
    "dfa": ("dfa", AdamW, 0, False),
    "adafactor": ("back", Adafactor, 0, False),
    "rango": ("back", AdamW, config.RANK, False),
    "locale": ("local", AdamW, 0, False),
    "dfa+tutto": ("dfa", Adafactor, config.RANK, False),
    "locale+tutto": ("local", Adafactor, config.RANK, False),
    # seconda prova, lunga (16/12)
    "A": ("local", Adafactor, 0, False),  # errore locale + Adafactor
    "B": ("local", Adafactor, config.RANK, False),  # A + rango basso ovunque
    "C": ("local", Adafactor, config.RANK, True),  # A + rango basso solo nella rete (l'attenzione resta piena)
    "D": ("local2", Adafactor, 0, False),  # A con obiettivi condivisi fra blocchi vicini
}


def dots(number):
    return f"{number:,}".replace(",", ".")


def run(name, seen, exam):
    way, teacher_kind, rank, only_forth = WAYS[name]
    model = Transformer(config.VOCABULARY, config.CONTEXT, config.WIDTH, config.HEADS, config.LAYERS, config.SEED,
                        rank=rank, only_forth=only_forth)
    team, teacher = Team(model, config.THREADS), teacher_kind(model.weights, config.DECAY, config.CLIP)
    stream = batches(seen, config.CONTEXT, config.BATCH, config.SEED)
    marks = {config.STEPS} | {125 * 2 ** place for place in range(20) if 125 * 2 ** place < config.STEPS}
    rows, spent = [], 0.0
    print(f"\n== {name}: impara con {way}, {teacher_kind.__name__}, matrici {('a rango ' + str(rank) + (' solo nella rete' if only_forth else '')) if rank else 'piene'}; "
          f"{dots(model.size)} parametri, ottimizzatore {dots(teacher.memory)} numeri", flush=True)
    for step in range(config.STEPS):
        started = time.perf_counter()
        read, wanted = next(stream)
        team.read(read, wanted, way)
        teacher.step(rate(step, config.STEPS, config.WARMUP, config.RATE, config.LOWEST), team)
        spent += time.perf_counter() - started
        if step + 1 in marks:
            error, right = team.examine(exam)
            rows.append((step + 1, error / log(2), right))
            print(f"  {step + 1:>5}  {error / log(2):.3f} bit  {right:.1%}  {time.strftime('%H:%M:%S')}", flush=True)
    speed = config.STEPS * config.BATCH * config.CONTEXT / spent
    return name, rows, model.size, teacher.memory, speed, spent / 60


def main():
    arguments = sys.argv[1:]
    if arguments and arguments[0].isdigit():
        config.STEPS = int(arguments.pop(0))
    names = arguments or list(WAYS)[:7]
    assert all(name in WAYS for name in names), f"MODO: {', '.join(WAYS)}"
    with np.load(config.TOKENS) as saved:
        seen, unseen = saved["seen"], saved["unseen"]
    exam = batches(unseen, config.CONTEXT, config.BATCH, config.SEED)
    exam = [next(exam) for _ in range(config.EXAM)]
    print(f"Transformer piccolo: {config.LAYERS} blocchi da {config.WIDTH}, {config.HEADS} teste, contesto {config.CONTEXT}; "
          f"{config.STEPS} correzioni da {config.BATCH} finestre; {config.THREADS} fili")
    found = [run(name, seen, exam) for name in names]

    base = next((rows[-1][1] for name, rows, *_ in found if name == "classico"), None)
    print(f"\n{'modo':<14} {'bit':>7} {'contro classico':>16} {'indovinati':>11} {'parametri':>11} {'ottimizzatore':>14} "
          f"{'token/s':>8} {'minuti':>7}")
    for name, rows, size, memory, speed, minutes in found:
        bits, right = rows[-1][1], rows[-1][2]
        versus = f"{bits - base:+.3f}" if base is not None else "—"
        print(f"{name:<14} {bits:>7.3f} {versus:>16} {right:>11.1%} {dots(size):>11} {dots(memory):>14} {speed:>8.0f} {minutes:>7.1f}")


if __name__ == "__main__":
    main()
