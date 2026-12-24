"""Encoder 0.1: lingua → livello → lingua, dove il livello sono codici che il modello si fa da solo.

Nessuna regola scritta a mano: niente grammatica, niente elenco di ruoli, niente numero di codici deciso da noi.

Compito (impara da solo, dal testo): in una finestra di testo si nasconde un token. Il modello legge i token attorno,
da tutte e due le parti, ognuno con la sua posizione rispetto al buco, e deve dire cosa va nel buco.
In mezzo c'è il livello: quello che il modello ha capito del buco diventa UN codice, scelto da un elenco che cresce da sé.
Dal codice soltanto il modello dà il voto a ogni token. Così il codice è costretto a dire «che cosa va qui»:
token che stanno negli stessi posti finiscono sotto lo stesso codice (ruoli che nascono dal testo).

    lingua (token attorno, con posizione) → codice (livello) → lingua (voto dei token per il buco)

Crescita: un codice nuovo nasce quando il livello fa perdere al modello ciò che aveva capito (in media il voto dal codice
è peggiore del voto da ciò che il modello ha capito di almeno GAIN bit), là dove si perde di più. GAIN è la risoluzione, non il numero: quanti
codici servono lo decide il testo. La morte dei codici: altro capitolo.

Modi: «continuo» (senza codici: riferimento, quanto costa passare per un codice) e «codici».

    python3 -B encoder_0.1.py controllo              pendenze contro numeri, su un modello minuscolo
    python3 -B encoder_0.1.py [passi] continuo codici
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")  # regola dei 4 fili

import numpy as np

# misure
VOCABULARY = 4096  # token (tokenizer imparato dal testo)
SIDE = 16  # token letti da ogni parte del buco
WIDTH = 128  # numeri di ciò che il modello ha capito
INNER = 512  # numeri dentro la rete dell'encoder
GAIN = 1.0  # bit persi in media dal livello (probabilità dimezzata) perché nasca un codice: la risoluzione
PULL = 0.25  # quanto ciò che il modello ha capito viene tirato verso il suo codice
FOLLOW = 0.05  # quanto un codice si sposta verso chi lo usa, a ogni passo
BATCH = 256  # buchi per correzione
STEPS = 20000  # correzioni
WARMUP = 200  # correzioni per salire al passo pieno
RATE = 1e-3  # passo pieno
LOWEST = 1e-4  # passo alla fine
MARKS = 10  # esami lungo la corsa
EXAM = 8192  # buchi dell'esame, presi dal testo mai visto
SEED = 1

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
TOKENS = OUTPUT / "tokens.npz"  # le stesse di paradigm: «seen» e «unseen»
TOKENIZER = OUTPUT / "tokenizer.json"  # le unioni del tokenizer


def pieces():
    """Il testo di ogni token (per mostrare i codici): 0 = fine, 1–256 byte, poi le unioni."""
    found = [b""] + [bytes([value]) for value in range(256)]
    for first, second in json.loads(TOKENIZER.read_text()):
        found.append(found[first] + found[second])
    return [piece.decode(errors="replace") for piece in found]


def holes(tokens, many, rng):
    """`many` buchi a caso: (token attorno, token nascosto)."""
    centre = rng.integers(SIDE, len(tokens) - SIDE, many)
    around = np.concatenate([np.arange(-SIDE, 0), np.arange(1, SIDE + 1)])
    return tokens[centre[:, None] + around].astype(np.int64), tokens[centre].astype(np.int64)


class Encoder:
    def __init__(self, coded, vocabulary=VOCABULARY, side=SIDE, width=WIDTH, inner=INNER, dtype=np.float32, seed=SEED):
        rng = np.random.default_rng(seed)
        normal = lambda *shape, spread: (rng.standard_normal(shape) * spread).astype(dtype)
        self.coded, self.dtype = coded, dtype
        self.weights = {
            "tokens": normal(vocabulary, width, spread=1.0),  # ogni token
            "places": (1.0 + normal(2 * side, width, spread=0.1)),  # ogni posizione rispetto al buco
            "w1": normal(width, inner, spread=width ** -0.5), "b1": np.zeros(inner, dtype),
            "w2": normal(inner, width, spread=inner ** -0.5), "b2": np.zeros(width, dtype),
            "out": normal(width, vocabulary, spread=1.0),  # chi vota è lungo 1: voti che partono con scarto 1
            "bias": np.zeros(vocabulary, dtype),
        }
        self.codes = np.zeros((0, width), dtype)  # il livello: cresce da sé
        self.centre = np.zeros(width, dtype)  # media di ciò che è capito: si toglie, così le direzioni si distinguono
        self.uses = np.zeros(0, np.int64)

    def understand(self, around):
        """Ciò che il modello ha capito del buco: un vettore lungo 1."""
        w = self.weights
        seen = w["tokens"][around]  # buchi × posti × larghezza
        mixed = (seen * w["places"]).mean(1)
        inside = mixed @ w["w1"] + w["b1"]
        active = np.maximum(inside, 0)
        raw = active @ w["w2"] + w["b2"] - self.centre
        length = np.linalg.norm(raw, axis=1, keepdims=True)
        return raw / length, (around, seen, mixed, inside, active, length)

    def choose(self, meant, grow):
        """Il codice di ogni buco: il più simile a ciò che è capito. Il primo codice nasce dal primo buco."""
        if grow and not len(self.codes):
            self.codes, self.uses = meant[:1].copy(), np.zeros(1, np.int64)
        return (meant @ self.codes.T).argmax(1)

    def grow(self, meant, code, wanted):
        """Nasce un codice quando il livello fa perdere al modello ciò che sapeva: se in media il voto dal codice è peggiore
        di almeno GAIN bit del voto da ciò che il modello ha capito. Uno per passo: dove si perde di più, fatto della media di
        ciò che hanno capito i buchi del codice peggiore che perdono almeno GAIN. Vero se è nato."""
        out, bias, rows = self.weights["out"], self.weights["bias"], np.arange(len(wanted))
        lost = []
        for level in (self.codes[code], meant):
            scores = level @ out + bias
            scores -= scores.max(1, keepdims=True)
            lost.append(np.log(np.exp(scores).sum(1)) - scores[rows, wanted])
        gain = (lost[0] - lost[1]) / np.log(2)
        if gain.mean() < GAIN:
            return False
        total = np.bincount(code, weights=gain, minlength=len(self.codes))
        losing = (code == total.argmax()) & (gain >= GAIN)
        if not losing.any():
            return False
        born = meant[losing].mean(0)
        self.codes = np.concatenate([self.codes, (born / np.linalg.norm(born))[None].astype(self.dtype)])
        self.uses = np.append(self.uses, 0)
        return True

    def forward(self, around, grow=False):
        meant, kept = self.understand(around)
        code = self.choose(meant, grow) if self.coded else None
        level = self.codes[code] if self.coded else meant
        scores = level @ self.weights["out"] + self.weights["bias"]
        return scores, (meant, code, level, kept)

    def loss(self, around, wanted, grow=False, straight=True):
        """(errore in nat, pendenze, codici) — l'errore conta anche quanto ciò che è capito è lontano dal codice.
        straight: l'errore del voto passa dritto attraverso il codice fino all'encoder (il codice è una scelta, non ha
        pendenza vera); False solo per il controllo, che misura le pendenze vere."""
        scores, (meant, code, level, kept) = self.forward(around, grow)
        w, slopes, many = self.weights, {"out": 0.0, "bias": 0.0}, len(wanted)

        def vote(level, scores):
            """Errore del voto e pendenze di out/bias; ritorna la pendenza verso `level`."""
            shifted = scores - scores.max(1, keepdims=True)
            chances = np.exp(shifted)
            chances /= chances.sum(1, keepdims=True)
            lost = float(-np.log(chances[np.arange(many), wanted] + 1e-30).mean())
            chances[np.arange(many), wanted] -= 1
            chances /= many
            slopes["out"] = slopes["out"] + level.T @ chances
            slopes["bias"] = slopes["bias"] + chances.sum(0)
            return lost, chances @ w["out"].T

        error, d_level = vote(level, scores)
        d_meant = d_level if straight or not self.coded else 0.0  # passa dritto attraverso il codice
        if self.coded:  # anche ciò che è capito vota da solo: così si vede quando il codice fa perdere qualcosa
            alone, d_alone = vote(meant, meant @ w["out"] + w["bias"])
            gap = meant - level
            error += alone + PULL * float((gap ** 2).sum(1).mean())
            d_meant = d_meant + d_alone + 2 * PULL * gap / many
        around, seen, mixed, inside, active, length = kept
        d_raw = (d_meant - meant * (meant * d_meant).sum(1, keepdims=True)) / length
        slopes["w2"], slopes["b2"] = active.T @ d_raw, d_raw.sum(0)
        d_inside = (d_raw @ w["w2"].T) * (inside > 0)
        slopes["w1"], slopes["b1"] = mixed.T @ d_inside, d_inside.sum(0)
        d_mixed = (d_inside @ w["w1"].T)[:, None, :] / around.shape[1]
        slopes["places"] = (d_mixed * seen).sum(0)
        slopes["tokens"] = np.zeros_like(w["tokens"])
        np.add.at(slopes["tokens"], around, d_mixed * w["places"])
        return error, slopes, (meant, code, kept)

    def settle(self, kept):
        """La media si sposta piano verso ciò che è capito adesso (niente pendenze: per il passo è fissa)."""
        raw = kept[4] @ self.weights["w2"] + self.weights["b2"]
        self.centre += FOLLOW * (raw.mean(0) - self.centre)

    def follow(self, meant, code):
        """Ogni codice usato si sposta un poco verso ciò che i suoi buchi hanno capito (niente pendenze)."""
        used, where = np.unique(code, return_inverse=True)
        sums = np.zeros((len(used), self.codes.shape[1]), self.dtype)
        np.add.at(sums, where, meant)
        target = sums / np.bincount(where)[:, None]
        moved = self.codes[used] + FOLLOW * (target - self.codes[used])
        self.codes[used] = moved / np.linalg.norm(moved, axis=1, keepdims=True)
        np.add.at(self.uses, code, 1)

    def save(self, path):
        np.savez(path, codes=self.codes, uses=self.uses, centre=self.centre, **self.weights)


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
    """Pendenze contro differenze finite, su un modello minuscolo in float64, nei due modi."""
    rng = np.random.default_rng(3)
    worst = {}
    for coded in (False, True):
        model = Encoder(coded, vocabulary=23, side=3, width=6, inner=9, dtype=np.float64, seed=5)
        around, wanted = rng.integers(0, 23, (7, 6)), rng.integers(0, 23, 7)
        if coded:  # codici fissati prima, poi niente nascite: il codice scelto non cambia sotto il ritocco
            model.choose(model.understand(around)[0], grow=True)
        _, slopes, _ = model.loss(around, wanted, straight=False)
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
        worst["codici" if coded else "continuo"] = gap
    passed = all(gap < 1e-6 for gap in worst.values())
    print("controllo " + ("passato" if passed else "FALLITO") + ": " +
          ", ".join(f"{mode} scarto {gap:.1e}" for mode, gap in worst.items()))
    return passed


def half_in(uses):
    """In quanti codici sta metà degli usi."""
    ordered = np.sort(uses)[::-1]
    return int(np.searchsorted(np.cumsum(ordered), ordered.sum() / 2) + 1) if ordered.sum() else 0


def exam(model, around, wanted):
    scores, (meant, code, _, _) = model.forward(around)
    shifted = scores - scores.max(1, keepdims=True)
    chance = shifted[np.arange(len(wanted)), wanted] - np.log(np.exp(shifted).sum(1))
    return float(-chance.mean() / np.log(2)), float((scores.argmax(1) == wanted).mean()), code


def run(mode, steps, seen, unseen, names):
    coded = mode == "codici"
    model, rng = Encoder(coded), np.random.default_rng(SEED)
    optimizer = Adam(model.weights)
    test_around, test_wanted = holes(unseen, EXAM, np.random.default_rng(SEED + 1))
    print(f"\n== {mode}: {sum(value.size for value in model.weights.values()):,} parametri".replace(",", "."))
    started, marks = time.perf_counter(), {round(steps * (part + 1) / MARKS) for part in range(MARKS)}
    for step in range(steps):
        around, wanted = holes(seen, BATCH, rng)
        _, slopes, (meant, code, kept) = model.loss(around, wanted, grow=coded)
        optimizer.step(model.weights, slopes, rate_at(step, steps))
        model.settle(kept)
        if coded:
            model.follow(meant, code)
            model.grow(meant, code, wanted)
        if step + 1 in marks:
            bits, right, code = exam(model, test_around, test_wanted)
            line = f"  {step + 1:>6}  {bits:.3f} bit  {right:5.1%}"
            if coded:
                used = np.bincount(code, minlength=len(model.codes))
                line += (f"  codici nati {len(model.codes)}, usati all'esame {int((used > 0).sum())}, "
                         f"metà dell'esame in {half_in(used)}")
            print(line + f"  {time.perf_counter() - started:.0f} s", flush=True)
    bits, right, code = exam(model, test_around, test_wanted)
    OUTPUT.mkdir(exist_ok=True)
    model.save(OUTPUT / f"encoder_{mode}.npz")
    if coded:
        show(model, code, test_wanted, names)
    spent = time.perf_counter() - started
    return {"modo": mode, "bit": bits, "giusti": right, "codici": len(model.codes) if coded else 0,
            "metà in": half_in(np.bincount(code, minlength=len(model.codes))) if coded else 0,
            "buchi/s": steps * BATCH / spent, "minuti": spent / 60}


def show(model, code, wanted, names):
    """I codici più usati all'esame: cosa c'era davvero nei buchi, e cosa il codice vota di più."""
    used = np.bincount(code, minlength=len(model.codes))
    votes = model.codes @ model.weights["out"] + model.weights["bias"]
    word = lambda token: repr(names[token]) if token else "«fine»"
    print("\n  codici più usati all'esame (buchi: token nascosti più frequenti | voto: i token più votati)")
    for place in np.argsort(-used)[:20]:
        if not used[place]:
            break
        counted = np.bincount(wanted[code == place], minlength=len(names))
        inside = [token for token in counted.argsort()[::-1][:8] if counted[token]]
        top = votes[place].argsort()[::-1][:8]
        print(f"  {int(place):>5} ({int(used[place])} buchi)  buchi: {' '.join(word(t) for t in inside)}"
              f"  | voto: {' '.join(word(t) for t in top)}")


def main():
    if sys.argv[1:2] == ["controllo"]:
        sys.exit(0 if check() else 1)
    if not check():
        sys.exit(1)
    numbers = [word for word in sys.argv[1:] if word.isdigit()]
    steps = int(numbers[0]) if numbers else STEPS
    modes = [word for word in sys.argv[1:] if not word.isdigit()] or ["continuo", "codici"]
    with np.load(TOKENS) as saved:
        seen, unseen = saved["seen"], saved["unseen"]
    names = pieces()
    print(f"Encoder 0.1: buco fra {SIDE} + {SIDE} token, larghezza {WIDTH}, {steps} correzioni da {BATCH} buchi; "
          f"testo {len(seen):,} token, esame {EXAM} buchi mai visti".replace(",", "."))
    results = [run(mode, steps, seen, unseen, names) for mode in modes]
    print(f"\n{'modo':<10}{'bit':>8}{'giusti':>9}{'codici':>8}{'metà in':>9}{'buchi/s':>10}{'minuti':>8}")
    for found in results:
        print(f"{found['modo']:<10}{found['bit']:>8.3f}{found['giusti']:>9.1%}{found['codici']:>8}"
              f"{found['metà in']:>9}{found['buchi/s']:>10.0f}{found['minuti']:>8.1f}")


if __name__ == "__main__":
    main()
