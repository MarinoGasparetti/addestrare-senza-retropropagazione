"""Il loop transformer 0.1: un giro solo, ripetuto. La profondità la danno i giri, non i pesi.

    domanda = token (o «buco» se nascosto) + posto
    stato   = 0;  n volte: stato = stato + Δ(stato + domanda)     (turn.py: stessi pesi a ogni giro)
    voto    = uscita(norma(stato)) solo nei posti chiesti

Addestramento: n giri scelto a caso a ogni correzione; la correzione torna indietro solo dagli ultimi `back` giri.
Uso (`settle`): nessun numero di giri fissato; ogni finestra gira finché il cambio fra un giro e l'altro si
restringe; quando smette di restringersi si ferma e tiene lo stato di prima. `most` è il tetto del corpo.
"""

import sys

import numpy as np

import config

sys.path.insert(1, str(config.HERE.parent / "6_encoder_0.3"))

from data import WINDOW
from layers import Linear, Norm, Weight
from turn import Turn


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class Loop:
    def __init__(self, vocabulary=config.VOCABULARY, window=WINDOW, width=config.WIDTH, heads=config.HEADS,
                 kind=np.float32, seed=config.SEED):
        chance = np.random.default_rng(seed)
        spread = 0.02 / (2 * config.LOOPS) ** 0.5  # ciò che entra nelle somme parte piccolo
        self.tokens = Weight(chance.normal(0, 0.02, (vocabulary, width)).astype(kind))
        self.hole = Weight(chance.normal(0, 0.02, width).astype(kind))
        self.places = Weight(chance.normal(0, 0.02, (window, width)).astype(kind))
        self.turn = Turn(chance, width, heads, kind, spread)  # solo i pesi: i conti li fanno i gemelli
        self.spare, self.copies = self.turn.twin(), []  # spare: i giri senza ritorno; copies: gli ultimi, con memoria
        self.last, self.head = Norm(width, kind), Linear(chance, width, vocabulary, kind)
        self.weights = [self.tokens, self.hole, self.places] + self.turn.weights \
            + self.last.weights + self.head.weights

    def ask(self, read, hidden):
        return np.where(hidden[..., None], self.hole.value, self.tokens.value[read]) + self.places.value

    def forward(self, read, hidden, asked=None, loops=config.LOOPS, back=0):
        """Voti dei posti chiesti (tutti i nascosti se non detto), dopo `loops` giri; memoria degli ultimi `back`
        (0 = nessuna memoria: solo per guardare; per imparare la dà `loss`). Ogni giro con memoria è un gemello
        con tutti i suoi conti: con back = loops e 64 giri all'esame la memoria del corpo finiva (16/12)."""
        asked = hidden if asked is None else asked
        back = min(back, loops)
        self.read, self.hidden, self.asked, self.kept = read, hidden, asked, back
        given = self.ask(read, hidden)
        state = np.zeros_like(given)
        while len(self.copies) < back:
            self.copies.append(self.turn.twin())
        for step in range(loops):
            mine = step - (loops - back)
            state = (self.spare if mine < 0 else self.copies[mine]).forward(state, given)
        return self.head.forward(self.last.forward(state)[asked])

    def backward(self, slope):
        many, long = self.read.shape
        flat = self.head.backward(slope)
        full = np.zeros((many, long, flat.shape[1]), flat.dtype)
        full[self.asked] = flat
        state, given = self.last.backward(full), 0
        for step in reversed(range(self.kept)):
            state, part = self.copies[step].backward(state)
            given = given + part
        x = given  # lo stato prima degli ultimi giri non riceve nulla: lì la correzione si ferma
        self.places.slope += x.sum(0)
        self.hole.slope += x[self.hidden].sum(0)
        np.add.at(self.tokens.slope, self.read[~self.hidden], x[~self.hidden])

    def loss(self, read, hidden, loops=config.LOOPS, back=config.BACK):
        """Errore medio (nat) sui token nascosti; accumula le pendenze."""
        scores = self.forward(read, hidden, loops=loops, back=back)
        wanted = read[hidden]
        chances = softmax(scores)
        error = float(-np.log(chances[np.arange(len(wanted)), wanted] + 1e-30).mean())
        chances[np.arange(len(wanted)), wanted] -= 1
        self.backward(chances / len(wanted))
        return error

    def forward_loss(self, read, hidden, loops=config.LOOPS):
        scores = self.forward(read, hidden, loops=loops)
        wanted = read[hidden]
        shifted = scores - scores.max(-1, keepdims=True)
        return float((np.log(np.exp(shifted).sum(-1)) - shifted[np.arange(len(wanted)), wanted]).mean())

    def settle(self, read, hidden, asked=None, most=config.MOST):
        """Gira finché ogni finestra si ferma da sé. (voti dei posti chiesti, giri fatti da ogni finestra,
        cambio medio a ogni giro). Cambio = |stato nuovo − stato| / |stato|, per finestra."""
        asked = hidden if asked is None else asked
        given = self.ask(read, hidden)
        state = self.spare.forward(np.zeros_like(given), given)
        moving = np.ones(len(read), bool)
        used, last, changes = np.ones(len(read), int), np.full(len(read), np.inf), []
        while moving.any() and used.max() < most:
            new = state.copy()
            new[moving] = self.spare.forward(state[moving], given[moving])
            change = np.full(len(read), np.nan)
            change[moving] = np.sqrt(((new[moving] - state[moving]) ** 2).sum((1, 2)) / (state[moving] ** 2).sum((1, 2)))
            changes.append(float(np.nanmean(change)))
            calm = moving & (change >= last)  # il cambio non si restringe più: si ferma, tiene lo stato di prima
            go = moving & ~calm
            state[go] = new[go]
            used[go] += 1
            last[go] = change[go]
            moving = go
        return self.head.forward(self.last.forward(state)[asked]), used, changes

    def zero(self):
        for weight in self.weights:
            weight.slope[...] = 0

    def save(self, path):
        np.savez(path, *[weight.value for weight in self.weights])

    def load(self, path):
        with np.load(path) as saved:
            for place, weight in enumerate(self.weights):
                weight.value[...] = saved[f"arr_{place}"]
        return self
