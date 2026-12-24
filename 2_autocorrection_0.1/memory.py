"""La memoria a righe: prende il posto della rete in un blocco. Il sapere sta in righe che si possono indirizzare.

    q = x·W_q, tagliata in due metà q₁ e q₂
    s₁ = q₁·K₁ᵀ, s₂ = q₂·K₂ᵀ                le chiavi a due metà: SIDE chiavi per metà, SIDE² righe in tutto
    le READ migliori di ogni metà → READ² coppie (i, j), punteggio s₁[i] + s₂[j]; restano le READ migliori
    riga = i·SIDE + j,  w = softmax(punteggi delle READ righe)
    uscita = Σ w·V[riga]

Si cerca fra 2·SIDE chiavi invece che fra SIDE² righe. Ogni token legge READ righe su SIDE²: le pendenze toccano
solo quelle (`found`), e solo quelle si correggono (`Rows`). La scelta delle migliori non ha pendenza; i punteggi sì.
"""

import numpy as np

from layers import Linear, Weight


class Memory:
    def __init__(self, chance, width, side, read, half, kind, spread):
        self.side, self.read, self.half = side, read, half
        self.ask = Linear(chance, width, 2 * half, kind, width ** -0.5)  # la domanda: ampiezza piena, non 0,02
        self.keys = [Weight(chance.normal(0, half ** -0.5, (side, half)).astype(kind)) for _ in range(2)]
        self.values = chance.normal(0, spread, (side * side, width)).astype(kind)  # le righe: fuori da `weights`
        self.weights = self.ask.weights + self.keys
        self.found = []  # (righe lette, loro pendenze) dall'ultimo passo dell'ottimizzatore

    def best(self, score):
        """Le READ colonne migliori di ogni riga di `score`, e i loro punteggi."""
        place = np.argpartition(-score, self.read - 1, axis=1)[:, :self.read]
        return place, np.take_along_axis(score, place, 1)

    def forward(self, x):
        self.shape = x.shape
        query = self.ask.forward(x).reshape(-1, 2 * self.half)
        self.halves = [query[:, :self.half], query[:, self.half:]]
        (first, one), (second, two) = (self.best(part @ key.value.T) for part, key in zip(self.halves, self.keys))
        pairs = (one[:, :, None] + two[:, None, :]).reshape(len(query), -1)
        chosen, score = self.best(pairs)
        self.picked = [np.take_along_axis(first, chosen // self.read, 1), np.take_along_axis(second, chosen % self.read, 1)]
        self.rows = self.picked[0] * self.side + self.picked[1]
        score = np.exp(score - score.max(1, keepdims=True))
        self.share = score / score.sum(1, keepdims=True)
        self.lines = self.values[self.rows]  # token × READ × larghezza
        return np.einsum("tr,trw->tw", self.share, self.lines).reshape(self.shape)

    def backward(self, slope):
        flat = slope.reshape(-1, slope.shape[-1])
        self.found.append((self.rows.ravel(), (self.share[:, :, None] * flat[:, None, :]).reshape(-1, flat.shape[1])))
        share = np.einsum("trw,tw->tr", self.lines, flat)
        score = self.share * (share - (self.share * share).sum(1, keepdims=True))
        asked = []
        for part, key, picked in zip(self.halves, self.keys, self.picked):
            asked.append(np.einsum("tr,trh->th", score, key.value[picked]))
            np.add.at(key.slope, picked.ravel(), (score[:, :, None] * part[:, None, :]).reshape(-1, self.half))
        return self.ask.backward(np.concatenate(asked, 1).reshape(*self.shape[:-1], -1))


class Rows:
    """Corregge solo le righe lette. Ogni riga tiene un numero (media dei quadrati delle sue pendenze) e quante volte
    è stata corretta: si muove come con Adam senza primo momento, ma solo quando la si è letta. Niente tirata verso
    zero: una riga non letta non cambia, non si consuma.
    """

    def __init__(self, memory, second=0.95):
        self.memory, self.second = memory, second
        many = len(memory.values)
        self.wave, self.turns, self.reads = np.zeros(many), np.zeros(many, np.int64), np.zeros(many, np.int64)

    @property
    def size(self):
        return self.wave.size + self.turns.size

    def step(self, pace, memories):
        """`memories`: la memoria dello stesso blocco in tutti i fili (stessi valori, pendenze proprie)."""
        rows = np.concatenate([row for each in memories for row, _ in each.found])
        slopes = np.concatenate([slope for each in memories for _, slope in each.found])
        for each in memories:
            each.found = []
        touched, where = np.unique(rows, return_inverse=True)
        whole = np.zeros((len(touched), slopes.shape[1]))
        np.add.at(whole, where, slopes)
        np.add.at(self.reads, rows, 1)  # quante volte ogni riga è stata letta in tutto
        self.turns[touched] += 1
        self.wave[touched] = self.second * self.wave[touched] + (1 - self.second) * (whole * whole).mean(1)
        late = 1 - self.second ** self.turns[touched]
        step = whole / (np.sqrt(self.wave[touched] / late)[:, None] + 1e-8)
        self.memory.values[touched] -= (pace * step).astype(self.memory.values.dtype)
