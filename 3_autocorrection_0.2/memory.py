"""La memoria a righe, seconda versione: prende il posto della rete in un blocco.

    q = norma(x·W_q), tagliata in due metà q₁ e q₂                  (la norma: le domande si spargono su tutte le chiavi)
    s₁ = q₁·K₁ᵀ, s₂ = q₂·K₂ᵀ                                         SIDE chiavi per metà, SIDE² righe in tutto
    le POOL migliori di ogni metà → POOL² coppie (i, j), punteggio z = s₁[i] + s₂[j]
    w = sparsemax(z): pesi ≥ 0 che sommano a 1; le coppie sotto una soglia τ pesano zero esatto
    uscita = Σ w·V[i·SIDE + j]                                       solo le righe con w > 0

Quante righe legge un token non lo decide un numero: lo decidono i punteggi (domanda netta → poche, vaga → tante).
POOL è solo un tetto di calcolo: `cut` conta i token per cui una coppia lasciata fuori avrebbe potuto superare τ.
I punteggi di tutte le chiavi (il lavoro grande: stessa operazione su migliaia di chiavi) li fa `search`:
il processore (`OnProcessor`) o la scheda grafica (`OnCard`). Le pendenze toccano solo le righe lette (`found`),
e solo quelle si correggono (`Rows`).
"""

import threading

import numpy as np

from layers import Linear, Norm, Weight

SCORES = """#version 310 es
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Q { vec4 q[]; };
layout(std430, binding = 1) readonly buffer K { vec4 k[]; };
layout(std430, binding = 2) writeonly buffer S { float s[]; };
uniform uint side;
void main() {
    uint key = gl_GlobalInvocationID.x, token = gl_GlobalInvocationID.y;
    uint part = key / side;
    vec4 sum = vec4(0.0);
    for (uint i = 0u; i < QUARTERu; i++) sum += q[(token * 2u + part) * QUARTERu + i] * k[key * QUARTERu + i];
    s[token * 2u * side + key] = sum.x + sum.y + sum.z + sum.w;
}
"""


class OnProcessor:
    """Punteggi di tutte le chiavi sul processore: token × 2 × SIDE."""

    name = "processore"

    def __call__(self, query, keys):
        return np.matmul(query.transpose(1, 0, 2), keys.transpose(0, 2, 1)).transpose(1, 0, 2)


class OnCard:
    """Gli stessi punteggi sulla scheda grafica. Un filo alla volta: chi aspetta il lucchetto intanto non fa niente,
    ma gli altri fili lavorano sul processore (attenzione, righe) nello stesso momento."""

    name = "scheda"

    def __init__(self, side, half):
        from card import Card
        assert side % 32 == 0 and half % 4 == 0, "la scheda vuole SIDE multiplo di 32 e HALF multiplo di 4"
        self.card, self.side, self.half = Card(), side, half
        self.program = self.card.program(SCORES.replace("QUARTER", str(half // 4)))
        self.blocks, self.room, self.lock = {}, 0, threading.Lock()
        self.card.leave()  # la scheda non resta al filo principale: la prende chi cerca

    def __call__(self, query, keys):
        tokens = len(query)
        with self.lock:
            self.card.enter()
            try:
                if tokens > self.room:
                    self.card.drop([self.blocks[place] for place in (0, 2) if place in self.blocks])
                    self.blocks[0] = self.card.block(tokens * 2 * self.half)
                    self.blocks[2] = self.card.block(tokens * 2 * self.side)
                    self.room = tokens
                if 1 not in self.blocks:
                    self.blocks[1] = self.card.block(keys.size)
                self.card.give(self.blocks[0], query)
                self.card.give(self.blocks[1], keys)  # le chiavi cambiano a ogni correzione: 1 MB, si ridanno
                self.card.run(self.program, self.blocks, 2 * self.side // 64, {"side": self.side}, layers=tokens)
                found = self.card.take(self.blocks[2], tokens * 2 * self.side)
            finally:
                self.card.leave()
        return found.reshape(tokens, 2, self.side)


def sparsemax(z):
    """(pesi, soglia τ) per ogni riga di z: w = max(z − τ, 0) con Σw = 1 (Martins e Astudillo, 2016)."""
    order = -np.sort(-z, axis=1)
    total = np.cumsum(order, 1)
    inside = 1 + np.arange(1, z.shape[1] + 1) * order > total  # vero per le prime k, poi falso
    many = inside.sum(1)
    tau = (total[np.arange(len(z)), many - 1] - 1) / many
    return np.maximum(z - tau[:, None], 0), tau


class Memory:
    def __init__(self, chance, width, side, pool, half, kind, spread, values=None):
        self.side, self.pool, self.half = side, pool, half
        self.ask = Linear(chance, width, 2 * half, kind, width ** -0.5)
        self.norm = Norm(2 * half, kind)
        self.keys = [Weight(chance.normal(0, half ** -0.5, (side, half)).astype(kind)) for _ in range(2)]
        if values is None:  # a pezzi da float32: 4 milioni di righe in float64 non entrerebbero
            values = chance.standard_normal((side * side, width), dtype=np.float32)
            values *= spread
            values = values.astype(kind, copy=False)
        self.values = values  # le righe: fuori da `weights`, condivise fra i fili
        self.weights = self.ask.weights + self.norm.weights + self.keys
        self.search = OnProcessor()
        self.found = []  # (righe lette, loro pendenze) dall'ultimo passo di Rows
        self.tokens = self.read = self.most = self.cuts = 0  # per le misure: token, righe lette, massimo, tagli

    def best(self, score):
        """Le POOL colonne migliori di ogni riga di `score`, e i loro punteggi."""
        place = np.argpartition(-score, self.pool - 1, axis=1)[:, :self.pool]
        return place, np.take_along_axis(score, place, 1)

    def forward(self, x):
        self.shape = x.shape
        self.query = self.norm.forward(self.ask.forward(x)).reshape(-1, 2, self.half)
        keys = np.stack([key.value for key in self.keys])  # la scheda li porta a float32 da sé
        score = self.search(np.ascontiguousarray(self.query), keys).astype(x.dtype, copy=False)
        (first, one), (second, two) = self.best(score[:, 0]), self.best(score[:, 1])
        pairs = (one[:, :, None] + two[:, None, :]).reshape(len(score), -1)
        weight, tau = sparsemax(pairs)
        self.cut = (one.min(1) + two.max(1) > tau) | (one.max(1) + two.min(1) > tau)  # una coppia fuori poteva entrare
        reach = int((weight > 0).sum(1).max())
        chosen = np.argpartition(-weight, reach - 1, axis=1)[:, :reach]
        self.share = np.take_along_axis(weight, chosen, 1)
        self.picked = [np.take_along_axis(first, chosen // self.pool, 1), np.take_along_axis(second, chosen % self.pool, 1)]
        self.rows = self.picked[0] * self.side + self.picked[1]
        self.lines = self.values[self.rows]  # token × righe × larghezza
        return np.einsum("tr,trw->tw", self.share, self.lines).reshape(self.shape)

    def backward(self, slope):
        flat = slope.reshape(-1, slope.shape[-1])
        live = self.share > 0
        self.found.append((self.rows[live], (self.share[:, :, None] * flat[:, None, :])[live]))
        count = live.sum(1)
        self.tokens, self.read = self.tokens + len(count), self.read + int(count.sum())
        self.most, self.cuts = max(self.most, int(count.max())), self.cuts + int(self.cut.sum())
        pull = np.einsum("trw,tw->tr", self.lines, flat)
        score = np.where(live, pull - (pull * live).sum(1, keepdims=True) / count[:, None], 0)  # sparsemax all'indietro
        asked = []
        for part, (key, picked) in enumerate(zip(self.keys, self.picked)):
            asked.append(np.einsum("tr,trh->th", score, key.value[picked]))
            np.add.at(key.slope, picked.ravel(), (score[:, :, None] * self.query[:, part][:, None, :]).reshape(-1, self.half))
        asked = np.stack(asked, 1).reshape(*self.shape[:-1], 2 * self.half)
        return self.ask.backward(self.norm.backward(asked))


class Rows:
    """Corregge solo le righe lette. Ogni riga tiene un numero (media dei quadrati delle sue pendenze) e quante volte
    è stata corretta: si muove come con Adam senza primo momento, ma solo quando la si è letta. Niente tirata verso
    zero: una riga non letta non cambia, non si consuma.
    """

    def __init__(self, memory, second=0.95):
        self.memory, self.second = memory, second
        many = len(memory.values)
        self.wave, self.turns, self.reads = np.zeros(many, np.float32), np.zeros(many, np.int32), np.zeros(many, np.int64)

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
        late = 1 - self.second ** self.turns[touched].astype(np.float64)
        step = whole / (np.sqrt(self.wave[touched] / late)[:, None] + 1e-8)
        self.memory.values[touched] -= (pace * step).astype(self.memory.values.dtype)
