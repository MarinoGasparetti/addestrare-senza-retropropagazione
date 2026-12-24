"""Il Transformer intero (GPT): token e posti → blocchi → un punteggio per ogni token che può seguire.

La matrice che legge i token è la stessa che dà i punteggi in uscita.
`rank` > 0: le matrici dei blocchi a rango basso (cambio 3). Tre modi di imparare (`learn`, argomento `way`):

    back    retropropagazione classica: l'errore torna indietro per tutti i blocchi, uno dopo l'altro.
    dfa     Direct Feedback Alignment (cambio 1): e = ∂L/∂punteggi; il blocco in cima riceve la pendenza vera,
            ogni altro blocco l riceve subito δ_l = e·B_l (B_l fissa, a caso) come pendenza della sua uscita e si
            corregge dentro di sé; nessuna catena all'indietro fra i blocchi. Anche i token in ingresso: e·B_0.
    local   errore locale (cambio 4): ogni blocco ha il suo obiettivo, prevedere il prossimo token dalla sua uscita
            (norma sua + la tabella dei token): L_l = CE(C·norma_l(h_l), y). La pendenza non passa da un blocco
            al precedente; l'ultimo blocco usa l'uscita vera del modello.
    local2  errore locale con obiettivi condivisi fra blocchi vicini (prova D): la pendenza di L_l passa anche al
            blocco l − 1 e lì si ferma. Ogni blocco impara da L_l + L_(l+1).
`only_forth`: rango basso solo nella rete dei blocchi (prova C), l'attenzione resta piena.
"""

import numpy as np

from block import Block
from layers import Norm, Weight
from loss import loss


class Transformer:
    def __init__(self, vocabulary, context, width, heads, layers, seed, kind=np.float32, rank=0, only_forth=False):
        self.shape = (vocabulary, context, width, heads, layers)
        self.context, self.rank, self.only_forth = context, rank, only_forth
        chance = np.random.default_rng(seed)
        self.tokens = Weight(chance.normal(0, 0.02, (vocabulary, width)).astype(kind))
        self.places = Weight(chance.normal(0, 0.02, (context, width)).astype(kind))
        spread = 0.02 / (2 * layers) ** 0.5  # ogni blocco somma due volte: si parte più piccoli
        self.blocks = [Block(chance, width, heads, context, kind, spread, rank, only_forth) for _ in range(layers)]
        self.last = Norm(width, kind)
        self.heads = [Norm(width, kind) for _ in range(layers - 1)]  # le norme delle uscite locali (solo `local`)
        self.weights = [self.tokens, self.places] + [weight for block in self.blocks for weight in block.weights] + self.last.weights
        self.weights += [weight for head in self.heads for weight in head.weights]
        back = np.random.default_rng(seed + 3)  # le matrici di ritorno di dfa: fisse, non si imparano
        self.feedback = [(back.standard_normal((vocabulary, width)) / vocabulary ** 0.5).astype(kind) for _ in range(layers)]

    def twin(self):
        """Un altro modello sugli stessi pesi, con pendenze sue: per un altro filo."""
        other = Transformer(*self.shape, seed=0, kind=self.tokens.value.dtype, rank=self.rank, only_forth=self.only_forth)
        for mine, its in zip(self.weights, other.weights):
            its.value = mine.value
        other.feedback = self.feedback
        return other

    @property
    def size(self):
        """Parametri imparati che servono a scrivere (senza le norme delle uscite locali)."""
        return sum(weight.value.size for weight in self.weights) - sum(head.gain.value.size * 2 for head in self.heads)

    def start(self, read):
        self.read = read
        return self.tokens.value[read] + self.places.value[:read.shape[1]]

    def score(self, norm, x):
        """Punteggi dei token da uno stato: norma, poi la tabella dei token."""
        h = norm.forward(x)
        return h, (h.reshape(-1, h.shape[-1]) @ self.tokens.value.T).reshape(*x.shape[:-1], -1)

    def forward(self, read):
        """`read`: gruppo × posti. Restituisce gruppo × posti × vocabolario."""
        x = self.start(read)
        for block in self.blocks:
            x = block.forward(x)
        self.x, scores = self.score(self.last, x)
        return scores

    def into_tokens(self, slope):
        """La pendenza che arriva sui vettori d'ingresso va alle righe dei token letti e ai posti."""
        np.add.at(self.tokens.slope, self.read.ravel(), slope.reshape(-1, slope.shape[-1]))
        self.places.slope[:slope.shape[1]] += slope.sum(0)

    def out_of(self, norm, h, flat):
        """Pendenza dei punteggi → tabella dei token e norma; restituisce la pendenza dello stato prima della norma."""
        self.tokens.slope += flat.T @ h.reshape(-1, h.shape[-1])
        return norm.backward((flat @ self.tokens.value).reshape(h.shape))

    def backward(self, slope):
        slope = self.out_of(self.last, self.x, slope.reshape(-1, slope.shape[-1]))
        for block in reversed(self.blocks):
            slope = block.backward(slope)
        self.into_tokens(slope)

    def learn(self, read, wanted, way="back", share=1.0):
        """Un giro avanti e le pendenze, nel modo `way`. Restituisce (errore in nat dell'uscita vera, indovinati)."""
        if way == "back":
            error, right, slope = loss(self.forward(read), wanted)
            self.backward(slope * share)
            return error, right
        if way == "dfa":
            error, right, slope = loss(self.forward(read), wanted)
            flat = slope.reshape(-1, slope.shape[-1]) * share  # e
            top = self.out_of(self.last, self.x, flat)
            for place, block in enumerate(self.blocks):
                signal = top if place == len(self.blocks) - 1 else (flat @ self.feedback[place + 1]).reshape(top.shape)
                block.backward(signal)  # si corregge dentro di sé; ciò che restituisce non va a nessuno
            self.into_tokens((flat @ self.feedback[0]).reshape(top.shape))
            return error, right
        if way in ("local", "local2"):
            x = self.start(read)
            for place, block in enumerate(self.blocks):
                x = block.forward(x)
                final = place == len(self.blocks) - 1
                norm = self.last if final else self.heads[place]
                h, scores = self.score(norm, x)
                error, right, slope = loss(scores, wanted)
                inside = block.backward(self.out_of(norm, h, slope.reshape(-1, slope.shape[-1]) * share))
                low = place
                if way == "local2" and place > 0:  # un blocco più giù, poi si ferma
                    low, inside = place - 1, self.blocks[place - 1].backward(inside)
                if low == 0:
                    self.into_tokens(inside)
                if final:
                    self.x = h
                    return error, right
        raise ValueError(f"modo sconosciuto: {way}")

    def local_errors(self, read, wanted):
        """Gli errori locali di tutti i blocchi (per il controllo)."""
        x, found = self.start(read), []
        for place, block in enumerate(self.blocks):
            x = block.forward(x)
            norm = self.last if place == len(self.blocks) - 1 else self.heads[place]
            found.append(loss(self.score(norm, x)[1], wanted)[0])
        return found

    def save(self, path):
        np.savez(path, shape=self.shape, rank=self.rank, **{f"w{place}": weight.value for place, weight in enumerate(self.weights)})

    @classmethod
    def load(cls, path):
        with np.load(path) as saved:
            model = cls(*saved["shape"].tolist(), seed=0, rank=int(saved["rank"]))
            for place, weight in enumerate(model.weights):
                weight.value[...] = saved[f"w{place}"]
        return model
