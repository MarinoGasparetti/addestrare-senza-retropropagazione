"""AdamW: ogni peso si muove secondo la media delle sue pendenze, divisa per quanto oscillano."""

from math import cos, pi

import numpy as np


def rate(step, steps, warmup, top, low):
    """Il passo: sale diritto per `warmup` correzioni, poi scende a mezzo coseno da `top` a `low`."""
    if step < warmup:
        return top * (step + 1) / warmup
    return low + (top - low) * (1 + cos(pi * min(1, (step - warmup) / max(1, steps - warmup)))) / 2


class AdamW:
    def __init__(self, weights, decay, clip, first=0.9, second=0.95):
        self.weights, self.decay, self.clip, self.first, self.second = weights, decay, clip, first, second
        self.mean = [np.zeros_like(weight.value) for weight in weights]
        self.wave = [np.zeros_like(weight.value) for weight in weights]
        self.turns = 0

    @property
    def memory(self):
        """Numeri che l'ottimizzatore tiene oltre ai pesi: due copie piene."""
        return sum(mean.size + wave.size for mean, wave in zip(self.mean, self.wave))

    def step(self, pace, team):
        """Corregge tutti i pesi e azzera le pendenze; i fili della squadra si dividono i pezzi."""
        self.turns += 1
        early, late = 1 - self.first ** self.turns, 1 - self.second ** self.turns

        def wide(piece):
            slope = self.weights[piece[0]].slope[piece[1]]
            return float(np.vdot(slope, slope))

        shrink = min(1.0, self.clip / (sum(team.each(wide, team.pieces)) ** 0.5 + 1e-6))

        def move(piece):
            place, rows = piece
            value, slope = self.weights[place].value[rows], self.weights[place].slope[rows]
            mean, wave = self.mean[place][rows], self.wave[place][rows]
            slope *= shrink
            mean *= self.first
            mean += (1 - self.first) * slope
            wave *= self.second
            wave += (1 - self.second) * slope * slope
            if value.ndim > 1:  # solo le matrici sono tirate verso zero
                value *= 1 - pace * self.decay
            value -= pace / early * mean / (np.sqrt(wave / late) + 1e-8)
            slope[...] = 0

        team.each(move, team.pieces)


class Adafactor:
    """Cambio 2: niente copie piene di AdamW. Per una matrice G (m × n) del secondo momento restano due vettori:

        r_i ← β·r_i + (1 − β)·media_j(G_ij²)       c_j ← β·c_j + (1 − β)·media_i(G_ij²)       v̂_ij = r_i·c_j / media(r)

    Nessun primo momento (come nell'articolo: anche quello è memoria). La correzione U = G / √v̂ si taglia se la sua
    ampiezza media supera `limit`. I vettori (spostamenti, norme) tengono il loro v intero: sono piccoli.
    """

    def __init__(self, weights, decay, clip, second=0.95, limit=1.0):
        self.weights, self.decay, self.clip, self.second, self.limit = weights, decay, clip, second, limit
        self.rows = [np.zeros(weight.value.shape[0]) if weight.value.ndim > 1 else np.zeros_like(weight.value) for weight in weights]
        self.columns = [np.zeros(weight.value.shape[1]) if weight.value.ndim > 1 else None for weight in weights]
        self.turns = 0

    @property
    def memory(self):
        return sum(row.size for row in self.rows) + sum(column.size for column in self.columns if column is not None)

    def step(self, pace, team):
        self.turns += 1
        late = 1 - self.second ** self.turns
        shrink = min(1.0, self.clip / (sum(float(np.vdot(weight.slope, weight.slope)) for weight in self.weights) ** 0.5 + 1e-6))

        def move(place):
            weight = self.weights[place]
            slope = weight.slope * shrink
            square = slope * slope + 1e-30
            if weight.value.ndim > 1:
                row, column = self.rows[place], self.columns[place]
                row *= self.second
                row += (1 - self.second) * square.mean(1)
                column *= self.second
                column += (1 - self.second) * square.mean(0)
                wave = np.outer(row, column) / (row.mean() * late)
            else:
                wave = self.rows[place]
                wave *= self.second
                wave += (1 - self.second) * square
                wave = wave / late
            step = slope / np.sqrt(wave)
            step /= max(1.0, float(np.sqrt((step * step).mean())) / self.limit)
            if weight.value.ndim > 1:
                weight.value *= 1 - pace * self.decay
            weight.value -= (pace * step).astype(weight.value.dtype)
            weight.slope[...] = 0

        team.each(move, range(len(self.weights)))
