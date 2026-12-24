"""Controlla la memoria a righe (sparsemax, norma sulla domanda) in pochi secondi. Se qualcosa non torna si ferma qui.

1. Senza memoria e con memoria: le pendenze di tutti i pesi del nucleo sono quelle vere (spostando un peso alla volta).
2. Le pendenze delle righe (in `found`) sono quelle vere, e cadono solo sulle righe lette.
3. La squadra di fili trova le stesse pendenze di un filo solo, righe comprese.
4. Un passo di `Rows` muove solo le righe lette e abbassa l'errore.
5. Salvare e ricaricare ridà lo stesso modello.
6. sparsemax: pesi ≥ 0 che sommano a 1, zeri veri sotto la soglia.
7. Se il corpo ha la scheda: i punteggi della scheda sono quelli del processore.

    python3 -B check.py
"""

import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "1_paradigm"))

from loss import loss
from memory import OnProcessor, Rows, sparsemax
from model import Transformer
from optimizer import AdamW
from team import Team

SHIFT = 1e-5
MEMORY = (4, 3, 4)  # 16 righe, 3 candidate per metà (9 coppie), chiavi a metà da 4


def small(memory):
    chance = np.random.default_rng(3)
    model = Transformer(11, 6, 8, 2, 3, seed=3, kind=np.float64, memory=memory)
    for weight in model.weights:  # lontano dalla partenza, dove quasi tutto è zero
        weight.value += chance.normal(0, 0.3, weight.value.shape)
    if memory:
        model.rows.values += chance.normal(0, 0.3, model.rows.values.shape)
    return model, chance.integers(0, 11, (3, 6)), chance.integers(0, 11, (3, 6))


def dense(model):
    """Le pendenze delle righe, sommate in una matrice piena."""
    whole = np.zeros_like(model.rows.values)
    for rows, slopes in model.rows.found:
        np.add.at(whole, rows, slopes)
    return whole


def numeric(values, slopes, error, places):
    chance, worst = np.random.default_rng(5), 0.0
    flat, slope = values.reshape(-1), slopes.reshape(-1)
    for place in chance.choice(places, min(8, len(places)), replace=False):
        kept = flat[place]
        flat[place] = kept + SHIFT
        above = error()
        flat[place] = kept - SHIFT
        below = error()
        flat[place] = kept
        worst = max(worst, abs((above - below) / (2 * SHIFT) - slope[place]))
    return worst


def main():
    worst = rows_worst = 0.0
    for memory in (None, MEMORY):
        model, read, wanted = small(memory)
        model.learn(read, wanted)
        error = lambda: loss(model.forward(read), wanted)[0]
        for weight in model.weights[:-4]:  # senza le norme delle uscite locali, che qui non servono
            worst = max(worst, numeric(weight.value, weight.slope, error, np.arange(weight.value.size)))
        if memory:
            whole = dense(model)
            read_rows = np.unique(np.concatenate([rows for rows, _ in model.rows.found]))
            width = whole.shape[1]
            places = (read_rows[:, None] * width + np.arange(width)).ravel()
            rows_worst = numeric(model.rows.values, whole, error, places)
            unread = np.setdiff1d(np.arange(len(whole)), read_rows)
            assert not whole[unread].any(), "righe non lette con pendenza"
    assert worst < 1e-7, f"nucleo: pendenze sbagliate, scarto {worst:.1e}"
    assert rows_worst < 1e-7, f"righe: pendenze sbagliate, scarto {rows_worst:.1e}"

    model, read, wanted = small(MEMORY)
    model.learn(read, wanted)
    alone, alone_rows = [weight.slope.copy() for weight in model.weights], dense(model)
    for weight in model.weights:
        weight.slope[...] = 0
    model.rows.found = []
    team = Team(model, 3)
    team.read(read, wanted)
    team_worst = max(float(np.abs(weight.slope - kept).max()) for weight, kept in zip(model.weights, alone))
    together = sum((dense(each) for each in team.models), np.zeros_like(alone_rows))
    team_worst = max(team_worst, float(np.abs(together - alone_rows).max()))
    assert team_worst < 1e-12, f"squadra: pendenze diverse da un filo solo, scarto {team_worst:.1e}"

    for weight in model.weights:
        weight.slope[...] = 0
    for each in team.models:
        each.rows.found = []
    first_read = sum(each.rows.read for each in team.models)
    before_values = model.rows.values.copy()
    before = loss(model.forward(read), wanted)[0]
    team.read(read, wanted)
    read_rows = np.unique(np.concatenate([rows for each in team.models for rows, _ in each.rows.found]))
    teacher, rows = AdamW(model.weights, 0.1, 1.0), Rows(model.rows)
    teacher.step(1e-2, team)
    rows.step(1e-2, [each.rows for each in team.models])
    after = loss(model.forward(read), wanted)[0]
    moved = np.flatnonzero(np.abs(model.rows.values - before_values).sum(1))
    assert set(moved) <= set(read_rows) and len(moved), "Rows ha mosso righe non lette"
    assert after < before, f"un passo non abbassa l'errore: {before:.4f} → {after:.4f}"
    assert rows.reads.sum() == sum(each.rows.read for each in team.models) - first_read, "letture contate male"

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.npz"
        model.save(path)
        again = Transformer.load(path)
        same = np.abs(again.forward(read) - model.forward(read)).max()
    assert same < 1e-4, f"salvato e ricaricato diverso: {same:.1e}"

    weights, tau = sparsemax(np.random.default_rng(7).normal(0, 2, (50, 40)))
    assert np.allclose(weights.sum(1), 1) and (weights >= 0).all() and (weights == 0).any(), "sparsemax sbagliata"
    reading = (weights > 0).sum(1)

    card = "scheda assente: controllo saltato"
    try:
        from memory import OnCard
        on_card = OnCard(64, 8)
    except (SystemExit, OSError) as reason:
        card += f" ({str(reason)[:60]})"
    else:
        chance = np.random.default_rng(9)
        query, keys = chance.normal(0, 1, (300, 2, 8)).astype(np.float32), chance.normal(0, 1, (2, 64, 8)).astype(np.float32)
        gap = float(np.abs(on_card(query, keys) - OnProcessor()(query, keys)).max())
        assert gap < 1e-4, f"scheda: punteggi diversi dal processore, scarto {gap:.1e}"
        card = f"scheda {on_card.card.name}: punteggi uguali al processore (scarto {gap:.0e})"

    print(f"controllo passato: nucleo giusto con e senza memoria (scarto {worst:.0e}); righe giuste e solo le lette "
          f"(scarto {rows_worst:.0e}); squadra uguale a un filo (scarto {team_worst:.0e}); un passo muove {len(moved)} "
          f"righe lette su {len(model.rows.values)} e l'errore scende {before:.4f} → {after:.4f}; salvato e ricaricato uguale; "
          f"sparsemax legge da {reading.min()} a {reading.max()} su 40; {card}")


if __name__ == "__main__":
    main()
