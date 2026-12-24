"""I testi italiani, e le finestre di token che il modello legge.

Fonti semplici, per cominciare: frasi brevi (tatoeba), discorsi (ted2020), fiabe (fairytaleqa).
"""

import json
from pathlib import Path

import numpy as np

TOGETHER = 20  # righe di un discorso che fanno un testo: sono di seguito
APART = 100  # un testo ogni tanti resta fuori: è quello mai visto


def texts(corpus):
    """Tutti i testi di tutte le fonti."""
    corpus = Path(corpus)
    found = [line.strip() for line in open(corpus / "tatoeba/it.txt", encoding="utf-8")]
    lines = [line.strip() for line in open(corpus / "ted2020/it.txt", encoding="utf-8")]
    found += [" ".join(line for line in lines[start:start + TOGETHER] if line) for start in range(0, len(lines), TOGETHER)]
    tales = json.loads((corpus / "fairytaleqa/train.json").read_text(encoding="utf-8"))
    found += [tale["story_section"].strip() for tale in tales]  # la stessa pagina torna per ogni domanda: qui sotto resta una volta
    return [text for text in dict.fromkeys(found) if text]


def windows(tokens, context):
    """I token di seguito, tagliati in finestre: ognuna ha un token in più, l'ultimo da prevedere."""
    many = (len(tokens) - 1) // context
    return np.lib.stride_tricks.sliding_window_view(tokens, context + 1)[::context][:many]


def batches(tokens, context, batch, seed):
    """Gruppi di (letti, da prevedere) senza fine; a ogni passata un ordine nuovo, sempre lo stesso a parità di seme."""
    cut, order = windows(tokens, context), np.random.default_rng(seed)
    while True:
        places = order.permutation(len(cut))
        for start in range(0, len(places) - batch + 1, batch):
            group = cut[places[start:start + batch]].astype(np.int64)
            yield group[:, :-1], group[:, 1:]
