"""Rifà le figure del README dai numeri di risultati.md.

    python3 -B figure/genera.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as Tratto

QUI = Path(__file__).parent
FONDO, INCHIOSTRO, SECONDO, GRIGLIA, BASE = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLU, ARANCIO = "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Arial", "Helvetica Neue", "sans-serif"], "font.size": 9, "svg.fonttype": "path",
                     "text.color": INCHIOSTRO, "axes.edgecolor": BASE, "axes.labelcolor": SECONDO, "xtick.color": SECONDO,
                     "ytick.color": SECONDO, "axes.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 100})


def numero(v, cifre=1):
    return f"{v:.{cifre}f}".replace(".", ",")


def migliaia(v):
    return f"{v:,}".replace(",", ".")


def tela(titolo, sotto, alto=4.2, sinistra=0.09, destra=0.97, sopra=0.80, basso=0.13):
    fig = plt.figure(figsize=(8, alto), facecolor=FONDO)
    ax = fig.add_axes([sinistra, basso, destra - sinistra, sopra - basso], facecolor=FONDO)
    fig.text(0.03, 0.94, titolo, fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.875, sotto, fontsize=9, color=SECONDO, va="center")
    for lato in ("top", "right", "left"):
        ax.spines[lato].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    return fig, ax


def barra(ax, x0, y0, x1, y1, colore, verso):
    sx, sy = abs(ax.transData.transform((1, 1)) - ax.transData.transform((0, 0)))
    a, c, b, d, rx, ry = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1), 4 / sx, 4 / sy
    if verso == "su":
        punti = [(a, b), (a, d - ry), (a, d), (a + rx, d), (c - rx, d), (c, d), (c, d - ry), (c, b), (a, b)]
    else:
        punti = [(a, b), (c - rx, b), (c, b), (c, b + ry), (c, d - ry), (c, d), (c - rx, d), (a, d), (a, b)]
    M, L, C = Tratto.MOVETO, Tratto.LINETO, Tratto.CURVE3
    ax.add_patch(PathPatch(Tratto(punti, [M, L, C, C, L, C, C, L, L]), facecolor=colore, edgecolor="none"))


def spessore(ax, punti=22, verso="su"):
    (a, b), (c, d) = ax.transData.transform((0, 0)), ax.transData.transform((1, 1))
    return punti / abs(c - a) if verso == "su" else punti / abs(d - b)


def salva(fig, nome):
    fig.savefig(QUI / f"{nome}.svg", facecolor=FONDO)
    plt.close(fig)


def prova_lunga():
    nomi = ["Classico\nretropropagazione + AdamW", "D\nerrore locale condiviso + Adafactor", "A\nerrore locale + Adafactor",
            "C\nA + rango basso solo nella rete", "B\nA + rango basso ovunque"]
    bit, sopra = [5.738, 5.824, 5.883, 6.122, 6.215], [0, 0.086, 0.145, 0.384, 0.477]
    fig, ax = tela("A 10.000 correzioni vince il classico", "Bit in più rispetto al classico, su testi mai visti (meno è meglio). A destra i bit di ogni modo", alto=3.7, sinistra=0.34, sopra=0.78, basso=0.12)
    ax.set_xlim(0, 0.6); ax.set_ylim(len(nomi) - 0.5, -0.5); ax.set_yticks(range(len(nomi)), nomi, color=INCHIOSTRO, linespacing=1.35)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5], ["0", "+0,1", "+0,2", "+0,3", "+0,4", "+0,5"]); ax.grid(axis="x", color=GRIGLIA, linewidth=0.8)
    ax.spines["bottom"].set_visible(False); ax.axvline(0, color=BASE, linewidth=0.8)
    w = spessore(ax, 18, "lato")
    for i, (v, b) in enumerate(zip(sopra, bit)):
        if v:
            barra(ax, 0, i - w / 2, v, i + w / 2, BLU, "lato")
            ax.text(v + 0.01, i, f"+{numero(v, 3)}  ·  {numero(b, 3)} bit", va="center")
        else:
            ax.text(0.01, i, f"riferimento  ·  {numero(b, 3)} bit", va="center")
    salva(fig, "prova-lunga")


def sorpasso():
    fig, ax = tela("L'errore locale a 2.000 correzioni sembrava meglio, a 10.000 è peggio", "Distacco dal classico in bit, su testi mai visti. Sotto lo zero: meglio del classico", sopra=0.74)
    ax.set_xlim(0, 11000); ax.set_ylim(-0.12, 0.2); ax.set_xticks([2000, 4000, 8000, 10000], ["2.000", "4.000", "8.000", "10.000"])
    ax.set_yticks([-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2], ["−0,10", "−0,05", "0", "+0,05", "+0,10", "+0,15", "+0,20"]); ax.set_xlabel("Correzioni")
    ax.grid(axis="y", color=GRIGLIA, linewidth=0.8)
    ax.axhline(0, color=SECONDO, linewidth=1.5, dashes=(4, 3)); ax.text(10950, 0.008, "classico", ha="right", va="bottom", color=SECONDO)
    lunga_x, lunga_y = [4000, 8000, 10000], [0.11, 0.13, 0.145]
    ax.plot(lunga_x, lunga_y, color=ARANCIO, linewidth=2, solid_joinstyle="round", solid_capstyle="round")
    ax.plot(lunga_x, lunga_y, "o", color=ARANCIO, markersize=8, markeredgecolor=FONDO, markeredgewidth=2)
    ax.plot(2000, -0.079, "o", color=BLU, markersize=8, markeredgecolor=FONDO, markeredgewidth=2)
    ax.plot(2000, 0.083, "o", color=BASE, markersize=8, markeredgecolor=FONDO, markeredgewidth=2)
    ax.text(2220, -0.079, "−0,079", va="center"); ax.text(2220, 0.083, "+0,083", va="center")
    ax.text(4000, 0.124, "+0,11", ha="center", va="bottom"); ax.text(8000, 0.144, "+0,13", ha="center", va="bottom"); ax.text(10000, 0.159, "+0,145", ha="center", va="bottom")
    voci = [plt.Line2D([0], [0], color=BLU, marker="o", linewidth=0, markersize=7), plt.Line2D([0], [0], color=ARANCIO, marker="o", linewidth=2, markersize=7),
            plt.Line2D([0], [0], color=BASE, marker="o", linewidth=0, markersize=7)]
    fig.legend(voci, ["Errore locale + AdamW (prova breve)", "A: errore locale + Adafactor (prova lunga)", "Solo Adafactor (prova breve)"], loc="upper left",
               bbox_to_anchor=(0.025, 0.845), ncol=3, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    salva(fig, "sorpasso")


def ottimizzatore():
    nomi, valori, colori = ["Pesi del modello", "AdamW", "Adafactor"], [1325824, 2653184, 20288], [BASE, BLU, ARANCIO]
    fig, ax = tela("Adafactor tiene 130 volte meno numeri di AdamW", "Numeri in memoria: i pesi del Transformer piccolo e, in più, quelli tenuti dall'ottimizzatore", alto=3.2, sinistra=0.17, sopra=0.74, basso=0.15)
    ax.set_xlim(0, 3.2e6); ax.set_ylim(len(nomi) - 0.5, -0.5); ax.set_yticks(range(len(nomi)), nomi, color=INCHIOSTRO)
    ax.set_xticks([0, 1e6, 2e6, 3e6], ["0", "1 milione", "2 milioni", "3 milioni"]); ax.grid(axis="x", color=GRIGLIA, linewidth=0.8)
    ax.spines["bottom"].set_visible(False); ax.axvline(0, color=BASE, linewidth=0.8)
    w = spessore(ax, 20, "lato")
    for i, (v, colore) in enumerate(zip(valori, colori)):
        barra(ax, 0, i - w / 2, max(v, 3.2e6 * 0.012), i + w / 2, colore, "lato")
        ax.text(max(v, 3.2e6 * 0.012) + 4e4, i, migliaia(v), va="center")
    salva(fig, "ottimizzatore")


def righe():
    fig = plt.figure(figsize=(8, 3.7), facecolor=FONDO)
    fig.text(0.03, 0.94, "La memoria a righe finisce in poche righe tuttofare", fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.875, "Sopra: quante righe vengono lette almeno una volta. Sotto: dove va metà di tutte le letture", fontsize=9, color=SECONDO, va="center")
    prove = [("65.536 righe, 8 lette a token", 0.384, "38,4% lette", "metà delle letture in 148 righe"),
             ("4.194.304 righe, sparsemax (circa 2 lette a token)", 0.016, "1,6% lette, 98,4% mai lette", "metà delle letture in 45–50 righe")]
    for k, (nome, lette, scritta, meta) in enumerate(prove):
        ax = fig.add_axes([0.14, 0.45 - 0.40 * k, 0.83, 0.26], facecolor=FONDO)
        ax.set_xlim(0, 1); ax.set_ylim(1.6, -0.6); ax.axis("off")
        fig.text(0.03, 0.45 - 0.40 * k + 0.30, nome, fontsize=9.5, fontweight="bold", va="center")
        ax.text(-0.02, 0, "Righe", ha="right", va="center"); ax.text(-0.02, 1, "Letture", ha="right", va="center")
        w = spessore(ax, 20, "lato")
        ax.barh(0, 1, w, color=GRIGLIA); ax.barh(0, lette, w, color=BLU)
        ax.barh(1, 1, w, color=BLU); ax.barh(1, 0.5, w, color=ARANCIO); ax.plot([0.5, 0.5], [1 - w / 2, 1 + w / 2], color=FONDO, linewidth=2)
        ax.text(max(lette, 0.0) + 0.012, 0, scritta, va="center")
        ax.text(0.25, 1, meta, ha="center", va="center"); ax.text(0.75, 1, "l'altra metà, nelle altre righe lette", ha="center", va="center")
    salva(fig, "righe-lette")


def buchi():
    nomi = ["Buco di un token\n1 corpo · 1,3 M esempi", "Buchi lunghi a caso\n1 corpo · 1,3 M esempi", "Buchi lunghi a caso\n4 corpi · 18,4 M esempi"]
    prove = [("Buco di 1 al centro, senza i vicini", [15.04, 9.00, 8.42]), ("Pezzo di 8 token da riempire", [15.82, 8.69, 8.08])]
    colori = [ARANCIO, BLU, BLU]
    fig = plt.figure(figsize=(8, 3.6), facecolor=FONDO)
    fig.text(0.03, 0.94, "Con i buchi lunghi l'encoder impara a usare il testo lontano", fontsize=12, fontweight="bold", va="center")
    fig.text(0.03, 0.875, "Bit a token su testi mai visti (meno è meglio). Linea tratteggiata: la sola frequenza dei token, circa 9,9 bit", fontsize=9, color=SECONDO, va="center")
    for k, (titolo, valori) in enumerate(prove):
        ax = fig.add_axes([0.25 + 0.38 * k, 0.13, 0.33, 0.56], facecolor=FONDO)
        for lato in ("top", "right", "left", "bottom"):
            ax.spines[lato].set_visible(False)
        ax.tick_params(length=0, pad=6); ax.set_axisbelow(True)
        ax.set_xlim(0, 19); ax.set_ylim(2.5, -0.5); ax.set_xticks([0, 5, 10, 15]); ax.grid(axis="x", color=GRIGLIA, linewidth=0.8)
        ax.set_yticks(range(3), nomi if k == 0 else ["", "", ""], color=INCHIOSTRO, linespacing=1.35)
        ax.axvline(0, color=BASE, linewidth=0.8); ax.axvline(9.9, color=SECONDO, linewidth=1.5, dashes=(4, 3))
        fig.text(0.25 + 0.38 * k, 0.755, titolo, fontsize=9.5, fontweight="bold", va="center")
        w = spessore(ax, 18, "lato")
        for i, (v, colore) in enumerate(zip(valori, colori)):
            barra(ax, 0, i - w / 2, v, i + w / 2, colore, "lato")
            ax.text(max(v, 9.9) + 0.4, i, numero(v, 2), va="center")
    salva(fig, "buchi-lunghi")


def schema():
    fig = plt.figure(figsize=(8, 5.4), facecolor=FONDO); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 800); ax.set_ylim(540, 0); ax.axis("off")

    def scatola(x, y, w, h, scritta, pieno="#f9f9f9", forte=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7", facecolor=pieno, edgecolor=BASE, linewidth=1))
        ax.text(x + w / 2, y + h / 2, scritta, fontsize=9.5, fontweight="bold" if forte else "normal", ha="center", va="center")

    def freccia(x0, y0, x1, y1, colore):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=colore, linewidth=1.6, shrinkA=0, shrinkB=0, mutation_scale=10))

    ax.text(24, 30, "Dove passa la correzione: una catena sola, oppure blocco per blocco", fontsize=12, fontweight="bold", va="center")
    ax.text(24, 52, "Transformer piccolo: 4 blocchi da 128, contesto 64, 1,33 M parametri · prove di dicembre 2026", fontsize=9, color=SECONDO, va="center")
    piani = [("Token e posti", 404), ("Blocco 1", 348), ("Blocco 2", 292), ("Blocco 3", 236), ("Blocco 4", 180)]
    for k, (x, titolo, sotto) in enumerate(((12, "Classico: retropropagazione", "L'errore nasce in cima e scende per tutti i blocchi"),
                                           (408, "Errore locale: ogni blocco il suo", "Ogni blocco prevede il prossimo token dalla sua uscita"))):
        ax.add_patch(FancyBboxPatch((x, 72), 380, 384, boxstyle="round,pad=0,rounding_size=12", facecolor="none", edgecolor=GRIGLIA, linewidth=1.5))
        ax.text(x + 18, 96, titolo, fontsize=10.5, fontweight="bold", va="center"); ax.text(x + 18, 116, sotto, fontsize=9, color=SECONDO, va="center")
        colonna = x + 28
        for nome, y in piani:
            scatola(colonna, y, 150, 36, nome, pieno="#eef5fe" if nome.startswith("Blocco") else "#f9f9f9")
        for (_, sotto_y), (_, sopra_y) in zip(piani, piani[1:]):
            freccia(colonna + 55, sotto_y, colonna + 55, sopra_y + 36, BLU)
            if k == 0 or sotto_y == 404:
                freccia(colonna + 95, sopra_y + 36, colonna + 95, sotto_y, ARANCIO)
        if k == 0:
            scatola(colonna, 136, 150, 28, "Uscita", forte=False); scatola(colonna + 204, 136, 120, 28, "Errore", pieno="#fef3ec")
            freccia(colonna + 55, 180, colonna + 55, 164, BLU); freccia(colonna + 95, 164, colonna + 95, 180, ARANCIO)
            freccia(colonna + 150, 144, colonna + 204, 144, BLU); freccia(colonna + 204, 156, colonna + 150, 156, ARANCIO)
            ax.text(colonna + 172, 300, "Uscita = norma finale\n+ tabella dei token.\nLa correzione di un blocco\naspetta tutti i blocchi sopra.", fontsize=9, color=SECONDO, va="center", linespacing=1.5)
        else:
            for numero_blocco, (_, y) in enumerate(piani[1:], 1):
                scatola(colonna + 204, y + 4, 120, 28, f"Uscita {numero_blocco} · errore {numero_blocco}", pieno="#fef3ec", forte=False)
                freccia(colonna + 150, y + 12, colonna + 204, y + 12, BLU); freccia(colonna + 204, y + 24, colonna + 150, y + 24, ARANCIO)
            ax.text(colonna + 172, 150, "Uscita = norma del blocco\n+ tabella dei token (la stessa)", fontsize=9, color=SECONDO, va="center", linespacing=1.5)
            ax.text(colonna + 172, 422, "Fra i blocchi la correzione\nnon passa.", fontsize=9, color=SECONDO, va="center", linespacing=1.5)
    ax.plot([24, 52], [482, 482], color=BLU, linewidth=1.6); ax.text(60, 482, "calcolo in avanti", fontsize=9, va="center")
    ax.plot([170, 198], [482, 482], color=ARANCIO, linewidth=1.6); ax.text(206, 482, "correzione (pendenza dell'errore)", fontsize=9, va="center")
    ax.text(24, 513, "Variante D: la correzione di ogni errore scende anche nel blocco sotto, e lì si ferma.\nA 10.000 correzioni: classico 5,738 bit · D 5,824 · errore locale 5,883 (tutti e due con Adafactor).", fontsize=9, color=SECONDO, va="center", linespacing=1.5)
    salva(fig, "schema-errore-locale")


for figura in (schema, prova_lunga, sorpasso, ottimizzatore, righe, buchi):
    figura()
