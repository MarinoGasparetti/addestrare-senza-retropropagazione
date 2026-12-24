"""Le misure del Transformer e dell'apprendimento, tutte qui."""

from pathlib import Path

# modello (piccolo: prove brevi per cambiare la matematica)
VOCABULARY = 4096  # token diversi (lo stesso tokenizer del Transformer di base)
CONTEXT = 64  # token che il modello vede insieme
WIDTH = 128  # numeri per token
HEADS = 4  # teste di attenzione
LAYERS = 4  # blocchi uno sopra l'altro
RANK = 32  # rango delle matrici dei blocchi nel cambio 3 (un quarto della larghezza)

# apprendimento
BATCH = 16  # finestre lette insieme
STEPS = 2000  # correzioni in una corsa
WARMUP = 100  # correzioni per salire al passo pieno
RATE = 1e-3  # passo pieno
LOWEST = 1e-4  # passo alla fine
DECAY = 0.1  # quanto i pesi vengono tirati verso zero
CLIP = 1.0  # grandezza massima di una correzione
THREADS = 4  # regola dei 4 fili: uno per nucleo vero. speed.py: 4.471 token al secondo contro 4.209 con 8
EXAM = 40  # gruppi di finestre mai viste su cui si misura
SEED = 1  # partenza e ordine dei testi: stesso seme, stessa corsa

OUTPUT = Path(__file__).resolve().parent / "output"
TOKENIZER = OUTPUT / "tokenizer.json"
TOKENS = OUTPUT / "tokens.npz"
MODEL = OUTPUT / "model.npz"
