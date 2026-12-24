"""Le misure del Transformer, della memoria a righe e dell'apprendimento, tutte qui."""

from pathlib import Path

# modello (piccolo: prove brevi per cambiare la matematica)
VOCABULARY = 4096  # token diversi (lo stesso tokenizer del Transformer di base)
CONTEXT = 64  # token che il modello vede insieme
WIDTH = 128  # numeri per token
HEADS = 4  # teste di attenzione
LAYERS = 4  # blocchi uno sopra l'altro
# memoria a righe (al posto della rete nel penultimo blocco)
SIDE = 2048  # chiavi per metà: SIDE² = 4.194.304 righe (2,1 GB di righe); multiplo di 32 per la scheda
POOL = 32  # candidate per metà fra cui si cercano le coppie: è un tetto di calcolo, non di lettura (si misura se taglia)
HALF = 64  # numeri di ogni metà della chiave; multiplo di 4 per la scheda

# apprendimento
BATCH = 16  # finestre lette insieme
STEPS = 10000  # correzioni in una corsa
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
