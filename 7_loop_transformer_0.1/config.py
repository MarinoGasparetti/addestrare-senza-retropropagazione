"""Le misure del loop transformer 0.1, tutte qui."""

from pathlib import Path

VOCABULARY = 4096  # token (tokenizer imparato dal testo)
SIDE = 16  # token da ogni parte del centro: la finestra è 2·SIDE + 1
WIDTH = 128  # numeri per token
HEADS = 4  # teste di attenzione
LOOPS = 4  # giri in media durante l'addestramento: a ogni correzione 1 + Poisson(LOOPS − 1)
BACK = 4  # la correzione passa solo dagli ultimi BACK giri (quelli prima girano senza memoria)
MOST = 256  # nell'uso: tetto di sicurezza del corpo, non della mente (si ferma prima, da sé)
BATCH = 64  # finestre per correzione (come encoder_0.3: confronto a pari esempi)
STEPS = 20000  # correzioni
WARMUP = 200  # correzioni per salire al passo pieno
RATE = 1e-3  # passo pieno
LOWEST = 1e-4  # passo alla fine
CLIP = 1.0  # grandezza massima di una correzione
MARKS = 10  # esami lungo la corsa
EXAM = 4096  # finestre dell'esame, dal testo mai visto (le stesse di encoder_0.3)
FINAL = 1024  # finestre dell'esame (le prime) per giri fissati e «da sé»: costano molti giri
CHUNK = 512  # finestre per volta all'esame (memoria)
COMMON = 0.90  # i token più frequenti che coprono questa parte del testo; gli altri sono «rari»
THREADS = 4  # regola dei 4 fili
SEED = 1

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
TOKENS = OUTPUT / "tokens.npz"  # le stesse di paradigm: «seen» e «unseen»
TOKENIZER = OUTPUT / "tokenizer.json"
