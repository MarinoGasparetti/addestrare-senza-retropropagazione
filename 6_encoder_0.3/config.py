"""Le misure dell'encoder 0.3, tutte qui."""

from pathlib import Path

VOCABULARY = 4096  # token (tokenizer imparato dal testo)
SIDE = 16  # token da ogni parte del centro: la finestra è 2·SIDE + 1
WIDTH = 128  # numeri per token
HEADS = 4  # teste di attenzione
ROUNDS = 2  # giri: il primo raccoglie, il secondo cerca con ciò che ha raccolto
BATCH = 64  # finestre per correzione
STEPS = 20000  # correzioni
WARMUP = 200  # correzioni per salire al passo pieno
RATE = 1e-3  # passo pieno
LOWEST = 1e-4  # passo alla fine
CLIP = 1.0  # grandezza massima di una correzione
MARKS = 10  # esami lungo la corsa
EXAM = 4096  # finestre dell'esame, dal testo mai visto
CHUNK = 512  # finestre per volta all'esame (memoria)
COMMON = 0.90  # i token più frequenti che coprono questa parte del testo; gli altri sono «rari»
THREADS = 4  # regola dei 4 fili
SEED = 1

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
TOKENS = OUTPUT / "tokens.npz"  # le stesse di paradigm: «seen» e «unseen»
TOKENIZER = OUTPUT / "tokenizer.json"
