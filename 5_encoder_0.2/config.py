"""Le misure dell'encoder 0.2, tutte qui."""

from pathlib import Path

VOCABULARY = 4096  # token (tokenizer imparato dal testo)
SIDE = 16  # token letti da ogni parte del buco
WIDTH = 128  # numeri per token
INNER = 512  # numeri dentro la rete
BATCH = 256  # buchi per correzione
STEPS = 20000  # correzioni
WARMUP = 200  # correzioni per salire al passo pieno
RATE = 1e-3  # passo pieno
LOWEST = 1e-4  # passo alla fine
MARKS = 10  # esami lungo la corsa
EXAM = 8192  # buchi dell'esame, dal testo mai visto
COMMON = 0.90  # i token più frequenti che coprono questa parte del testo; gli altri sono «rari»
THREADS = 4  # regola dei 4 fili
SEED = 1

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
TOKENS = OUTPUT / "tokens.npz"  # le stesse di paradigm: «seen» e «unseen»
