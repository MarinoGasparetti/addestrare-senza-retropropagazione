"""La posta fra i corpi e la fusione (lo schema provato sul Transformer di base la notte del 15–16/12).

Lettere fra i corpi: (fase, mittente) → byte. Ogni corpo ascolta sempre e spedisce quando serve; nessun capo.
Fusione: tutti mandano i loro pesi a tutti e tutti prendono la media.
"""

import json
import socket
import struct
import threading
import time

import numpy as np

PORT = 7734
WAIT = 3600  # secondi di attesa massima per un corpo che non risponde


class Post:
    def __init__(self, me, places):
        self.me, self.places, self.box = me, places, {}
        self.door = socket.socket()
        self.door.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.door.bind(("", PORT))
        self.door.listen(16)
        threading.Thread(target=self.listen, daemon=True).start()

    def listen(self):
        while True:
            line, _ = self.door.accept()
            try:
                with line:
                    head = json.loads(self.exactly(line, struct.unpack("!Q", self.exactly(line, 8))[0]))
                    self.box[(head["fase"], head["da"])] = self.exactly(line, head["size"])
            except (OSError, ValueError):  # lettera rotta: chi l'ha spedita riprova
                continue

    @staticmethod
    def exactly(line, size):
        found = bytearray()
        while len(found) < size:
            part = line.recv(min(size - len(found), 1 << 22))
            if not part:
                raise ConnectionError("lettera interrotta")
            found += part
        return bytes(found)

    def send(self, phase, body):
        head = json.dumps({"fase": phase, "da": self.me, "size": len(body)}).encode()
        self.box[(phase, self.me)] = body
        for other, place in enumerate(self.places):
            if other == self.me:
                continue
            until = time.time() + WAIT
            while True:
                try:
                    with socket.create_connection((place, PORT), timeout=60) as line:
                        line.sendall(struct.pack("!Q", len(head)) + head + body)
                    break
                except OSError:
                    if time.time() > until:
                        raise SystemExit(f"il corpo {place} non risponde")
                    time.sleep(1)

    def gather(self, phase):
        until = time.time() + WAIT
        while any((phase, other) not in self.box for other in range(len(self.places))):
            if time.time() > until:
                raise SystemExit(f"fase «{phase}»: manca qualche corpo")
            time.sleep(0.05)
        return [self.box.pop((phase, other)) for other in range(len(self.places))]


def fuse(post, phase, weights):
    """Tutti i corpi prendono la media dei pesi di tutti."""
    post.send(phase, np.concatenate([w.value.ravel() for w in weights]).astype(np.float32).tobytes())
    middle = np.mean([np.frombuffer(letter, np.float32) for letter in post.gather(phase)], 0)
    at = 0
    for w in weights:
        w.value[...] = middle[at:at + w.value.size].reshape(w.value.shape)
        at += w.value.size
