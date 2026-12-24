"""La squadra: ogni filo del processore fa il giro intero su una parte delle finestre.

Tutti leggono gli stessi pesi; ognuno ha le sue pendenze, che alla fine si sommano. Il risultato è quello
di un filo solo, salvo gli arrotondamenti. La libreria delle matrici va tenuta a un filo
(OPENBLAS_NUM_THREADS=1): sono già i fili della squadra a occupare il processore.
"""

from concurrent.futures import ThreadPoolExecutor

from loss import loss

PIECE = 1 << 16  # numeri per pezzo, quando si divide il lavoro sui pesi


def pieces(weights):
    """I pesi divisi in gruppi di righe, da dare ai fili: (quale matrice, quali righe)."""
    found = []
    for place, weight in enumerate(weights):
        rows = len(weight.value)
        step = max(1, PIECE * rows // weight.value.size)
        found += [(place, slice(start, start + step)) for start in range(0, rows, step)]
    return found


class Team:
    def __init__(self, model, threads):
        self.model, self.models = model, [model] + [model.twin() for _ in range(threads - 1)]
        self.pool = ThreadPoolExecutor(threads)
        self.pieces = pieces(model.weights)

    def each(self, job, things):
        return list(self.pool.map(job, things))

    def read(self, read, wanted, way="back"):
        """Prevede e trova le pendenze nel modo `way` (model.learn), in `model`. Restituisce l'errore medio in nat."""
        many = min(len(self.models), len(read))

        def part(place):
            mine, theirs = read[place::many], wanted[place::many]
            share = len(mine) / len(read)
            return self.models[place].learn(mine, theirs, way, share)[0] * share

        def gather(piece):
            place, rows = piece
            whole = self.model.weights[place].slope[rows]
            for other in self.models[1:]:
                slope = other.weights[place].slope[rows]
                whole += slope
                slope[...] = 0

        error = sum(self.each(part, range(many)))
        self.each(gather, self.pieces)
        return error

    def examine(self, groups):
        """(errore medio in nat, parte di token indovinati) su gruppi di finestre, senza imparare."""
        many = len(self.models)

        def part(place):
            return [loss(self.models[place].forward(read), wanted)[:2] for read, wanted in groups[place::many]]

        found = [one for each in self.each(part, range(many)) for one in each]
        return sum(error for error, _ in found) / len(found), sum(right for _, right in found) / len(found)
