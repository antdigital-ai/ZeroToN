from . import pointwise, bidirectional, joint
from ..interfaces import Prediction

STRATEGIES = {"pointwise": pointwise, "bidirectional": bidirectional, "joint": joint}


def prepare(strategy, encoded, limit, mis):
    if encoded.count < 1:
        raise ValueError("Empty question")
    requests = STRATEGIES[strategy].prepare(encoded, limit, mis)
    if sorted(j for r in requests for j in r.indices) != list(range(encoded.count)):
        raise ValueError("Missing or duplicate candidate mapping")
    for r in requests:
        if not 0 < len(r.tokens) <= limit:
            raise ValueError(f"Input length {len(r.tokens)} exceeds window {limit}")
    return requests


def restore(count, outputs, decoder):
    scores = [None] * count
    for request, values in outputs:
        if not request.indices or len(values) % len(request.indices):
            raise ValueError("Misaligned readout")
        size = len(values) // len(request.indices)
        for j, i in enumerate(request.indices):
            if not 0 <= i < count or scores[i] is not None:
                raise ValueError("Invalid candidate mapping")
            scores[i] = decoder(values[j * size : (j + 1) * size], i, request)
    if None in scores:
        raise ValueError("Missing candidate scores")
    return Prediction(scores)
