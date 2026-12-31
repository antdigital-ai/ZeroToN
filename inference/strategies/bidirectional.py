"""Each sequence has an independent attention mask. SGLang batches concurrent requests."""


def prepare(encoded, limit, mis):
    if mis:
        raise ValueError("Bidirectional prefixes depend on the candidate")
    if any(len(r.indices) != 1 or r.marks for r in encoded.parts):
        raise ValueError("Expected one sequence per candidate")
    return sorted(encoded.parts, key=lambda r: -len(r.tokens))
