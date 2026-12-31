"""Only the adapter can choose field groups and their layouts."""


def prepare(encoded, limit, mis):
    if mis:
        raise ValueError("Joint decisions cannot use MIS")
    return encoded.parts
