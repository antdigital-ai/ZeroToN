"""MIS uses one real first suffix token per delimiter and a trailing sentinel."""

from os.path import commonprefix
from ..interfaces import Request
from ..adapters.encoding import pack


def prepare(encoded, limit, mis):
    if not mis:
        return encoded.parts

    def groups(parts):
        seq = [r.tokens for r in parts]
        n = min(len(commonprefix(seq)), min(map(len, seq)) - 1)
        if encoded.prefix_limit is not None:
            n = min(n, encoded.prefix_limit)
        if n < 1:
            raise ValueError("MIS requires a shared prefix")
        prefix = seq[0][:n]
        suffix = [s[n:] for s in seq]
        # LingDT splits greedily. The other models bisect at candidate boundaries.
        if encoded.metadata != "lingdt" and n + sum(map(len, suffix)) + 1 >= limit:
            if len(parts) == 1:
                raise ValueError("MIS singleton exceeds window")
            mid = len(parts) // 2
            yield from groups(parts[:mid])
            yield from groups(parts[mid:])
            return
        offset = 0
        for tokens, marks in pack(prefix, suffix, limit):
            end = offset + len(marks) - 1
            yield Request(tokens, tuple(p.indices[0] for p in parts[offset:end]), marks)
            offset = end

    return list(groups(encoded.parts))
