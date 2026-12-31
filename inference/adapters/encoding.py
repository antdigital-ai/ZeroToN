"""LingDT v1.1 input protocol. No truncation or cross-question packing."""

import os

LIMIT = 131072
TRAIL = '\nDescription: \n原始判定标准：{"false":"The candidate is incorrect","true":"The candidate is correct"}'
TASK = "\nDecide whether the following candidate should be included in the answer set. Judge this candidate on its own merits.\nCandidate:"


def branches(row, enc):
    stem = row["question"] + TASK
    context = enc(row["context"])
    end = (
        [157156]
        + enc("是（true）")
        + [157157, 157156]
        + enc("否（false）")
        + [157157, 157153]
    )
    items = [enc(stem + " " + c["text"] + TRAIL) + end for c in row["choices"]]
    common = os.path.commonprefix([enc(stem), *items])
    return context + common, [x[len(common) :] for x in items]


def pack(prefix, items, limit=LIMIT):
    ids = prefix.copy()
    marks = []
    if not prefix:
        raise ValueError("Missing shared prefix")
    for item in items:
        if len(prefix) + len(item) + 1 > limit:
            raise ValueError("Branch exceeds context window")
        if len(ids) + len(item) + 1 > limit:
            yield ids + [0], marks + [len(ids)]
            ids, marks = prefix.copy(), []
        marks.append(len(ids))
        ids.extend(item)
    if marks:
        yield ids + [0], marks + [len(ids)]


def requests(row, enc, mode, mis):
    if mode == "rsp_map":
        ids = enc(row["context"]) + enc(row["question"])
        for c in row["choices"]:
            ids.extend([157156] + enc(c["text"]) + [157157])
        if ids.count(157157) != len(row["choices"]):
            raise ValueError("Reserved marker collision")
        yield ids + [157154], None
    else:
        prefix, items = branches(row, enc)
        if any(item.count(157157) != 2 for item in items) or 157157 in prefix:
            raise ValueError("Reserved marker collision")
        if mis:
            yield from pack(prefix, items)
        else:
            for item in items:
                yield prefix + item, None
