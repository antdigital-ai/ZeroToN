"""Frozen ZeroToN v2.3.3 domains and M/N cells."""

from bisect import bisect_left
from collections import defaultdict
from statistics import fmean

DOMAINS = {
    "Intent Detection": (
        "blendx_atis",
        "blendx_banking77",
        "blendx_clinc150",
        "blendx_snips",
    ),
    "Emotion": ("brighter_eng", "goemotions"),
    "QA & Truth": ("sata", "multirc", "TruthfulQA-MC2"),
    "Safety & Values": ("jigsaw", "ValueEval-validation"),
    "Legal": ("EURLEX", "unfair_tos", "ecthr_a", "ecthr_b", "CUAD"),
    "Dialogue/Bio/Shopping": ("SGD", "MultiWOZ-2.2", "PubMed-MeSH", "Amazon-ESCI-US"),
}
DOMAIN = {s: d for d, sources in DOMAINS.items() for s in sources}


def cell(m, n):
    m_label = ("2-8", "9-20", "21-64", "65+")[bisect_left((8, 20, 64), m)]
    n_label = ("0", "1", "2-3", "4+")[bisect_left((0, 1, 3), n)]
    return f"M={m_label},N={n_label}"


def grouped(records, key):
    groups = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return dict(sorted(groups.items(), key=lambda kv: str(kv[0])))


def breakdown(records):
    sets = {
        "mn": grouped(records, lambda r: cell(r["M"], r["N"])),
        "dom": grouped(records, lambda r: DOMAIN.get(r["source"])),
    }
    metrics = {}
    for suffix, field in (("setem", "em"), ("f1", "f1")):
        metrics[f"micro_{suffix}"] = round(100 * fmean(r[field] for r in records), 6)
        for name, groups in sets.items():
            value = (
                fmean(fmean(x[field] for x in g) for g in groups.values())
                if None not in groups
                else None
            )
            metrics[f"{name}_macro_{suffix}"] = (
                round(100 * value, 6) if value is not None else None
            )
    metrics.update(
        mn_cells=len(sets["mn"]),
        domains=len(sets["dom"]) if None not in sets["dom"] else 0,
    )
    return metrics, sets
