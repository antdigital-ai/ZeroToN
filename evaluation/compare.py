"""Compare two runs on the same questions, including candidate flips and unique correct sets."""

import argparse, json
from pathlib import Path
from .score import load_jsonl, index, validate_submission, score_instance
from .groups import breakdown


def compare(gold, a, b, sample=False):
    truth = index(load_jsonl(gold), "gold")
    left, right = [index(load_jsonl(f), str(f)) for f in (a, b)]
    if sample:
        if not left or left.keys() - truth.keys():
            raise ValueError("Invalid sample")
        truth = {i: truth[i] for i in left}
    for pred in (left, right):
        validate_submission(truth, pred)
    flips = changed = only_a = only_b = total = 0
    scores = [[], []]
    for i, g in truth.items():
        if any(p[i]["pred"] is None for p in (left, right)):
            raise ValueError("Candidate flips require valid predictions")
        diff = set(left[i]["pred"]) ^ set(right[i]["pred"])
        flips += len(diff)
        changed += bool(diff)
        total += g["M"]
        for group, p in zip(scores, (left, right)):
            group.append(score_instance(g, p[i]))
        x, y = [group[-1]["em"] for group in scores]
        only_a += x > y
        only_b += y > x
    ma, mb = [breakdown(s)[0] for s in scores]
    return dict(
        questions=len(truth),
        candidates=total,
        flips=flips,
        changed_sets=changed,
        changed_pct=round(100 * changed / len(truth), 6),
        only_a=only_a,
        only_b=only_b,
        a=ma,
        b=mb,
        delta_b_minus_a_pp={
            k: round(mb[k] - ma[k], 6) for k in ("micro_setem", "micro_f1")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("gold", "a", "b"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--sample", action="store_true")
    print(json.dumps(compare(**vars(p.parse_args())), indent=2))
