#!/usr/bin/env python3
"""Official evaluation script for ZeroToN-Bench (v2.3.3).

Standard library only (Python 3.9+).

Usage:
    python3 evaluation/score.py --gold evaluation/gold.jsonl.gz --pred predictions.jsonl
    python3 evaluation/score.py --gold evaluation/gold.jsonl.gz --pred predictions.jsonl --out metrics.json

Prediction JSONL format (one JSON object per line):
    {"id": "<instance_id>", "pred": ["O002", "O007"]}

Optional field for scoring models (enables RankEM diagnostic on 1 <= N < M):
    {"id": "<instance_id>", "pred": ["O002", "O007"], "scores": {"O001": 0.02, "O002": 0.96, ...}}
"""

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("r", encoding="utf-8")
    ) as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {e}") from e
    return rows


def score_instance(
    item: Dict[str, Any], pred_row: Optional[Dict[str, Any]]
) -> Dict[str, Any]:
    choice_ids = (
        [c["id"] for c in item["choices"]]
        if "choices" in item
        else [f"O{i:03d}" for i in range(1, item["M"] + 1)]
    )
    choice_id_set = set(choice_ids)
    gold = set(item["answers"])
    n_gold = len(gold)
    m_choices = len(choice_ids)

    # Validate predicted set
    valid = False
    pred_set = set()
    if pred_row is not None and isinstance(pred_row.get("pred"), list):
        raw_pred = pred_row["pred"]
        if all(isinstance(x, str) for x in raw_pred):
            cand_set = set(raw_pred)
            if (
                len(cand_set) == len(raw_pred)
                and cand_set.issubset(choice_id_set)
                and pred_row.get("valid", True) is True
            ):
                valid = True
                pred_set = cand_set

    if not valid:
        em = 0.0
        f1 = 0.0
        mae = None
    else:
        em = 1.0 if pred_set == gold else 0.0
        if len(pred_set) == 0 and n_gold == 0:
            f1 = 1.0
        elif len(pred_set) + n_gold == 0:
            f1 = 0.0
        else:
            f1 = 2.0 * len(pred_set & gold) / (len(pred_set) + n_gold)
        mae = abs(len(pred_set) - n_gold)

    # Optional RankEM on regular instances (1 <= N < M) when per-choice scores are provided
    rank_eligible = 1 <= n_gold < m_choices
    rank_hit: Optional[float] = None
    if (
        valid
        and rank_eligible
        and pred_row is not None
        and isinstance(pred_row.get("scores"), dict)
    ):
        scores = pred_row["scores"]
        if all(
            cid in scores
            and type(scores[cid]) in (int, float)
            and math.isfinite(scores[cid])
            for cid in choice_ids
        ):
            min_pos = min(scores[cid] for cid in gold)
            max_neg = max(scores[cid] for cid in choice_ids if cid not in gold)
            # Strict inequality: boundary ties count as incorrect
            rank_hit = 1.0 if min_pos > max_neg else 0.0

    return {
        "source": item["source"],
        "M": m_choices,
        "N": n_gold,
        "valid": valid,
        "em": em,
        "f1": f1,
        "mae": mae,
        "rank_eligible": rank_eligible,
        "rank_hit": rank_hit,
    }


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    em_hits = sum(int(r["em"]) for r in records)
    micro_em = em_hits * 100.0 / n
    micro_f1 = math.fsum(r["f1"] for r in records) * 100.0 / n

    valid_records = [r for r in records if r["valid"]]
    n_valid = len(valid_records)
    invalid_rate = (n - n_valid) * 100.0 / n
    count_mae = sum(r["mae"] for r in valid_records) / n_valid if n_valid > 0 else None

    rank_records = [
        r for r in records if r["rank_eligible"] and r["rank_hit"] is not None
    ]
    rank_em = (
        sum(r["rank_hit"] for r in rank_records) * 100.0 / len(rank_records)
        if rank_records
        and len(rank_records) == sum(r["rank_eligible"] for r in records)
        else None
    )

    return {
        "count": n,
        "sources": len({r["source"] for r in records}),
        "correct": em_hits,
        "micro_setem": round(micro_em, 2),
        "micro_f1": round(micro_f1, 2),
        "invalid_count": n - n_valid,
        "invalid_rate": round(invalid_rate, 2),
        "count_mae": round(count_mae, 3) if count_mae is not None else None,
        "rank_em": round(rank_em, 2) if rank_em is not None else None,
        "rank_count": len(rank_records),
    }


def index(rows, label):
    out = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
            raise ValueError(f"{label} must have a nonempty string id")
        if r["id"] in out:
            raise ValueError(f"Duplicate {label} id {r['id']}")
        out[r["id"]] = r
    return out


def validate_submission(truth, preds, required=None):
    needed = set(truth) if required is None else set(required)
    missing = needed - preds.keys()
    extra = preds.keys() - truth.keys()
    if missing or extra:
        raise ValueError(
            f"ID mismatch: {len(missing)} missing, {len(extra)} extra; examples {sorted(missing | extra)[:3]}"
        )
    for i, row in preds.items():
        if "pred" not in row or (
            row["pred"] is not None and not isinstance(row["pred"], list)
        ):
            raise ValueError(f"{i}: expected pred array or null")
        if row.get("status") in ("error", "pending", "failed", "retry") or row.get(
            "error"
        ):
            raise ValueError(f"{i}: incomplete request")
        if row.get("valid") is False and row["pred"] is not None:
            raise ValueError(f"{i}: encode invalid outputs as null")
        if row["pred"] is not None and not score_instance(truth[i], row)["valid"]:
            raise ValueError(f"{i}: duplicate or illegal candidate ID")
        if "scores" in row:
            g = truth[i]
            ids = (
                {x["id"] for x in g["choices"]}
                if "choices" in g
                else {f"O{j:03d}" for j in range(1, g["M"] + 1)}
            )
            sc = row["scores"]
            if (
                not isinstance(sc, dict)
                or set(sc) != ids
                or not all(
                    type(v) in (float, int) and math.isfinite(v) for v in sc.values()
                )
            ):
                raise ValueError(
                    f"{i}: scores must cover all candidates with finite numbers"
                )


def evaluate(gold_path: Path, pred_path: Path, ids=None) -> Dict[str, Any]:
    if __package__:
        from .groups import breakdown
    else:
        from groups import breakdown
    truth = index(load_jsonl(gold_path), "gold")
    if ids is not None:
        if (
            not isinstance(ids, list)
            or not ids
            or len(set(ids)) != len(ids)
            or set(ids) - truth.keys()
        ):
            raise ValueError("Invalid sample ID list")
        truth = {i: truth[i] for i in ids}
    if not truth:
        raise ValueError("Empty evaluation")
    pred_by_id = index(load_jsonl(pred_path), "prediction")
    validate_submission(truth, pred_by_id)
    scored = [score_instance(g, pred_by_id[i]) for i, g in truth.items()]
    metrics, sets = breakdown(scored)
    subsets: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("all", scored),
        ("empty_N0", [r for r in scored if r["N"] == 0]),
        ("single_N1", [r for r in scored if r["N"] == 1]),
        ("multi_N>=2", [r for r in scored if r["N"] >= 2]),
        ("high_N>=4", [r for r in scored if r["N"] >= 4]),
        ("regular_1<=N<M", [r for r in scored if r["rank_eligible"]]),
        ("M<=20", [r for r in scored if r["M"] <= 20]),
        ("M>=21", [r for r in scored if r["M"] >= 21]),
    ]

    by_source_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_source_groups[r["source"]].append(r)

    per_source = {
        src: aggregate(grp)
        for src, grp in sorted(by_source_groups.items(), key=lambda x: -len(x[1]))
    }

    return {
        "summary": {name: aggregate(grp) for name, grp in subsets},
        "per_source": per_source,
        "scope": "sample" if ids is not None else "all_supplied_gold",
        "metrics": metrics,
        "per_domain": {
            k: aggregate(v) for k, v in sets["dom"].items() if k is not None
        },
        "per_mn": {k: aggregate(v) for k, v in sets["mn"].items()},
    }


def print_report(report: Dict[str, Any]) -> None:
    print("=== ZeroToN-Bench (v2.3.3) Evaluation Summary ===")
    metrics = report["metrics"]
    print(f"{'Average':<14} | {'SetEM':>10} | {'F1':>10}")
    for key, label in (("micro", "Micro"), ("mn_macro", "MN-Macro"), ("dom_macro", "Dom-Macro")):
        values = [metrics[f"{key}_{metric}"] for metric in ("setem", "f1")]
        cells = ["N/A" if v is None else f"{v:.3f}%" for v in values]
        print(f"{label:<14} | {cells[0]:>10} | {cells[1]:>10}")

    print()
    header = (
        f"{'Subset':<16} | {'N':>6} | {'Micro SetEM':>11} | "
        f"{'Micro F1':>8} | {'RankEM':>7} | {'Invalid%':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, m in report["summary"].items():
        if m["count"] == 0:
            continue
        rank_str = f"{m['rank_em']:6.2f}%" if m["rank_em"] is not None else "    N/A"
        print(
            f"{name:<16} | {m['count']:>6} | {m['micro_setem']:>10.2f}% | "
            f"{m['micro_f1']:>7.2f}% | {rank_str} | {m['invalid_rate']:>7.2f}%"
        )

    print("\n=== Per-Source Results ===")
    s_header = f"{'Source':<22} | {'N':>5} | {'SetEM':>7} | {'F1':>7} | {'MAE':>6} | {'RankEM':>7}"
    print(s_header)
    print("-" * len(s_header))
    for src, m in report["per_source"].items():
        mae_str = f"{m['count_mae']:6.3f}" if m["count_mae"] is not None else "   N/A"
        rank_str = f"{m['rank_em']:6.2f}%" if m["rank_em"] is not None else "    N/A"
        print(
            f"{src:<22} | {m['count']:>5} | {m['micro_setem']:>6.2f}% | "
            f"{m['micro_f1']:>6.2f}% | {mae_str} | {rank_str}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate predictions on ZeroToN-Bench (v2.3.3)."
    )
    parser.add_argument("--gold", type=Path, required=True, help="Path to evaluation/gold.jsonl.gz")
    parser.add_argument(
        "--pred", type=Path, required=True, help="Path to predictions.jsonl"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Optional output path for JSON metrics"
    )
    parser.add_argument("--ids", type=Path, help="Sample-only JSON array of IDs")
    args = parser.parse_args()

    report = evaluate(
        args.gold, args.pred, json.loads(args.ids.read_bytes()) if args.ids else None
    )
    print_report(report)
    print(report["scope"], json.dumps(report["metrics"]))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"\nSaved detailed report to {args.out}")


if __name__ == "__main__":
    main()
