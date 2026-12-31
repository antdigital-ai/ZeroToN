"""Serial, restartable reproduction of the registered decision models."""

import json
from pathlib import Path
from .models import MODELS, adapter_for
from .common import ROOT, parser, save
from .runtime import evaluate, load_model
from evaluation.compare import compare


def main():
    p = parser()
    p.set_defaults(timeout=900, concurrency=32)
    p.add_argument("--weights-root", type=Path, required=True)
    p.add_argument("--only", nargs="+", choices=list(MODELS))
    p.add_argument("--reference-dir", type=Path, help="Optional directory of reference predictions")
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.json"
    if summary.exists() and not args.resume:
        p.error("Use --resume or a fresh directory")
    report = json.loads(summary.read_bytes()) if summary.exists() else {}
    names = args.only or list(MODELS)
    for name in names:
        spec = adapter_for(name).settings
        root = args.weights_root / spec["folder"]
        missing = [f for f in spec["hashes"] if not (root / f).is_file()]
        dest = out / name
        if missing:
            report[name] = dict(status="unavailable", missing=missing)
        else:
            try:
                with load_model(
                    name,
                    root,
                    timeout=args.timeout,
                    concurrency=args.concurrency,
                    retries=args.retries,
                ) as model:
                    metrics = evaluate(
                        model,
                        dest,
                        limit=args.limit,
                        resume=args.resume and (dest / "run.json").exists(),
                        hardware=args.hardware,
                    )
                item = dict(status="ok", metrics=metrics["metrics"])
                if args.reference_dir and not args.limit:
                    item["comparison"] = compare(
                        ROOT / "evaluation/gold.jsonl.gz",
                        args.reference_dir / (spec["reference"] + ".jsonl.gz"),
                        dest / "predictions.jsonl",
                    )
                report[name] = item
            except Exception as e:
                report[name] = dict(status="failed", error=f"{type(e).__name__}: {e}")
        save(summary, report)
        print(name, report[name]["status"], flush=True)
    if any(report[n]["status"] != "ok" for n in names):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
