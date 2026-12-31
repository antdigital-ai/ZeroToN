"""Client for the verified decision /classify plugin."""

import json
import math
import os
from pathlib import Path
from .common import parser, post
from .adapters.encoding import requests, LIMIT


def probability(x, y):
    z = math.exp(-abs(x - y))
    return 1 / (1 + z) if x >= y else z / (1 + z)


def predict(args, row, enc, mode):
    ids = [c["id"] for c in row["choices"]]
    scores = []
    tokens = 0
    calls = 0
    for seq, marks in requests(row, enc, mode, args.mis == "on"):
        if len(seq) > LIMIT:
            raise ValueError("Input exceeds context window")
        body = dict(input_ids=seq, sampling_params=dict(max_new_tokens=0))
        if marks:
            body["multi_item_delimiter_indices"] = marks
        result = post(args, "/classify", body)
        if isinstance(result, list):
            (result,) = result
        meta = result["meta_info"]
        if meta["prompt_tokens"] != len(seq) or meta.get("cached_tokens", 0):
            raise RuntimeError("Incorrect prefill length or prefix caching enabled")
        tokens += len(seq)
        calls += 1
        v = result["embedding"]
        if v and isinstance(v[0], list):
            (v,) = v
        if not v or not all(type(x) in (float, int) and math.isfinite(x) for x in v):
            raise RuntimeError("Invalid decision vector")
        if mode == "rsp_map":
            k = len(ids)
            if len(v) != 2 * k + 1 or v[0] != k or not set(v[1 : k + 1]) <= {0, 1}:
                raise RuntimeError("Wrong RSP-MAP layout")
            selected = v[1 : k + 1]
            scores = v[k + 1 :]
        else:
            if len(v) != 2 * (len(marks) - 1 if marks else 1):
                raise RuntimeError("Wrong number of binary logits")
            scores.extend(probability(x, y) for x, y in zip(v[::2], v[1::2]))
    if len(scores) != len(ids) or not all(-1e-4 <= p <= 1.0001 for p in scores):
        raise RuntimeError("Invalid probability vector")
    if mode == "noul":
        selected = [p > 0.5 for p in scores]
    return dict(
        pred=[i for i, yes in zip(ids, selected) if yes],
        scores=dict(zip(ids, scores)),
        tokens=tokens,
        requests=calls,
    )


def main():
    p = parser()
    from .models import MODELS
    from .runtime import load_model, evaluate

    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", type=Path)
    group.add_argument("--preset", choices=list(MODELS))
    p.add_argument("--launch", action="store_true")
    p.add_argument("--port", type=int, default=0)
    p.set_defaults(timeout=900, concurrency=32)
    p.add_argument("--mis", choices=["on", "off"])
    p.add_argument("--model-path", type=Path)
    p.add_argument("--base-url")
    args = p.parse_args()
    if args.config:
        config = json.loads(args.config.read_bytes())
        if (
            set(config) != {"mode", "mis"}
            or config["mode"] not in ("rsp_map", "noul")
            or config["mis"] not in ("on", "off")
        ):
            p.error("Invalid LingDT config")
        args.preset = "lingdt-mis" if config["mode"] == "noul" else "lingdt-rsp"
        args.mis = args.mis or config["mis"]
    if (
        not args.model_path
        and args.preset.startswith("lingdt-")
        and os.getenv("LINGDT_MODEL")
    ):
        args.model_path = Path(os.environ["LINGDT_MODEL"])
    if not args.model_path or (args.launch and args.base_url):
        p.error("Supply weights and choose either --launch or --base-url")
    mis = MODELS[args.preset][1]["mis"] if not args.mis else args.mis == "on"
    if not args.launch and not args.base_url:
        args.base_url = "http://127.0.0.1:" + ("30001" if mis else "30000")
    with load_model(
        args.preset,
        args.model_path,
        mis=mis,
        base_url=args.base_url,
        port=args.port,
        timeout=args.timeout,
        retries=args.retries,
        concurrency=args.concurrency,
    ) as model:
        evaluate(
            model,
            args.output_dir,
            limit=args.limit,
            resume=args.resume,
            hardware=args.hardware,
        )


if __name__ == "__main__":
    main()
