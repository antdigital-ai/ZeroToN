"""Checked decision client shared by the CLI and Python callers."""

import json, math, secrets
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from urllib.parse import urlsplit
from . import server
from .common import post, run, endpoint
from .interfaces import VisibleQuestion
from .models import adapter_for
from .strategies import prepare


class Session:
    def __init__(self, adapter, mis, url, workers, pool, timeout, retries):
        self.adapter, self.mis, self.pool = adapter, mis, pool
        self.args = SimpleNamespace(base_url=url, timeout=timeout, retries=retries)
        self.strategy = adapter.settings["strategy"]
        self.workers = workers
        self.rows = min(workers, 16 if not mis else 64)

    def classify(self, r):
        body = dict(input_ids=r.tokens, sampling_params=dict(max_new_tokens=0))
        if r.marks:
            body["multi_item_delimiter_indices"] = r.marks
        path = None
        if r.layout is not None:
            body["rid"] = secrets.token_hex(16)
            path = server.layouts(urlsplit(self.args.base_url).port) / (
                body["rid"] + ".json"
            )
            with path.open("x") as f:
                json.dump(r.layout, f)
        try:
            reply = post(self.args, "/classify", body)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        if isinstance(reply, list):
            (reply,) = reply
        meta = reply["meta_info"]
        if meta["prompt_tokens"] != len(r.tokens) or meta.get("cached_tokens", 0):
            raise RuntimeError("Incorrect prefill length or prefix caching enabled")
        v = reply["embedding"]
        if v and isinstance(v[0], list):
            (v,) = v
        if not v or not all(type(x) in (int, float) and math.isfinite(x) for x in v):
            raise RuntimeError("Invalid decision vector")
        return r, v

    def predict(self, context, question, choices):
        ids = [c["id"] for c in choices]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Expected distinct candidate IDs")
        item = VisibleQuestion(context, question, tuple(c["text"] for c in choices))
        encoded = self.adapter.encode(item)
        if encoded.count != len(ids):
            raise ValueError("Lost candidates")
        req = prepare(self.strategy, encoded, self.adapter.info.limit, self.mis)
        outputs = list(self.pool.map(self.classify, req))
        pred = self.adapter.decode(encoded, outputs)
        scores = pred.scores
        if len(scores) != len(ids) or not all(-1e-4 <= v <= 1.0001 for v in scores):
            raise RuntimeError("Invalid probability vector")
        mask = pred.selected if pred.selected is not None else [v > 0.5 for v in scores]
        if len(mask) != len(ids) or not set(mask) <= {0, 1}:
            raise RuntimeError("Invalid decision mask")
        return dict(
            pred=[i for i, y in zip(ids, mask) if y],
            scores=dict(zip(ids, scores)),
            parse_status="ok",
            tokens=sum(len(r.tokens) for r in req),
            requests=len(req),
            max_input_tokens=max(len(r.tokens) for r in req),
        )

    def predict_batch(self, rows):
        with ThreadPoolExecutor(self.rows) as pool:
            return list(
                pool.map(
                    lambda r: self.predict(r["context"], r["question"], r["choices"]),
                    rows,
                )
            )


@contextmanager
def load_model(
    preset,
    model_path,
    *,
    mis=None,
    base_url=None,
    port=0,
    timeout=900,
    retries=3,
    concurrency=32,
):
    if concurrency < 1 or retries < 0 or timeout <= 0:
        raise ValueError("Invalid client options")
    adapter = adapter_for(preset)
    if mis is None:
        mis = adapter.settings["mis"]
    if type(mis) != bool or (mis and not adapter.settings["mis"]):
        raise ValueError("Unsupported MIS setting")
    if base_url:
        base_url = endpoint(base_url)
        if urlsplit(base_url).hostname not in ("localhost", "127.0.0.1", "::1") or port:
            raise ValueError("Use a loopback server without --port")
    adapter.inspect(Path(model_path))
    adapter.load()
    manager = (
        nullcontext(base_url)
        if base_url
        else server.launch(adapter, mis, port, timeout)
    )
    with manager as url, ThreadPoolExecutor(concurrency) as pool:
        server.check_server(url, adapter, mis)
        session = Session(adapter, mis, url, concurrency, pool, timeout, retries)
        if not base_url:
            session.predict(
                "This is red.",
                "Which color?",
                [dict(id="a", text="red"), dict(id="b", text="blue")],
            )
        yield session


def evaluate(
    model, output_dir, *, limit=None, resume=False, hardware="unspecified"
):
    out = Path(output_dir)
    args = SimpleNamespace(
        output_dir=out,
        resume=resume,
        limit=limit,
        hardware=hardware,
        concurrency=model.rows,
        timeout=model.args.timeout,
        retries=model.args.retries,
    )
    info = model.adapter.info
    config = dict(
        model=info.name,
        revision=info.revision,
        mis=model.mis,
        strategy=model.strategy,
        precision="bfloat16",
        engine="1.0.0",
        tp=1,
        max_running_requests=512,
        context_length=info.limit,
        request_concurrency=model.workers,
    )
    run(args, "sglang", config, lambda row: model.predict(**row))
    return json.loads((out / "metrics.json").read_bytes())
