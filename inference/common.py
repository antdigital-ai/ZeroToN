"""Shared blind input, transport, journal and scoring."""

import argparse
import concurrent.futures as cf
import fcntl
import gzip
import hashlib
import http.client
import json
from pathlib import Path
import platform
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
QUESTION_COUNT = 18_501


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(dump(obj) + "\n", encoding="utf8")
    tmp.replace(p)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def endpoint(url):
    u = urllib.parse.urlsplit(url)
    if (
        u.scheme not in ("http", "https")
        or not u.hostname
        or u.username is not None
        or u.query
        or u.fragment
    ):
        raise ValueError(
            "Expected an HTTP(S) base URL without credentials, query or fragment"
        )
    return url.rstrip("/")


_thread = threading.local()


def post(args, path, body, key=None):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(args.base_url + path, dump(body).encode(), headers)
    local = urllib.parse.urlsplit(args.base_url)
    loopback = local.scheme == "http" and local.hostname in (
        "localhost",
        "127.0.0.1",
        "::1",
    )
    if not loopback and not hasattr(_thread, "opener"):
        _thread.opener = urllib.request.build_opener(NoRedirect)

    for attempt in range(args.retries + 1):
        wait = min(30, 2**attempt)
        try:
            if loopback:
                conn = http.client.HTTPConnection(
                    local.hostname, local.port, timeout=args.timeout
                )
                try:
                    conn.request("POST", local.path + path, request.data, headers)
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise urllib.error.HTTPError(
                                request.full_url,
                                response.status,
                                response.reason,
                                response.headers,
                                response,
                            )
                        return json.load(response)
                finally:
                    conn.close()
            with _thread.opener.open(request, timeout=args.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            e.close()
            msg = f"HTTP {e.code}"
            if e.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(msg) from None
            delay = e.headers.get("Retry-After", "")
            if delay.isdecimal() and len(delay) < 10:
                wait = max(wait, int(delay))
        except (
            TimeoutError,
            urllib.error.URLError,
            http.client.IncompleteRead,
            ConnectionResetError,
            http.client.RemoteDisconnected,
        ) as e:
            if isinstance(e, urllib.error.URLError) and not isinstance(
                e.reason, (socket.timeout, ConnectionResetError)
            ):
                raise RuntimeError("Connection failed") from None
            msg = type(e).__name__
        if attempt < args.retries:
            time.sleep(wait)
    raise RuntimeError(msg + " after retries")


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--hardware", default="unspecified")
    return p


def load(path, n):
    rows = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in rows:
                raise ValueError("Duplicate question")
            rows[r["id"]] = dict(
                context=r["context"],
                question=r["question"],
                choices=[dict(id=c["id"], text=c["text"]) for c in r["choices"]],
            )
            if n and len(rows) == n:
                break
    return rows


def recover(path, rows):
    completed = {}
    if path.exists():
        with path.open("rb+") as f:
            while True:
                start = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(start)
                    break
                record = json.loads(line)
                i = record["id"]
                if i not in rows or i in completed or "pred" not in record:
                    raise ValueError("Corrupt journal")
                completed[i] = record
    return completed


def collect(args, rows, run_one, path):
    completed = recover(path, rows)
    todo = iter(i for i in rows if i not in completed)
    failures = 0
    with (
        path.open("a", encoding="utf8") as f,
        cf.ThreadPoolExecutor(args.concurrency) as pool,
    ):
        pending = {}

        def submit():
            i = next(todo, None)
            if i is not None:
                pending[pool.submit(run_one, rows[i])] = i

        for _ in range(args.concurrency):
            submit()
        while pending:
            for future in cf.wait(pending, return_when=cf.FIRST_COMPLETED).done:
                i = pending.pop(future)
                try:
                    result = dict(id=i, **future.result())
                    line = dump(result)
                except Exception as e:
                    msg = (
                        str(e)
                        if type(e) is RuntimeError
                        or type(e) is ValueError
                        and "exceeds window" in str(e)
                        else type(e).__name__
                    )
                    with path.with_suffix(".errors.jsonl").open("a") as log:
                        log.write(dump(dict(id=i, error=msg)) + "\n")
                    failures += 1
                    print("Error", i, msg, flush=True)
                else:
                    f.write(line + "\n")
                    f.flush()
                    completed[i] = result
                    if len(completed) % 1000 == 0:
                        print(path.name, len(completed), flush=True)
                if not failures:
                    submit()
    return completed, failures


def run(args, backend, config, run_one):
    from evaluation.score import evaluate

    if (
        min(args.concurrency, args.timeout, args.limit or 1) < 1
        or args.limit == 0
        or args.retries < 0
    ):
        raise ValueError("Invalid limits")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = ROOT / "evaluation"
        files = [data / "questions.jsonl.gz"]
        files.extend(
            p
            for d in ["inference", "evaluation"]
            for p in (ROOT / d).rglob("*")
            if (
                p.suffix == ".py"
                or d == "inference"
                and p.suffix == ".json"
                or p.name == "requirements-sglang.txt"
            )
            and (
                backend != "api"
                or d == "evaluation"
                or p.name in ("run_api.py", "common.py")
                or p.parent.name == "prompts"
            )
        )
        fingerprint = dict(
            version="2.3.3",
            backend=backend,
            config=config,
            python=platform.python_version(),
            options={
                k: v
                for k, v in vars(args).items()
                if k
                not in (
                    "output_dir",
                    "resume",
                    "config",
                    "model_path",
                    "timeout",
                    "retries",
                )
            },
            hashes={str(p.relative_to(ROOT)): digest(p) for p in files},
        )
        receipt = out / "run.json"
        if args.resume:
            meta = json.loads(receipt.read_bytes())
            if fingerprint != meta["identity"]:
                raise ValueError("Incompatible run, select a fresh output directory")
        else:
            if any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError("Use --resume or an empty directory")
            meta = dict(identity=fingerprint, attempts=[])
        meta["attempts"].append(
            dict(start=time.time(), timeout=args.timeout, retries=args.retries)
        )
        meta["complete"] = False
        save(receipt, meta)
        rows = load(data / "questions.jsonl.gz", args.limit)
        if len(rows) != min(QUESTION_COUNT, args.limit or QUESTION_COUNT):
            raise ValueError("Unexpected sample count")
        ids = list(rows)
        save(out / "ids.json", ids)
        journal = out / "raw.jsonl"
        last = meta.get("progress", {})
        if last.get("pred_sha256") and digest(journal) != last["raw_sha256"]:
            raise ValueError("Modified journal")
        if last.get("gold_sha256") and last["gold_sha256"] != digest(
            data / "gold.jsonl.gz"
        ):
            raise ValueError("Modified gold file")
        t = time.monotonic()
        results, errors = collect(args, rows, run_one, journal)
        info = meta["progress"] = dict(
            failed_total=last.get("failed_total", 0) + errors,
            completed=len(results),
            failed=errors,
            inference_seconds=last.get("inference_seconds", 0)
            + time.monotonic()
            - t,
            raw_sha256=digest(journal),
        )
        save(receipt, meta)
        if errors or len(results) != len(rows):
            raise RuntimeError("Incomplete run, inspect errors and --resume")
        pred = out / "predictions.jsonl"
        with pred.open("w", encoding="utf8") as f:
            for i in ids:
                f.write(
                    dump(
                        {
                            k: v
                            for k, v in results[i].items()
                            if k in ("id", "pred", "scores", "parse_status")
                        }
                    )
                    + "\n"
                )
        gold = data / "gold.jsonl.gz"
        report = evaluate(gold, pred, ids if args.limit else None)
        info.update(
            pred_sha256=digest(pred),
            gold_sha256=digest(gold),
            invalid=sum(v["pred"] is None for v in results.values()),
        )
        save(out / "metrics.json", report)
        print(info, report["metrics"], flush=True)
        save(receipt, meta)
        meta["complete"] = True
        meta["attempts"][-1]["end"] = time.time()
        save(receipt, meta)
