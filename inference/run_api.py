import os
from copy import copy
from queue import Queue
from urllib.parse import urlsplit
from .common import parser, run, post, endpoint
from .prompts.v1 import messages, parse


def predict(args, row):
    body = dict(
        model=args.model,
        messages=messages(row),
        temperature=0,
        n=1,
        max_tokens=args.max_tokens,
    )
    if args.thinking != "default":
        body["chat_template_kwargs"] = {"enable_thinking": args.thinking == "on"}
    if args.json_schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "answers",
                "strict": True,
                "schema": {"type": "array", "items": {"type": "integer"}},
            },
        }
    response = post(args, "/chat/completions", body, os.getenv("OPENAI_API_KEY"))
    prompt = (response.get("usage") or {}).get("prompt_tokens")
    if getattr(args, "context_length", None) and prompt is not None:
        from .context import check_budget

        check_budget(prompt, args.max_tokens, args.context_length)
    (choice,) = response["choices"]
    text = choice["message"].get("content")
    finish = choice["finish_reason"]
    options = row["choices"]
    status, indices = parse(text, finish, len(options), args.parser == "compat")
    return dict(
        pred=[options[j - 1]["id"] for j in indices] if status == "ok" else None,
        parse_status=status,
        content=text,
        finish_reason=finish,
        model=response.get("model"),
        usage=response.get("usage"),
    )


def main():
    p = parser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    p.add_argument("--revision", default="provider-managed")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument(
        "--context-length",
        type=int,
        help="Minimum server window for this run. Does not resize a provider's model.",
    )
    p.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    p.add_argument("--parser", choices=["compat", "strict"], default="compat")
    p.add_argument("--json-schema", action="store_true")
    p.add_argument(
        "--replica",
        action="append",
        default=[],
        help="Additional local replica serving the same model",
    )
    args = p.parse_args()
    if not args.base_url or args.max_tokens < 1:
        p.error("Provide a base URL and positive token limit")
    args.base_url = endpoint(args.base_url)
    if not args.base_url.endswith("/v1"):
        args.base_url += "/v1"
    hosts = [args.base_url]
    for value in args.replica:
        url = endpoint(value)
        hosts.append(url if url.endswith("/v1") else url + "/v1")
    if args.replica and (
        os.getenv("OPENAI_API_KEY")
        or any(
            urlsplit(u).hostname not in ("127.0.0.1", "localhost", "::1") for u in hosts
        )
    ):
        p.error("Replica mode supports only local, keyless servers")
    if args.context_length is not None:
        if args.context_length <= args.max_tokens:
            p.error("Reserve space for the input prompt")
        for host in hosts:
            if urlsplit(host).hostname in (
                "127.0.0.1",
                "localhost",
                "::1",
            ) and not os.getenv("OPENAI_API_KEY"):
                import json
                from urllib.request import build_opener
                from .common import NoRedirect

                with build_opener(NoRedirect).open(
                    host + "/models", timeout=args.timeout
                ) as f:
                    model = next(
                        (m for m in json.load(f)["data"] if m["id"] == args.model), None
                    )
                if not model or (model.get("max_model_len") or 0) < args.context_length:
                    p.error(
                        "Local server has no matching model with the requested context length"
                    )
    slots = Queue()
    for i in range(args.concurrency):
        a = copy(args)
        a.base_url = hosts[i % len(hosts)]
        slots.put(a)

    def one(row):
        a = slots.get()
        try:
            result = predict(a, row)
            if args.replica:
                result["replica"] = hosts.index(a.base_url)
            return result
        finally:
            slots.put(a)

    run(
        args,
        "api",
        dict(prompt="v1", parser_version=1, temperature=0, n=1),
        one,
    )


if __name__ == "__main__":
    main()
