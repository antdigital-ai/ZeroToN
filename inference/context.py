"""Count fully rendered prompts offline, without truncation or a model call."""

import argparse, json
from .common import ROOT, load
from .prompts.v1 import messages


def count_tokens(tok, row, thinking):
    kwargs = {} if thinking == "default" else {"enable_thinking": thinking == "on"}
    prompt = tok.apply_chat_template(
        messages(row), tokenize=False, add_generation_prompt=True, **kwargs
    )
    return len(tok.encode(prompt, add_special_tokens=False, truncation=False))


def check_budget(prompt, output, window):
    if min(prompt, output, window) < 1 or prompt + output > window:
        raise RuntimeError(
            f"Need {prompt} input + {output} output tokens, window is {window}"
        )


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer-path", required=True)
    p.add_argument("--context-length", type=int, default=81920)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--thinking", choices=["default", "on", "off"], default="default")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, local_files_only=True)
    rows = load(ROOT / "evaluation" / "questions.jsonl.gz", None)
    n, i = max((count_tokens(tok, r, args.thinking), i) for i, r in rows.items())
    print(
        json.dumps(
            dict(
                rows=len(rows),
                longest_id=i,
                max_input=n,
                required=n + args.max_tokens,
            )
        ),
        flush=True,
    )
    check_budget(n, args.max_tokens, args.context_length)


if __name__ == "__main__":
    main()
