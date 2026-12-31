import json, math, threading
from . import pooled_readout as pr

SPECIALS = {"multi-choice": "choice"}  # nearest native primitive

CHATML = {
    "system": "<|im_start|>system\n{content}<|im_end|>\n",
    "user": "<|im_start|>user\n{content}<|im_end|>\n",
    "generation": "<|im_start|>assistant\n thinking\n\n</think>\n\n",
}


def render_state(state, compact=True):
    if isinstance(state, str):
        return state
    return (
        json.dumps(state, ensure_ascii=False, separators=(",", ":"))
        if compact
        else json.dumps(state, indent=1)
    )


def desc_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def render_instr(v):
    return v if isinstance(v, str) else json.dumps(v, indent=1)


def options_of(q):
    typ = q.get("type", "choice")
    crit = q.get("criteria")
    if typ == "noul":
        crit = crit or {}
        t = crit.get("true", crit.get("yes"))
        f = crit.get("false", crit.get("no"))
        return ["true", "false"], [
            desc_text(t) if t not in (None, "") else "the statement holds",
            desc_text(f) if f not in (None, "") else "it does not",
        ]
    if typ == "score":
        return [str(i) for i in range(len(crit))], [desc_text(v) for v in crit]
    names = list(crit)
    return names, [desc_text(crit[n]) if crit[n] is not None else n for n in names]


def user_turn(state_text, instructions, names, descs, labels):
    body = "\n".join(f"{l}) {n}: {d}" for l, n, d in zip(labels, names, descs))
    return f"record: {state_text}\nquestion: {instructions}\noptions:\n{body}"


def render_chat(system, user, prefill):
    out = (
        "" if system is None else CHATML["system"].replace("{content}", system.strip())
    )
    return (
        out
        + CHATML["user"].replace("{content}", user.strip())
        + CHATML["generation"]
        + prefill
    )


def _probabilities(logprobs, temperature):
    v = [x / max(float(temperature), 1e-3) for x in logprobs]
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def commit_noul(p_yes, floor):
    if not floor:
        return p_yes
    if max(p_yes, 1.0 - p_yes) >= floor:
        return p_yes
    return floor if p_yes >= 0.5 else 1.0 - floor


class H2OBackend:
    def __init__(self, root, tok, limit):
        self.lock = threading.Lock()
        self.tok = tok
        self.max_tokens = limit
        cfg = json.loads((root / "serve_config.json").read_bytes())
        self.cfg = cfg
        p = cfg["prompt"]
        self.system = p.get("system")
        self.prefill = p.get("prefill", "Answer:")
        self.compact = bool(p.get("state_compact", True))
        self.default_instr = p.get("default_instructions", "Answer the question below.")
        self.labels = [str(x) for x in cfg["labels"]][
            : int(cfg.get("max_options", 255))
        ]
        self.temp = dict(cfg["two_way"]["temperature"])
        self.floor = float(cfg["two_way"]["noul_floor"])
        self.probe_ref = cfg["two_way"].get("probe_reference")
        assert p.get("enable_thinking", False) is False and p.get("chat_template", True)

        self.rows = pr.read_label_rows(str(root / "label_rows.safetensors"))
        assert self.rows.labels[: len(self.labels)] == self.labels
        self.group = {label: self.rows.group_for(label) for label in self.labels}

    def encode(self, state, q):
        typ = q.get("type")
        native = SPECIALS.get(typ, typ)
        names, descs = options_of({**q, "type": native} if typ == "multi-choice" else q)
        labels = self.labels[: len(names)]
        instr = render_instr(q.get("instructions", "")).lstrip() or self.default_instr
        state_text = render_state(state, self.compact)
        user = user_turn(state_text, instr, names, descs, labels)
        prompt = render_chat(self.system, user, self.prefill)
        with self.lock:
            ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        if not 0 < len(ids) < self.max_tokens:
            raise ValueError(
                "prompt length %d outside (0,%d)" % (len(ids), self.max_tokens)
            )
        return {"ids": ids, "names": names, "labels": labels, "qtype": typ}
