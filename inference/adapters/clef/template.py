"""Clef groups fields while retaining the complete state and candidate list."""

from functools import lru_cache
from . import schema as nsm


import re

_ZH = re.compile(r"[一-鿿]")


def shared_state_and_fields(context, question, choices):
    """Return (state_text, fields) where fields is a list of (field_id, question_dict)
    in original candidate order 1..M."""
    options = "\n".join(f"[{i}] {c}" for i, c in enumerate(choices, 1))
    zh = bool(_ZH.search(question))
    if zh:
        state = f"{context}\n\n原问题：{question}\n全部候选：\n{options}"

        def instr(i, c):
            return f"请只判断第 [{i}] 项「{c}」是否应入选。其他候选也可能正确。"
    else:
        state = (
            f"{context}\n\nOriginal question: {question}\nAll candidates:\n{options}"
        )

        def instr(i, c):
            return (
                f'Should candidate [{i}] "{c}" be selected for the original question? '
                "Judge this candidate only. Other candidates may also be correct."
            )

    fields = []
    for i, c in enumerate(choices, 1):
        fields.append(
            (f"c{i}", dict(type="noul", instructions=instr(i, c), criteria={}))
        )
    return state, fields


def record_for_row(row):
    state, fields = shared_state_and_fields(
        row["context"], row["question"], row["choices"]
    )
    return dict(state=state, questions=dict(fields))


MAX_LEN = 131072
LIMIT = 16383


@lru_cache(512)
def _consts(tok):
    prefix = (
        f"<|im_start|>system\n{nsm.SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    )
    suffix = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    p = len(nsm._tokens(tok, prefix))
    s = len(nsm._tokens(tok, suffix))
    sh = len(nsm._tokens(tok, "\n\nSCHEMA FIELDS:\n"))
    q = dict(type="noul", instructions="x", criteria={})
    opts = nsm.question_options(q)
    assert [k for k, _ in opts] == ["true", "false"], opts
    opt_cost = len(nsm._tokens(tok, "\nALLOWED OPTIONS:\n"))
    for idx, (oid, desc) in enumerate(opts):
        semantics = {"option_id": oid}
        if desc is not None:
            semantics["description"] = desc
        opt_cost += (
            len(nsm._tokens(tok, f"OPTION {idx + 1}: "))
            + len(nsm._tokens(tok, nsm.render(semantics)))
            + len(nsm._tokens(tok, "\n"))
        )
    opt_cost += len(nsm._tokens(tok, "END FIELD\n"))
    return p, s, sh, opt_cost


@lru_cache(512)
def _header_cost(tok, local_index, qid):
    return len(
        nsm._tokens(
            tok,
            f"\nFIELD {local_index}\nID: {qid}\nTYPE: noul\nINSTRUCTION: ",
        )
    )


def _instr_len(tok, nsm, qid, q):
    instructions = q.get("instructions")
    if instructions is None or instructions == "":
        instructions = str(qid)
    return len(nsm._tokens(tok, nsm.render(instructions)))


def plan_groups(tok, state, fields):
    """Greedy consecutive grouping of fields under the 16384 context limit.
    Returns list of dicts with keys: fields (list of (qid, question)), length."""
    p, s, sh, opt = _consts(tok)
    state_len = len(nsm._tokens(tok, nsm.render(state)))
    base = p + state_len + sh + s
    instr_lens = [_instr_len(tok, nsm, qid, q) for qid, q in fields]
    limit = 131071 if base + max(instr_lens) + opt + 128 > LIMIT else LIMIT
    groups = []
    cur = []
    cur_cost = base
    for idx, (qid, q) in enumerate(fields):
        local = len(cur) + 1
        cost = _header_cost(tok, local, qid) + instr_lens[idx] + opt
        if cur_cost + cost > limit:
            if not cur:
                raise ValueError(
                    f"single field does not fit: state={state_len} field={qid} cost={cost}"
                )
            groups.append(dict(fields=cur, length=cur_cost))
            cur = []
            local = 1
            cost = _header_cost(tok, 1, qid) + instr_lens[idx] + opt
            cur_cost = base
            if cur_cost + cost > limit:
                raise ValueError(
                    f"single field does not fit after group split: state={state_len} field={qid} cost={cost}"
                )
        cur.append((qid, q))
        cur_cost += cost
    if cur:
        groups.append(dict(fields=cur, length=cur_cost))
    if not groups:
        raise ValueError("no fields")
    return groups, state_len


def pack_layout(encoded):
    """Packed layout in the exact format of joint_schema_head.pack_decision_layout."""
    layout = [len(encoded.input_ids), len(encoded.questions)]
    for item in encoded.questions:
        layout += [
            item.question_type,
            item.question_span[0],
            item.question_span[1],
            len(item.option_spans),
        ]
        for start, end in item.option_spans:
            layout += [start, end]
    return layout


def encode_state_fields(tok, state, fields):
    """Return list of encoded group dicts: input_ids, layout, candidate_indices, n_tokens."""
    groups, state_len = plan_groups(tok, state, fields)
    out = []
    for g in groups:
        rec = {"state": state, "questions": dict(g["fields"])}
        enc = nsm.encode_record(tok, rec, max_length=MAX_LEN)
        ids = list(enc.input_ids)
        assert len(ids) == g["length"], (len(ids), g["length"])
        assert len(ids) < MAX_LEN, len(ids)
        assert len(enc.questions) == len(g["fields"])
        seq_qids = all(
            qid.startswith("c") and qid[1:].isdigit() for qid, _ in g["fields"]
        )
        cand_idx = []
        for j, (item, (qid, q)) in enumerate(zip(enc.questions, g["fields"])):
            assert [str(k) for k in item.option_ids] == ["true", "false"], (
                item.option_ids
            )
            cand_idx.append(int(qid[1:]) if seq_qids else j + 1)
        out.append(
            dict(
                input_ids=ids,
                layout=pack_layout(enc),
                candidate_indices=cand_idx,
                n_tokens=len(ids),
            )
        )
    assert [i for g in out for i in g["candidate_indices"]] == list(
        range(1, len(fields) + 1)
    )
    return out
