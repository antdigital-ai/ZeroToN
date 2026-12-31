from .base import Binary
from ..templates import d3, pplx, h2o, pooled_readout


class Codes(Binary):
    width = 255

    def load(self):
        super().load()
        cfg = self.config()
        self.labels = cfg["token_ids"]
        self.codes = cfg["codes"]
        self.temperature = float(cfg["temperature"])
        if (
            len(self.labels) != self.width
            or cfg["attention_mode"] != "noncausal_full_attention"
        ):
            raise ValueError("Expected 255-way full-attention readout")


class D3(Codes):
    def load(self):
        super().load()
        self.tok.padding_side = "left"
        if d3.answer_codes(self.tok) != (self.codes, self.labels):
            raise ValueError("Incorrect d3 answer codes")

    def candidate(self, context, q):
        if d3.options(q)[0] != ["false", "true"]:
            raise ValueError("Unexpected d3 code order")
        return self.sequence(d3.render(self.tok, context, q, self.codes))


class PPLX(Codes):
    def candidate(self, context, q):
        if pplx.options(q)[0] != ["false", "true"]:
            raise ValueError("Unexpected PPLX code order")
        msg = pplx.decision_messages(dict(state=context, question=q), self.codes)
        return self.sequence(
            self.tok.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        )


class H2O(Binary):
    def load(self):
        super().load()
        self.native = h2o.H2OBackend(self.info.root, self.tok, self.info.limit)
        self.labels = self.native.rows.ids

    def candidate(self, context, q):
        row = self.native.encode(context, q)
        if row["names"] != ["true", "false"]:
            raise ValueError("Unexpected H2O code order")
        return row["ids"]

    def probability(self, values, i, request):
        e = self.native
        if len(values) != len(self.labels):
            raise ValueError("Incorrect H2O label count")
        logits = {
            k: pooled_readout.softcap(v, e.rows.softcap)
            for k, v in zip(self.labels, values)
        }
        groups = [(k, e.group[k]) for k in e.labels[:2]]
        # The benchmark uses the native probability before the confidence floor.
        return h2o._probabilities(
            pooled_readout.group_logprobs(logits, groups), e.temp["noul"]
        )[0]
