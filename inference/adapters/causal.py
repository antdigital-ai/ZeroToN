"""Model-native pointwise prompts and scalar, pointer, or code readouts."""

import re
from .base import Binary, softmax_pair
from ..templates import openjev, startlux, sii


class OpenJev(Binary):
    def load(self):
        super().load()
        self.temperature = float(
            self.config("checkpoint/temperature.json")["temperature"]
        )

    def candidate(self, context, q):
        (rec,) = openjev.compile_request(context, {"q": q})
        (prompt,) = openjev.candidate_prompts(rec)
        text = self.tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tok(text, truncation=False)["input_ids"]

    def probability(self, values, i, request):
        if len(values) != 1 or self.temperature <= 0:
            raise ValueError("Expected one calibrated binary logit")
        return softmax_pair(values[0] / self.temperature, 0.0)


class StartLux(Binary):
    width = 26
    true_index = 0

    def load(self):
        super().load()
        cfg = self.config()
        self.labels = cfg["letter_token_ids"]
        if startlux.check_tokenizer(self.tok) != self.labels:
            raise ValueError("Incorrect StartLux codebook")
        self.temperature = float(cfg["temperature_by_type"]["noul"])

    def candidate(self, context, q):
        ids, order = startlux.render_ids(
            startlux.from_systemone(context, q),
            self.tok,
            max_length=self.info.limit - 1,
        )
        if order != ["true", "false"]:
            raise ValueError("Unexpected StartLux option order")
        return ids


class SII(Binary):
    def load(self):
        super().load()
        self.codes = sii.option_labels(self.tok)
        self.labels = [self.sequence(x)[0] for x in self.codes]

    def candidate(self, context, q):
        row = dict(
            state=context,
            question=q["instructions"],
            options=[dict(key=k, desc=q["criteria"][k]) for k in ("false", "true")],
        )
        return self.sequence(sii.prompt(self.tok, row, self.codes))

    def probability(self, values, i, request):
        if len(values) != (2 if request.marks else 255):
            raise ValueError("Incorrect SII readout width")
        return super().probability(values[:2], i, request)


class NeoHorse(Binary):
    def load(self):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(self.info.backbone / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        self.markers = [
            self.tok.token_to_id("<|" + k + "|>")
            for k in ("fim_prefix", "fim_middle", "box_start", "box_end", "fim_suffix")
        ]
        if self.markers[-2:] != [248050, 248062] or None in self.markers:
            raise ValueError("Incompatible NeoHorse vocabulary")

    def candidate(self, context, q):
        def text(s):
            return self.tok.encode(
                re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", s), add_special_tokens=False
            ).ids

        start, body, left, right, end = self.markers
        ids = [start] + text(context) + [body] + text(q["instructions"])
        for k, label in [("false", "no"), ("true", "yes")]:
            ids += [left] + text(label + ": " + q["criteria"][k]) + [right]
        return ids + [end]

    def encode(self, item):
        e = super().encode(item)
        e.prefix_limit = e.parts[0].tokens.index(248050) - 1
        return e
