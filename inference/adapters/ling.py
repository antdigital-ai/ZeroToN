from .base import Binary
from .encoding import branches, requests
from ..interfaces import EncodedQuestion, Prediction, Request, ServerSpec


class LingDT(Binary):
    true_index = 0

    def load(self):
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.info.root / "tokenizer.json"))
        self.enc = lambda text: tok.encode(text, add_special_tokens=False).ids

    def server_spec(self, info):
        return ServerSpec("inference.adapters.lingdt")

    def encode(self, item):
        row = dict(
            context=item.context,
            question=item.question,
            choices=[dict(text=c) for c in item.choices],
        )
        n = len(item.choices)
        if self.settings["strategy"] == "joint":
            ((ids, _),) = requests(row, self.enc, "rsp_map", False)
            return EncodedQuestion([Request(ids, tuple(range(n)))], n)
        prefix, items = branches(row, self.enc)
        if 157157 in prefix or any(x.count(157157) != 2 for x in items):
            raise ValueError("Reserved marker")
        return EncodedQuestion(
            [Request(prefix + x, (i,)) for i, x in enumerate(items)],
            n,
            len(prefix),
            "lingdt",
        )

    def decode(self, encoded, outputs):
        if self.settings["strategy"] != "joint":
            return super().decode(encoded, outputs)
        ((_, v),) = outputs
        k = encoded.count
        if len(v) != 2 * k + 1 or v[0] != k or not set(v[1 : k + 1]) <= {0, 1}:
            raise ValueError("Invalid MAP readout")
        return Prediction(v[k + 1 :], v[1 : k + 1])
