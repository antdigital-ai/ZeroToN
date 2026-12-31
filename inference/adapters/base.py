import hashlib, json, math
from pathlib import Path
from ..interfaces import ModelInfo, Request, ServerSpec
from ..strategies import restore
from .encoding import TASK


def softmax_pair(true, false):
    z = math.exp(-abs(true - false))
    return 1 / (1 + z) if true >= false else z / (1 + z)


def binary_question(question, choice):
    return dict(
        type="noul",
        instructions=question + TASK + " " + choice + "\nDescription: ",
        criteria={
            "true": "The candidate is correct",
            "false": "The candidate is incorrect",
        },
    )


class Base:
    def __init__(self, name, settings):
        self.name, self.settings = name, settings

    def inspect(self, model_path):
        root = Path(model_path).resolve()
        backbone = root / self.settings.get("backbone", "")
        files = self.settings["hashes"]
        missing = [f for f in files if not (root / f).is_file()]
        if missing:
            raise FileNotFoundError(f"{self.name}: missing files {missing}")
        for f, want in files.items():
            with (root / f).open("rb") as stream:
                h = hashlib.sha256()
                for block in iter(lambda: stream.read(8 << 20), b""):
                    h.update(block)
            if h.hexdigest() != want:
                raise ValueError(f"Wrong revision: {f}")
        revision = (
            self.settings.get("revision")
            or hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        )
        self.info = ModelInfo(
            self.name,
            root,
            backbone,
            self.settings["limit"],
            revision,
            self.settings["mis"],
        )
        return self.info

    def server_spec(self, info):
        return ServerSpec(
            "inference.adapters.qwen", labels=tuple(getattr(self, "labels", ()))
        )

    def load(self):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(
            str(self.info.backbone), local_files_only=True
        )

    def config(self, path="decision_config.json"):
        return json.loads((self.info.root / path).read_bytes())

    def sequence(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def codes(self, tokenizer):
        return self.config()["token_ids"]


class Binary(Base):
    width = 2
    true_index = 1
    temperature = 1

    def encode(self, item):
        from ..interfaces import EncodedQuestion

        parts = [
            Request(
                self.candidate(item.context, binary_question(item.question, text)), (j,)
            )
            for j, text in enumerate(item.choices)
        ]
        return EncodedQuestion(parts, len(parts))

    def probability(self, values, i, request):
        if len(values) != self.width:
            raise ValueError(f"{self.name}: invalid logit count {len(values)}")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Bad temperature")
        return softmax_pair(
            values[self.true_index] / self.temperature,
            values[1 - self.true_index] / self.temperature,
        )

    def decode(self, encoded, outputs):
        return restore(encoded.count, outputs, self.probability)
