"""Public decision model contract. Candidate IDs stay on the client."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol


@dataclass(frozen=True)
class VisibleQuestion:
    context: str
    question: str
    choices: tuple


@dataclass(frozen=True)
class Request:
    tokens: list
    indices: tuple
    marks: Optional[list] = None
    layout: Optional[list] = None


@dataclass
class EncodedQuestion:
    parts: list
    count: int
    prefix_limit: Optional[int] = None
    metadata: object = None


@dataclass(frozen=True)
class ModelInfo:
    name: str
    root: Path
    backbone: Path
    limit: int
    revision: str
    mis: bool


@dataclass(frozen=True)
class ServerSpec:
    plugin: str
    flags: tuple = ()
    labels: tuple = ()


@dataclass
class Prediction:
    scores: list
    selected: Optional[list] = None


class Adapter(Protocol):
    settings: dict
    info: ModelInfo

    def load(self) -> None: ...
    def inspect(self, model_path: Path) -> ModelInfo: ...
    def server_spec(self, info: ModelInfo) -> ServerSpec: ...
    def encode(self, item: VisibleQuestion) -> EncodedQuestion: ...
    def decode(self, encoded: EncodedQuestion, outputs: list) -> Prediction: ...
