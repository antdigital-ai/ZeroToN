"""Clef Joint Schema pooler with a local per-request span layout."""

import array
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as Base

_HEX32 = re.compile(r"[0-9a-f]{32}")


class Qwen3_5ForConditionalGeneration(Base):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from sglang.srt.layers.joint_schema_head import (
            JointSchemaHead,
            JointSchemaPooler,
        )

        config = json.loads(
            Path(
                os.environ.get("CLEF_HEAD_CONFIG", "clef_head_config.json")
            ).read_text()
        )
        self.pooler = JointSchemaPooler(
            JointSchemaHead(**config), lambda: self.lm_head.weight
        )

    def load_weights(self, weights, **kwargs):
        ret = super().load_weights(weights, **kwargs)
        assert hasattr(self.pooler, "head")
        print(
            "COMPETITOR",
            os.environ.get("NAME", "clef27b"),
            type(self.pooler).__name__,
            flush=True,
        )
        return ret

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        get_embedding=True,
        pp_proxy_tensors=None,
        **kwargs,
    ):
        if self.is_mrope_enabled:
            positions = forward_batch.mrope_positions
        x = self.model(input_ids, positions, forward_batch)
        if isinstance(x, tuple):
            x = x[0]
        lens = list(map(int, forward_batch.extend_seq_lens_cpu))
        rids = getattr(forward_batch, "rids", None)
        if rids is not None and len(rids) != len(lens):
            raise ValueError("rid/length count mismatch")
        layouts = []
        if rids is not None:
            for rid in rids:
                rid = str(rid)
                layout = None
                if _HEX32.fullmatch(rid):
                    path = Path(os.environ["ZEROTON_LAYOUTS"]) / (rid + ".json")
                    if path.exists():
                        layout = json.loads(path.read_text())
                layouts.append(layout)
        else:
            ids = input_ids.tolist()
            pos = 0
            for n in lens:
                path = (
                    Path(os.environ["ZEROTON_LAYOUTS"])
                    / hashlib.sha256(array.array("i", ids[pos : pos + n])).hexdigest()
                )
                layouts.append(json.loads(path.read_text()) if path.exists() else None)
                pos += n
        forward_batch.decision_layouts = layouts
        return self.pooler(x, forward_batch)


EntryClass = [Qwen3_5ForConditionalGeneration]
