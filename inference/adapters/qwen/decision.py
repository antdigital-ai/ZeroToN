"""TP=1 prefill plugin for the Qwen3.5-based binary decision models."""

import json, os
from pathlib import Path
import torch
from torch.nn.functional import linear
from safetensors.torch import load_file
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration as Base


def use_real_first_tokens():
    """The first token in a suffix is data even in FlashInfer's delimiter slot."""
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend

    original = FlashInferAttnBackend._process_multi_item_scoring
    if getattr(original, "real_tokens", False):
        return

    def with_first(self, batch):
        params = original(self, batch)
        if params.token_pos_in_items_ptr is not None:
            for v in [params.token_pos_in_items_ptr, params.max_item_len_ptr]:
                v.copy_((v.to(torch.int32) + 1).to(v.dtype))
        return params

    with_first.real_tokens = True
    FlashInferAttnBackend._process_multi_item_scoring = with_first


def merge_jev(weights, root, dev):
    state = load_file(str(root / "adapter/adapter_model.safetensors"))
    count = 0
    for k, v in weights:
        name = "base_model." + k.replace(
            "model.language_model.", "model."
        ).removesuffix(".weight")
        if name + ".lora_A.weight" in state:
            a = state[name + ".lora_A.weight"].to(dev).float()
            b = state[name + ".lora_B.weight"].to(dev).float()
            assert a.shape[0] == b.shape[1] == 8
            v = (v.to(dev).bfloat16().float() + 2 * (b @ a)).bfloat16()
            count += 1
        yield k, v
    assert count * 2 == len(state) > 0


class Qwen3_5ForConditionalGeneration(Base):
    def _load_decision_readout(self):
        if (
            os.environ["ZEROTON_FAMILY"] == "D3"
            and self.lm_head.weight.data_ptr()
            == self.model.embed_tokens.weight.data_ptr()
        ):
            return
        return super()._load_decision_readout()

    def load_weights(self, weights, **kwargs):
        if not __debug__:
            raise RuntimeError("Assertions required")
        self.family = f = os.environ["ZEROTON_FAMILY"]
        root = Path(os.environ["ZEROTON_MODEL"])
        dev = next(self.parameters()).device
        if os.environ["ZEROTON_MIS"] == "1":
            use_real_first_tokens()
        if f == "OpenJev":
            ck = root / "checkpoint"
            weights = merge_jev(weights, ck, dev)
            head = torch.load(ck / "head.pt", map_location="cpu", weights_only=True)
        elif f == "NeoHorse":
            head = load_file(str(root / "pointer_head.safetensors"))
            weights = (
                ("model." + k if k.startswith(("language_model.", "visual.")) else k, v)
                for k, v in weights
            )
        ret = super().load_weights(weights, **kwargs)
        if f in ("NeoHorse", "OpenJev"):
            self.decision = {k: v.to(dev).float() for k, v in head.items()}
        else:
            self.codes = torch.tensor(
                json.loads(os.environ["ZEROTON_LABELS"]), device=dev, dtype=torch.long
            )
        if f in ("H2O", "PPLX", "D3"):
            from sglang.srt.layers.radix_attention import RadixAttention

            types = [
                str(m.attn_type)
                for m in self.model.modules()
                if isinstance(m, RadixAttention)
            ]
            if not types or not all("ENCODER_ONLY" in t.upper() for t in types):
                raise RuntimeError("Expected bidirectional full-attention layers")
        if f in ("D3", "H2O"):
            file, key = ("readout", "weight") if f == "D3" else ("label_rows", "W")
            self.rows = (
                load_file(str(root / (file + ".safetensors")))[key].float().to(dev)
            )
            assert len(self.rows) == len(self.codes)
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
        fb = forward_batch
        if any(fb.extend_prefix_lens_cpu or []):
            raise ValueError("Prefix cache enabled")
        marks = fb.multi_item_delimiter_indices
        packed = marks is not None and any(len(m) for m in marks)
        if packed and os.environ["ZEROTON_MIS"] != "1":
            raise ValueError("Unexpected MIS input")
        ids = input_ids.tolist() if self.family == "NeoHorse" else None
        off = 0
        ends = []
        sizes = []
        opts = []
        pos = []
        for i, length in enumerate(fb.extend_seq_lens_cpu):
            length = int(length)
            if packed:
                boundaries = marks[i].tolist()
                n = boundaries[0]
                assert n > 0 and boundaries[-1] == length - 1
                pos.extend(range(n))
            else:
                boundaries = [0, length]
            sizes.append(len(boundaries) - 1)
            for l, r in zip(boundaries, boundaries[1:]):
                assert 0 <= l < r <= length
                if packed:
                    pos.extend(range(n, n + r - l))
                ends.append(off + r - 1)
                if ids is not None:
                    pair = [j for j in range(off + l, off + r) if ids[j] == 248050]
                    if len(pair) != 2 or ids[off + r - 1] != 248062:
                        raise ValueError("Incorrect pointer markers")
                    opts.append(pair)
            if packed:
                pos.append(n)
            off += length
        assert off == len(input_ids)
        if packed:
            assert len(pos) == off
            positions = positions.new_tensor(pos)
            if self.is_mrope_enabled:
                positions = positions[None, :].expand(3, -1).contiguous()
        elif self.is_mrope_enabled:
            positions = fb.mrope_positions
        x = self.model(input_ids, positions, fb)
        if isinstance(x, tuple):
            x = x[0]
        last = x[ends]
        if self.family == "NeoHorse":

            def project(k, y):
                return linear(
                    y.float(), self.decision[k + ".weight"], self.decision[k + ".bias"]
                )

            keys = project(
                "k", x[torch.tensor(opts, device=x.device, dtype=torch.long)]
            )
            z = torch.bmm(keys, project("q", last).unsqueeze(-1)).squeeze(-1) / 16
        elif self.family == "OpenJev":
            z = linear(last.float(), self.decision["weight"], self.decision.get("bias"))
        elif hasattr(self, "rows"):
            z = linear(last.float(), self.rows)
        else:
            codes = self.codes[:2] if packed and self.family == "SII" else self.codes
            w = self.lm_head.weight.index_select(0, codes)
            z = (
                linear(last.float(), w.float())
                if self.family == "StartLux"
                else linear(last, w)
            )
        return EmbeddingPoolerOutput(
            embeddings=[v.flatten() for v in z.float().split(sizes)]
        )


EntryClass = [Qwen3_5ForConditionalGeneration]
