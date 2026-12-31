"""LingDT SGLang plugin. Whole groups return [K, selected..., marginals...].
Binary inputs return pairs of true/false logits, in input order.
"""

import os
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM as Native

MARKER = 157157  # </jev_option>
MULTI_DECIDE = 157154  # <multi_decide>
EXPECTED = {
    "config": "9fe361ada0e8bec69e1658e751a9346df680bfd86ff87f2252d01312cda22ddd",
    "tokenizer": "6483eae1db921d05cc285449ea96380b2e8bbd2cc53e1e7c4db2d8f427c5807c",
    "decision_head": "f76eee5cac5b786d7bc8fe3016e5112a5f1b509b70bf9ce6708cd5c3f208dfde",
    "index": "621c3597433bb3f3ef24bb3533681c95215b44c15aa9cc0db0401b538d4f2452",
}


def _sha(path):
    import hashlib

    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(1536, 256)
        self.key = nn.Linear(1536, 256)

    def forward(self, d, x):
        return (self.query(d.expand_as(x)) * self.key(x)).sum(
            -1, dtype=torch.float32
        ) / 16


class BailingMoeV3ForCausalLM(Native):
    def load_weights(self, weights, **kwargs):
        import json
        import sys

        if not __debug__:
            raise RuntimeError("Python assertions are required")
        if os.environ.get("ZEROTON_MIS") == "1":
            from inference.patches.ling_mis import install

            install()
        ck = Path(os.environ["MODEL"]).resolve()
        assert _sha(ck / "config.json") == EXPECTED["config"]
        assert _sha(ck / "tokenizer.json") == EXPECTED["tokenizer"]
        assert _sha(ck / "decision_head.safetensors") == EXPECTED["decision_head"]
        assert _sha(ck / "model.safetensors.index.json") == EXPECTED["index"]

        wanted = set(
            json.loads((ck / "model.safetensors.index.json").read_bytes())["weight_map"]
        )
        seen = set()

        def full_weights():
            for name, w in weights:
                if name in {"query.weight", "key.weight", "query.bias", "key.bias"}:
                    continue
                assert name in wanted and name not in seen, name
                seen.add(name)
                yield name, w

        loaded = super().load_weights(full_weights(), **kwargs)
        assert seen == wanted, sorted(wanted - seen)[:3]

        # ---- r03 Pointer (FP32 head) ----
        ptr = load_file(str(ck / "decision_head.safetensors"), device="cpu")
        assert set(ptr) == {"query.weight", "key.weight", "query.bias", "key.bias"}
        hstate = torch.load(ck / "head.pt", map_location="cpu", weights_only=True)
        for k, v in ptr.items():
            ref = hstate["head"][k.replace("query.", "q.").replace("key.", "k.")]
            assert torch.equal(v, ref), f"pointer mismatch {k}"
        dev = next(self.model.parameters()).device
        self.decision_head = Pointer().to(device=dev, dtype=torch.float32)
        self.decision_head.load_state_dict(ptr, strict=True)
        self.decision_head.requires_grad_(False)

        # ---- r03 pure RSP v1 head (CPU FP32, as in ling_rsp.py reference) ----
        arch_sha = _sha(ck / "runtime" / "kev" / "rsp_head.py")
        assert arch_sha == hstate["architecture_sha256"], (
            arch_sha,
            hstate["architecture_sha256"],
        )
        assert hstate.get("sdk") in (None, arch_sha)
        payload = torch.load(ck / "rsp_head.pt", map_location="cpu", weights_only=True)
        assert payload["rsp_schema_version"] == 1
        assert payload["multi_decoder"] == "rsp_map" and payload["multi_loss"] == "rsp"
        assert payload["rsp_config"]["count_residual"] == 0
        assert payload["rsp_config"] == hstate["rsp"]["rsp_config"]
        assert set(payload["rsp_state_dict"]) == set(hstate["rsp"]["rsp_state_dict"])
        for k, v in payload["rsp_state_dict"].items():
            assert torch.equal(v, hstate["rsp"]["rsp_state_dict"][k]), (
                f"rsp mismatch {k}"
            )
        rt = str(ck / "runtime")
        if rt not in sys.path:
            sys.path.insert(0, rt)
        from kev import rsp_head as cr

        assert _sha(cr.__file__) == arch_sha, (
            "imported rsp_head.py is not the r03 architecture"
        )
        saved_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            with torch.device("cpu"):
                rsp = (
                    cr.from_checkpoint(payload)
                    .cpu()
                    .float()
                    .eval()
                    .requires_grad_(False)
                )
        finally:
            torch.set_default_dtype(saved_dtype)
        for key, tensor in rsp.state_dict().items():
            assert torch.equal(tensor, payload["rsp_state_dict"][key].cpu()), key
        assert set(rsp.state_dict()) == {
            "trunk.weight",
            "trunk.bias",
            "out.weight",
            "out.bias",
        }
        assert sum(v.numel() for v in rsp.parameters()) == 57932
        assert rsp.count_trunk is None and rsp.count_out is None
        assert all(v.dtype == torch.float32 for v in rsp.parameters())
        self.rsp = rsp  # stays on CPU in float32
        self._cr = cr
        self._rsp_ready = False
        if isinstance(loaded, set):
            loaded.update(
                k
                for k, _ in self.named_parameters()
                if k.startswith(("decision_head.", "rsp."))
            )
        meta = dict(
            kind="r03_pure_rsp_v1_map",
            pointer_sha256=EXPECTED["decision_head"],
            head_pt_sha256=_sha(ck / "head.pt"),
            rsp_pt_sha256=_sha(ck / "rsp_head.pt"),
            rsp_py_sha256=arch_sha,
            tensors=len(seen),
            rsp_params=57932,
            attn="causal",
        )
        print("R03_RSP_HEAD_READY", json.dumps(meta, sort_keys=True), flush=True)
        return loaded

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
        if not forward_batch.forward_mode.is_extend():
            return EmbeddingPoolerOutput(
                embeddings=[
                    input_ids.new_zeros(0).float()
                    for _ in range(forward_batch.batch_size or 1)
                ]
            )
        if any(int(t) for t in (forward_batch.extend_prefix_lens_cpu or [])):
            raise ValueError("Expected full prefill (no prefix cache)")
        marks = forward_batch.multi_item_delimiter_indices
        if marks is not None and any(len(row) for row in marks):
            if os.environ.get("ZEROTON_MIS") != "1" or not all(
                len(row) >= 2 for row in marks
            ):
                raise ValueError("Expected a dedicated MIS server and packed inputs")
            from inference.patches.ling_mis import packed_forward

            return packed_forward(
                self, input_ids, positions, forward_batch, pp_proxy_tensors
            )

        ids = input_ids.tolist()
        lengths = list(map(int, forward_batch.extend_seq_lens_cpu))
        if sum(lengths) != len(ids):
            raise ValueError("invalid input layout")

        h = self.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if isinstance(h, tuple):
            h = h[0]

        # Real client rows are whole-group multi sequences ending with <multi_decide>
        # and containing one </jev_option> per candidate.  SGLang's /health probe sends
        # a placeholder input_ids=[0]; such rows receive an empty embedding instead of
        # failing the engine (the client strictly validates every real response).
        row_ends, row_pos = [], []
        invalid = 0
        acc = 0
        for n in lengths:
            s, e = acc, acc + n - 1
            acc += n
            if n <= 0 or ids[e] not in (MULTI_DECIDE, 157153):
                row_ends.append(None)
                row_pos.append(None)
                invalid += 1
                continue
            m = [s + j for j, t in enumerate(ids[s : e + 1]) if t == MARKER]
            if not m:
                row_ends.append(None)
                row_pos.append(None)
                invalid += 1
                continue
            row_ends.append(e)
            row_pos.append(m)

        valid = [b for b in range(len(lengths)) if row_ends[b] is not None]
        out = [h.new_zeros(0).float() for _ in lengths]
        if valid:
            bv = len(valid)
            kmax = max(len(row_pos[b]) for b in valid)
            ends_t = torch.tensor(
                [row_ends[b] for b in valid], dtype=torch.long, device=h.device
            )
            mask = torch.zeros((bv, kmax), dtype=torch.bool, device=h.device)
            flat = []
            for r, b in enumerate(valid):
                p = row_pos[b]
                mask[r, : len(p)] = True
                flat.extend(p)
            idx_t = torch.tensor(flat, dtype=torch.long, device=h.device)
            d = h[ends_t]  # [Bv, H] bf16
            x = h.new_zeros((bv, kmax, h.shape[-1]))  # [Bv, K, H]
            x[mask] = h[idx_t]

            # Pointer: same bf16 autocast linear + fp32 dot / sqrt(256) as reference.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                q = self.decision_head.query(d[:, None].expand_as(x))
                k = self.decision_head.key(x)
                z = (q * k).sum(-1, dtype=torch.float32) / 16

            z = z.float().cpu()
            k = k.float().cpu()
            d = d.float().cpu()
            for r, b in enumerate(valid):
                n = len(row_pos[b])
                zz = z[r : r + 1, :n]
                dd = d[r : r + 1]
                if ids[row_ends[b]] == MULTI_DECIDE:
                    m = torch.ones_like(zz, dtype=torch.bool)
                    st = self.rsp(dd, k[r : r + 1, :n], zz, m)
                    dec = self._cr.decode_map(zz, m, st)
                    p, y = dec.marginal_probability[0], dec.selected[0]
                    out[b] = torch.cat([zz.new_tensor([n]), y.float(), p]).to(h.device)
                elif n == 2:
                    out[b] = zz[0].to(h.device)
            if not self._rsp_ready:
                self._rsp_ready = True
                print(
                    "RSP_FORWARD_READY batch",
                    len(lengths),
                    "valid",
                    bv,
                    "invalid",
                    invalid,
                    "maxK",
                    kmax,
                    "markers",
                    len(flat),
                    flush=True,
                )
        elif not self._rsp_ready:
            print("RSP_FORWARD_PLACEHOLDER_ONLY batch", len(lengths), flush=True)
        return EmbeddingPoolerOutput(embeddings=out)


EntryClass = [BailingMoeV3ForCausalLM]
