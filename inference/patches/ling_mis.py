"""Batched SGLang MIS extension for Ling. No state reuse between questions."""

import torch, triton
import triton.language as tl


@triton.jit
def tree_attn(
    Q,
    K,
    V,
    O,
    L,
    R,
    Blocks,
    scale,
    H: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    # Prefix queries are causal. Each item sees the entire
    # prefix and its own causal suffix. No branches can write to prefix.
    h = tl.program_id(1)
    # A block never straddles requests. Shift all six pointers together.
    block = Blocks + 4 * tl.program_id(0)
    off = tl.load(block)
    T = tl.load(block + 1)
    prefix = tl.load(block + 2)
    i = tl.load(block + 3) + tl.arange(0, BM)
    Q = Q + off * H * D
    K = K + off * H * D
    V = V + off * H * DV
    O = O + off * H * DV
    L = L + off
    R = R + off
    d = tl.arange(0, 128)
    left = tl.load(L + i, mask=i < T, other=0)
    right = tl.load(R + i, mask=i < T, other=0)
    lo = tl.min(tl.where(left > 0, left, T), 0)
    hi = tl.max(right, 0)
    q = tl.load(
        Q + (i[:, None] * H + h) * D + d[None, :], mask=i[:, None] < T, other=0.0
    )
    if D == 192:
        tail = 128 + tl.arange(0, 64)
        qr = tl.load(
            Q + (i[:, None] * H + h) * D + tail[None, :], mask=i[:, None] < T, other=0.0
        )
    acc = tl.zeros((BM, 128), tl.float32)
    m = tl.full((BM,), -float("inf"), tl.float32)
    s = tl.zeros((BM,), tl.float32)
    for phase in tl.static_range(2):
        if phase == 0:
            start = 0
            end = tl.minimum(prefix, tl.max(i, 0) + 1)
        else:
            start = lo
            end = tl.maximum(lo, hi)
        for j0 in range(start, end, BN):
            j = j0 + tl.arange(0, BN)
            k = tl.load(
                K + (j[None, :] * H + h) * D + d[:, None],
                mask=j[None, :] < end,
                other=0.0,
            )
            dot = tl.dot(q, k)
            if D == 192:
                kr = tl.load(
                    K + (j[None, :] * H + h) * D + tail[:, None],
                    mask=j[None, :] < end,
                    other=0.0,
                )
                dot = tl.dot(qr, kr, dot)
            if phase == 0:
                mask = (j[None, :] < end) & (j[None, :] <= i[:, None])
            else:
                mask = (
                    (j[None, :] >= left[:, None])
                    & (j[None, :] < right[:, None])
                    & (j[None, :] <= i[:, None])
                )
            logits = tl.where(mask, dot * scale, -float("inf"))
            m1 = tl.maximum(m, tl.max(logits, 1))
            a = tl.exp2(m - m1)
            p = tl.exp2(logits - m1[:, None])
            s = s * a + tl.sum(p, 1)
            v = tl.load(
                V + (j[:, None] * H + h) * DV + d[None, :],
                mask=j[:, None] < end,
                other=0.0,
            )
            acc = tl.dot(p.to(v.dtype), v, acc * a[:, None])
            m = m1
    tl.store(
        O + (i[:, None] * H + h) * DV + d[None, :],
        acc / s[:, None],
        mask=i[:, None] < T,
    )


def install():
    from sglang.srt.layers.attention.linear.kda_backend import (
        KDAAttnBackend,
        causal_conv1d_fn,
    )
    from sglang.srt.layers.radix_attention import RadixAttention

    if getattr(KDAAttnBackend, "_ling_branches", False):
        return
    regular = KDAAttnBackend.forward_extend
    dense = RadixAttention.forward

    def extend(self, layer, forward_batch, mixed_qkv, a, b, **kw):
        fb = forward_batch
        if fb.multi_item_delimiter_indices is None:
            return regular(self, layer, fb, mixed_qkv, a, b, **kw)
        cache = self.state_layer_cache(layer.layer_id)
        xy = cache.conv[0]
        state = cache.temporal
        n, total, segments, owner = fb._ling_kda
        assert len(mixed_qkv) == total and a.shape[1] == b.shape[1] == total
        fb._ling_calls[0] += 1

        def segment(cs, ss, meta):
            cu, idx, has, lens, take = meta
            conv = causal_conv1d_fn(
                mixed_qkv.index_select(0, take).T,
                layer.conv_weights,
                layer.bias,
                activation="silu",
                conv_states=cs.transpose(-1, -2),
                has_initial_state=has,
                cache_indices=idx,
                query_start_loc=cu,
                seq_lens_cpu=lens,
            )
            q, k, v = conv.T.split([layer.q_dim, layer.k_dim, layer.v_dim], -1)
            q = q.unflatten(-1, (-1, layer.head_q_dim))[None]
            k = k.unflatten(-1, (-1, layer.head_k_dim))[None]
            v = v.unflatten(-1, (-1, layer.head_v_dim))[None]
            g = a.index_select(1, take)
            if g.ndim == 3:
                g = g.unflatten(-1, (-1, layer.head_k_dim))
            return self.kernel_dispatcher.extend(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=b.index_select(1, take),
                ssm_states=ss,
                cache_indices=idx,
                query_start_loc=cu,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                lower_bound=layer.lower_bound,
                beta_is_raw=True,
                extend_seq_lens_cpu=lens,
                return_intermediate_states=False,
            )

        conv0 = xy.new_zeros((n, *xy.shape[1:]))
        state0 = state.new_zeros((n, *state.shape[1:]))
        first = segment(conv0, state0, segments[0])
        # Each suffix gets a private copy of its own prefix state.
        last = segment(
            conv0.index_select(0, owner), state0.index_select(0, owner), segments[1]
        )
        out = first.new_zeros((1, total, *first.shape[2:]))
        out.index_copy_(1, segments[0][-1], first)
        out.index_copy_(1, segments[1][-1], last)
        return out

    def attention(self, q, k, v, forward_batch, *args, **kw):
        fb = forward_batch
        if fb.multi_item_delimiter_indices is None:
            return dense(self, q, k, v, fb, *args, **kw)
        H = self.tp_q_head_num
        D = self.qk_head_dim
        DV = self.v_head_dim
        total = fb._ling_kda[1]
        assert (
            D in (128, 192)
            and DV == 128
            and q.numel() == k.numel() == total * H * D
            and v.numel() == total * H * DV
        ), (q.shape, k.shape, v.shape, H, D, DV)
        fb._ling_calls[1] += 1
        out = v.new_zeros((total, H * DV))
        tree_attn[(fb._ling_nblocks, H)](
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            out,
            *fb._ling_ranges,
            self.scaling * 1.4426950408889634,
            H,
            D,
            DV,
            64,
            64,
            num_warps=4,
            num_stages=2,
        )
        return out

    KDAAttnBackend.forward_extend = extend
    KDAAttnBackend.supports_mis = True
    KDAAttnBackend._ling_branches = True
    RadixAttention.forward = attention
    print("LING_MIS_EXTENSIONS_READY", flush=True)


def packed_forward(self, ids, positions, fb, pp):
    from sglang.srt.layers.pooler import EmbeddingPoolerOutput

    marks = fb.multi_item_delimiter_indices
    lengths = list(map(int, fb.extend_seq_lens_cpu))
    assert len(marks) == len(lengths) and sum(lengths) == ids.numel()
    cpu = ids.tolist()
    L = []
    R = []
    pos = []
    opts = []
    ends = []
    counts = []
    blocks = []
    pre = []
    suf = []
    pre_cu = [0]
    suf_cu = [0]
    owner = []
    off = 0
    for j, (row, length) in enumerate(zip(marks, lengths)):
        b = row.tolist()
        p, t = b[0], b[-1]
        assert 0 < p < t and t + 1 == length and cpu[off + t] == 0
        blocks.extend((off, t, p, i) for i in range(0, t, 64))
        pos.extend(range(p))
        L.extend([0] * p)
        R.extend([0] * p)
        pre.extend(range(off, off + p))
        pre_cu.append(len(pre))
        counts.append(len(b) - 1)
        for l, r in zip(b, b[1:]):
            assert p <= l < r <= t
            pos.extend(range(p, p + r - l))
            L.extend([l] * (r - l))
            R.extend([r] * (r - l))
            pair = [i for i in range(off + l, off + r) if cpu[i] == 157157]
            assert len(pair) == 2 and cpu[off + r - 1] == 157153
            opts.append(pair)
            ends.append(off + r - 1)
            suf.extend(range(off + l, off + r))
            suf_cu.append(len(suf))
            owner.append(j)
        pos.append(p)
        L.append(0)
        R.append(0)
        off += length

    def ints(a):
        return torch.tensor(a, dtype=torch.int32, device=ids.device)

    def longs(a):
        return torch.tensor(a, dtype=torch.long, device=ids.device)

    def segments(cu, take, init):
        n = len(cu) - 1
        return (
            ints(cu),
            torch.arange(n, dtype=torch.int32, device=ids.device),
            torch.full((n,), init, device=ids.device, dtype=torch.bool),
            [r - l for l, r in zip(cu, cu[1:])],
            longs(take),
        )

    fb._ling_nblocks = len(blocks)
    fb._ling_ranges = (ints(L), ints(R), ints(blocks))
    fb._ling_kda = (
        len(lengths),
        off,
        (segments(pre_cu, pre, False), segments(suf_cu, suf, True)),
        longs(owner),
    )
    fb._ling_calls = [0, 0]
    positions = positions.new_tensor(pos)
    fb.positions = positions
    x = self.model(
        input_ids=ids, positions=positions, forward_batch=fb, pp_proxy_tensors=pp
    )
    if isinstance(x, tuple):
        x = x[0]
    assert fb._ling_calls == [18, 6], fb._ling_calls
    print("MIS_PREFILL", len(lengths), off, len(opts), *fb._ling_calls, flush=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = self.decision_head(x[longs(ends)][:, None], x[longs(opts)])
    return EmbeddingPoolerOutput(
        embeddings=[v.flatten() for v in z.float().split(counts, dim=0)]
    )
