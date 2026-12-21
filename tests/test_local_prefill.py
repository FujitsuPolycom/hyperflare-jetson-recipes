# SPDX-License-Identifier: Apache-2.0

"""Check the single-request attention schedule without loading the CUDA extension."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_jetson_recipes.recipes.inkling2_mini import decoder


@pytest.mark.parametrize(("tokens", "width"), [(2048, 256), (2048, 512), (3072, 512), (4096, 512)])
def test_local_prefill_reuses_ring_after_attention(monkeypatch, tokens, width):
    cfg = SimpleNamespace(
        num_heads=1, head_dim=1, num_kv_heads=1, d_rel=1, sliding_window=1024,
        qk_l2_clip_threshold=1, rel_l2_clip_threshold=1,
        log_scaling_n_floor=1, log_scaling_alpha=1, rms_norm_eps=1e-6,
    )
    lw = SimpleNamespace(q_l2_clip=None, rel_l2_clip=None, rpb_rows=None)
    start = 3029
    ring = torch.empty(1024 + width, dtype=torch.int64)
    rows = torch.arange(tokens)
    qg = torch.stack((rows, -rows), dim=1)
    rel_sink = torch.stack((rows + 1, rows + 2), dim=1)
    state = torch.tensor([1], dtype=torch.int32)
    events = []

    def write(qg, qs, rel, rs, k, v, q, r, kc, ks, vc, pos, req, sr, pt, size, *params):
        assert not events or events[-1] == "read"
        events.append("write")
        assert size == 1024 + width and len(pos) == width and sr is state
        assert torch.equal(k.flatten(), qg[:, 0]) and torch.equal(v.flatten(), qg[:, 1])
        assert torch.equal(rel.flatten(), qg[:, 0] + 1)
        valid = pos[pos >= 0]
        kc[valid % size] = valid
        q[:, 0, 0] = qg[:, 0]
        r[:, 0, 0] = rel.flatten()

    def attend(q, r, rpb, sink, kc, ks, vc, sr, starts, lengths, cu_q, pt, out, size, window, step, scale, qg_gate):
        assert events[-1] == "write"
        events.append("read")
        off = (len(events) // 2 - 1) * width
        n = min(width, max(0, count - off))
        assert step == width and window == 1024 and sr is state
        assert starts.tolist() == [start + off] and lengths.tolist() == [n] and cu_q.tolist() == [0, n]
        assert torch.equal(q[:, 0, 0], qg_gate[:, 0]) and torch.equal(r[:, 0, 0] + 1, sink.flatten())
        if n:
            history = torch.arange(start + off - window + 1, start + off + n)
            assert torch.equal(kc[history % size], history)
        out[:n] = q[:n]

    monkeypatch.setattr(decoder, "op_qkv_prep_write_k4v8_fused", write)
    monkeypatch.setattr(decoder, "op_attn_prefill_k4v8", attend)
    for count in (0, 1, width - 1, width, width + 1, tokens - 1, tokens):
        events.clear()
        prior = torch.arange(start - 1024, start)
        ring.fill_(-1)
        ring[prior % len(ring)] = prior
        starts = torch.tensor([start], dtype=torch.int32)
        lengths = torch.tensor([count], dtype=torch.int32)
        cu_q = torch.tensor([0, count], dtype=torch.int32)
        slices = decoder._local_slices(tokens, width, starts, lengths, cu_q)
        pos = torch.where(rows < count, start + rows, -1)
        out = decoder._sliced_local_attention(
            cfg, lw, slices, qg, rel_sink[:, :1], rel_sink[:, 1:], rows, -rows,
            (ring, None, None, len(ring)), pos, torch.zeros_like(rows), state, None, 1,
        )
        assert events == ["write", "read"] * (tokens // width)
        assert torch.equal(out[:count].flatten(), rows[:count])
        tail = prior + count
        assert torch.equal(ring[tail % len(ring)], tail)
        assert starts.tolist() == [start] and lengths.tolist() == [count] and cu_q.tolist() == [0, count]


def test_local_prefill_single_slice_and_invalid_geometry():
    for tokens, step in ((128, 512), (768, 768), (1024, 1024), (1536, 1536)):
        assert decoder._local_slices(tokens, step, None, None, None) == ()
    for tokens, step, rows in ((2048, 512, 2), (2048, 768, 1), (2048, 0, 1)):
        with pytest.raises(ValueError, match="one request"):
            decoder._local_slices(tokens, step, None, torch.ones(rows), None)


@pytest.mark.parametrize("count", [1025, 4096])
def test_draft_taps_preserve_token_and_feature_order(monkeypatch, count):
    from hyperflare_jetson_recipes.recipes.inkling2_mini import dspark

    taps = tuple((torch.arange(count)[:, None] % 71 + i * 9).expand(-1, 64).contiguous().bfloat16() for i in range(4))
    layers = tuple(SimpleNamespace(dflare_norm=torch.arange(64) + i) for i in range(3))
    alpha = torch.arange(12).view(3, 4)
    rows = []

    def mix(features, weights, norm, out, eps):
        rows.append(features.size(0))
        assert features.is_contiguous() and out.is_contiguous() and features.shape[1:] == (4, 64)
        out.copy_((features.float() * weights[None, :, None]).sum(1) + norm)

    monkeypatch.setattr(dspark, "op_dspark_mix_features", mix)
    actual = dspark._mix_tap_slices(taps, alpha, layers, 1e-6)
    assert max(rows) == 512 and sum(rows) == 3 * count
    for i, result in enumerate(actual):
        expected = sum(t.float() * a for t, a in zip(taps, alpha[i])) + layers[i].dflare_norm
        assert torch.equal(result, expected.bfloat16())


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("width", [256, 512])
def test_sliced_message_gate_streams(monkeypatch, local, width):
    net = object.__new__(decoder.PreparedInkling2MiniDecoder)
    net.config = SimpleNamespace(rms_norm_eps=1e-6)
    net.num_cross_pass_streams = 48
    gates = [SimpleNamespace(down=torch.full((64, 128), i + 1), forget_gain=torch.eye(128, 64, dtype=torch.bfloat16))
             for i in range(3)]
    layer = SimpleNamespace(
        is_local=local, controllers=SimpleNamespace(q=gates[0], k=gates[1], v=gates[2]),
        attn_query=None, input_norms=[0] if local else [0, 1, 2],
    )
    t, count = 2048, 1035
    x = (torch.arange(t) % 73).to(torch.bfloat16)[:, None].expand(t, 64).contiguous()
    probs = torch.arange(t)[:, None].expand(t, 48)
    lengths = []

    def residual(sources, query, *, eps, d_active_m):
        lengths.append(d_active_m.item())
        return [sources[0].float() + j for j in range(1 if local else 3)]

    def down(h, n0, n1, p, w, out, stream, ns, eps, active):
        assert ns == 48 and n0.size(0) == n1.size(0) == p.size(0) == width
        assert stream == 8 + w[0, 0] - 1
        assert torch.equal(n0, x[p[:, 0]]) and torch.equal(n1, -n0)
        out.copy_(h + w[0, 0])

    def mix(h, n0, n1, p, gain, norm, out, stream, ns, eps, active):
        assert norm == (0 if local else stream - 8)
        assert active.item() == lengths[-1]
        out.copy_(gain[:, :64] + stream)

    def down3(h, n0, n1, p, wq, wk, wv, q, k, v, base, *args):
        for j, (w, out) in enumerate(zip((wq, wk, wv), (q, k, v))):
            down(h, n0, n1, p, w, out, base + j, *args)

    def mix3(h, n0, n1, p, fq, fk, fv, norm, q, k, v, base, *args):
        for j, (fg, out) in enumerate(zip((fq, fk, fv), (q, k, v))):
            mix(h, n0, n1, p, fg, norm, out, base + j, *args)

    monkeypatch.setattr(decoder, "residual_mix", residual)
    monkeypatch.setattr(decoder, "op_fused_norm_cat_down", down)
    monkeypatch.setattr(decoder, "op_fused_norm_cat_down_3x", down3)
    monkeypatch.setattr(decoder, "op_gate_mix_rmsnorm", mix)
    monkeypatch.setattr(decoder, "op_gate_mix_rmsnorm_3x", mix3)
    slices = decoder._local_slices(t, width, torch.tensor([0]), torch.tensor([count]), torch.tensor([0, count]))
    gates_by_row = decoder._gate_slices(t, torch.tensor([count]), slices)
    assert len(slices) == t // width and len(gates_by_row) == 4
    width = 512
    outputs = net._sliced_message_gates([x], layer, (x, -x, probs), 8, gates_by_row)
    expected = [512, 512, 11, 0]
    assert lengths == expected and len(outputs) == 3
    for i, out in enumerate(outputs):
        assert out.dtype == torch.bfloat16 and torch.equal(out[:count], x[:count] + 9 + (2 if local else 3) * i)
