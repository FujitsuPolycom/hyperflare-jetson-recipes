# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unmocked pure-CPU verification suite for Ternary Bonsai 2 4B SM87 preparation.

Verifies:
1. GGUF PTQ1_0 CPU dequantization across all 128 ternary block positions (0..79, 80..119, 120..127),
   FWHT-512 forward/inverse orthogonality, and PrismML tied Hadamard output dot-product identity.
2. Snapshot discovery across mixed 4B/9B GGUF directories (PTQ1_0 vs PQ2_0 selection and *-MTP-* exclusion).
3. Full CPU loading of Bonsai-2-4B PTQ1_0 trunk (tied output, 0 duplicate embedding bytes) + BF16 DFlash2 ->
   16B-aligned Q4_0 (including negative weight clamping safe on ARM64) + Heliopause declare_weights aliasing.
4. ViT 2D RoPE + 64 -> 128 zero-padded attention parity against unpadded scaled_dot_product_attention.
5. Ignition registry resolution, byte-exact StateLayout vs RankCosts parity, 8 GiB Jetson
   Orin Nano planner fit for C=1 (ga10b) & C=4 (@c4) with Vision + DFlash2 ON, frontend asset synthesis,
   and Helios ModelContract protobuf validation.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import struct

from google.protobuf.json_format import ParseDict
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ignition import planning
from ignition.components.capacity import request_capacity
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.parameters import VisionParameters
from ignition.preparation import runtime_core_pb2 as wire
from ignition.preparation.execution import GraphSignature
from ignition.preparation.rebuild_manifest import declare_weights, weight_payload_declaration

from hyperflare_jetson_recipes.components.pq2_q8_linear import pq2_embedding, quantize_q4_0_from_dense_persistent
from hyperflare_jetson_recipes.components.ptq1_0_linear import PTQ1Linear, PTQ1SwiGLU, PTQ1Workspace, fwht_512, ptq1_0_embedding
from hyperflare_jetson_recipes.components.runtime_helpers import RotaryBatchInputs
from hyperflare_jetson_recipes.components.vit_q2q4 import vit_rope_pad_to_128_bf16
from hyperflare_jetson_recipes.gguf_reader import (
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    GGML_TYPE_PQ2_0,
    GGML_TYPE_PTQ1_0,
    GGUFReader,
    _dequantize_ptq1_0_cpu,
)
from hyperflare_jetson_recipes.recipes import resolve
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b import contract as bonsai9b_contract
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.config import (
    Bonsai9BConfig,
    Bonsai9BDFlashConfig,
    Bonsai9BVisionConfig,
    IMAGE_TOKEN_ID,
    _discover_ggufs,
    dflash_yarn_inv_freq_and_mscale,
)
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.pool import (
    ContinuationPool,
    continuation_layout,
    page_bytes,
)
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.recipe import RECIPE
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.tokenizer_export import (
    materialize_bonsai9b_frontend_assets,
)
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.vision import (
    FEATURES,
    PATCHES,
    VisionInputs,
    _apply_vision_rope,
)
from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.weights import (
    Bonsai9BWeights,
    PTQ1Weight,
    tied_output_aliases,
)


def _encode_ptq1_0_blocks(trits: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Pack ternary indices in {0, 1, 2} ([n_blocks, 128]) + float16 scales into 28-byte PTQ1_0 blocks."""
    assert trits.ndim == 2 and trits.shape[1] == 128
    n_blocks = trits.shape[0]
    assert scales_f16.shape == (n_blocks,)
    out = np.zeros((n_blocks, 28), dtype=np.uint8)

    # Inverse of base-3 fixed-point extraction: v_0 = ceil(sum_{t=0}^{k-1} trit_t * 3^{k-1-t} * 256 / 3^k).
    acc16 = np.zeros((n_blocks, 16), dtype=np.int32)
    for t in range(5):
        acc16 = acc16 * 3 + trits[:, 16 * t : 16 * (t + 1)].astype(np.int32)
    out[:, :16] = ((acc16 * 256 + 242) // 243).astype(np.uint8)

    acc8 = np.zeros((n_blocks, 8), dtype=np.int32)
    for t in range(5):
        acc8 = acc8 * 3 + trits[:, 80 + 8 * t : 80 + 8 * (t + 1)].astype(np.int32)
    out[:, 16:24] = ((acc8 * 256 + 242) // 243).astype(np.uint8)

    acch = np.zeros((n_blocks, 2), dtype=np.int32)
    for t in range(4):
        acch = acch * 3 + trits[:, 120 + 2 * t : 120 + 2 * (t + 1)].astype(np.int32)
    out[:, 24:26] = ((acch * 256 + 80) // 81).astype(np.uint8)

    out[:, 26:28] = scales_f16.astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    return out.tobytes()


def _encode_pq2_0_blocks(trits: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Pack ternary indices in {0, 1, 2} ([n_blocks, 128]) + float16 scales into 34-byte PQ2_0 blocks."""
    n_blocks = trits.shape[0]
    out = np.zeros((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = scales_f16.astype(np.float16).view(np.uint8).reshape(n_blocks, 2)
    q = trits.reshape(n_blocks, 32, 4).astype(np.uint8)
    out[:, 2:] = q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)
    return out.tobytes()


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_gguf_kv(key: str, value) -> bytes:
    buf = bytearray(_pack_gguf_str(key))
    if isinstance(value, bool):
        buf += struct.pack("<I?", 7, value)
    elif isinstance(value, int):
        if value < 0:
            buf += struct.pack("<Ii", 5, value)
        else:
            buf += struct.pack("<II", 4, value)
    elif isinstance(value, float):
        buf += struct.pack("<If", 6, value)
    elif isinstance(value, str):
        buf += struct.pack("<I", 8) + _pack_gguf_str(value)
    elif isinstance(value, (list, tuple)):
        if not value:
            buf += struct.pack("<IIQ", 9, 8, 0)
        elif isinstance(value[0], bool):
            buf += struct.pack("<IIQ", 9, 7, len(value))
            buf += struct.pack("<" + "?" * len(value), *value)
        elif isinstance(value[0], int):
            buf += struct.pack("<IIQ", 9, 5, len(value))
            buf += struct.pack("<" + "i" * len(value), *value)
        elif isinstance(value[0], float):
            buf += struct.pack("<IIQ", 9, 6, len(value))
            buf += struct.pack("<" + "f" * len(value), *value)
        elif isinstance(value[0], str):
            buf += struct.pack("<IIQ", 9, 8, len(value))
            for item in value:
                buf += _pack_gguf_str(item)
        else:
            raise TypeError(f"Unsupported GGUF array element type: {type(value[0])}")
    else:
        raise TypeError(f"Unsupported GGUF value type: {type(value)}")
    return bytes(buf)


def _write_gguf_v3(
    path: Path,
    metadata: dict[str, object],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> None:
    """Write a 32-byte aligned GGUF v3 file with PyTorch-ordered tensor shapes."""
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for k, v in metadata.items():
        header += _pack_gguf_kv(k, v)

    offset = 0
    payloads = []
    for name, shape, ggml_type, raw in tensors:
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(shape))
        for d in reversed(shape):
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(ggml_type), offset)
        padded_len = (len(raw) + 31) // 32 * 32
        payloads.append(raw + b"\x00" * (padded_len - len(raw)))
        offset += padded_len

    pad = (32 - (len(header) % 32)) % 32
    path.write_bytes(bytes(header) + (b"\x00" * pad) + b"".join(payloads))


def _bf16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def _f32_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to(torch.float32).contiguous().numpy().tobytes()


def test_ptq1_0_cpu_dequant_and_embedding_hadamard_tied_identity(tmp_path: Path):
    rng = np.random.default_rng(42)
    vocab, hidden = 16, 2560
    n_blocks = vocab * (hidden // 128)
    trits = rng.integers(0, 3, size=(n_blocks, 128), dtype=np.int16)
    scales = rng.uniform(0.02, 0.25, size=(n_blocks,)).astype(np.float16)

    ptq1_bytes = _encode_ptq1_0_blocks(trits, scales)
    pq2_bytes = _encode_pq2_0_blocks(trits, scales)

    expected = ((trits.astype(np.float32) - 1.0) * scales.astype(np.float32)[:, None]).reshape(vocab, hidden)
    deq_ptq1 = _dequantize_ptq1_0_cpu(memoryview(ptq1_bytes), (vocab, hidden)).numpy()
    assert np.max(np.abs(deq_ptq1 - expected)) == 0.0

    # Verify GGUFReader.read_tensor decodes both PTQ1_0 and PQ2_0 to identical ternary weights.
    gguf_both = tmp_path / "ptq1_and_pq2.gguf"
    _write_gguf_v3(
        gguf_both,
        metadata={},
        tensors=[
            ("w_ptq1", (vocab, hidden), GGML_TYPE_PTQ1_0, ptq1_bytes),
            ("w_pq2", (vocab, hidden), GGML_TYPE_PQ2_0, pq2_bytes),
        ],
    )
    reader = GGUFReader(gguf_both)
    read_ptq1 = reader.read_tensor("w_ptq1").numpy()
    read_pq2 = reader.read_tensor("w_pq2").numpy()
    assert np.max(np.abs(read_ptq1 - expected)) == 0.0
    assert np.max(np.abs(read_pq2 - expected)) == 0.0

    raw_ptq1_u8 = torch.from_numpy(np.frombuffer(ptq1_bytes, dtype=np.uint8).copy())
    signs = torch.where(torch.arange(hidden) % 2 == 0, 1.0, -1.0).float()

    # Verify FWHT-512 forward + inverse orthogonality and K==0 guard.
    g = torch.Generator().manual_seed(7)
    x = torch.randn((5, hidden), generator=g, dtype=torch.bfloat16)
    x_rot = fwht_512(x, signs, inverse=False)
    x_rec = fwht_512(x_rot, signs, inverse=True)
    assert torch.max(torch.abs(x_rec.float() - x.float())).item() < 3e-2
    zero_raised = False
    try:
        fwht_512(torch.empty((2, 0), dtype=torch.bfloat16), None)
    except ValueError:
        zero_raised = True
    assert zero_raised

    # Verify PrismML Hadamard tied output identity and PTQ1_0 vs PQ2_0 Hadamard-512 embedding parity.
    ids = torch.arange(vocab, dtype=torch.int64)
    emb_unrotated = ptq1_0_embedding(
        raw_ptq1_u8,
        ids,
        vocab_size=vocab,
        hidden_size=hidden,
        signs=signs,
        hadamard_block_size=512,
    )
    pq2_arr = np.frombuffer(pq2_bytes, dtype=np.uint8).reshape(n_blocks, 34)
    pq2_scales = torch.from_numpy(np.ascontiguousarray(pq2_arr[:, :2]).view(np.float16).reshape(-1).copy())
    pq2_qs = torch.from_numpy(np.ascontiguousarray(pq2_arr[:, 2:]).view(np.int32).reshape(-1).copy())
    emb_pq2 = pq2_embedding(
        pq2_qs,
        pq2_scales,
        ids,
        vocab_size=vocab,
        hidden_size=hidden,
        signs=signs,
        hadamard_block_size=512,
    )
    assert torch.equal(emb_unrotated, emb_pq2)

    z_bf16 = torch.from_numpy(expected).to(torch.bfloat16)
    h = torch.randn((3, hidden), generator=g, dtype=torch.bfloat16)
    logits_direct = h.float() @ emb_unrotated.float().t()
    h_rot = fwht_512(h, signs, inverse=False)
    logits_tied = h_rot.float() @ z_bf16.float().t()
    rel_err = torch.norm(logits_direct - logits_tied) / torch.norm(logits_direct)
    assert rel_err.item() < 1e-2

    # Verify PTQ1Linear / PTQ1SwiGLU accept hadamard_block_size=4096 consistently with Bonsai9BConfig.
    ws = PTQ1Workspace(torch.device("cpu"), max_tokens=1, max_k=4096, max_dequant_elems=1024)
    lin4096 = PTQ1Linear(raw_ptq1_u8, vocab, 4096, signs=torch.ones(4096), workspace=ws, hadamard_block_size=4096)
    swiglu4096 = PTQ1SwiGLU(raw_ptq1_u8, vocab, 4096, signs=torch.ones(4096), workspace=ws, hadamard_block_size=4096)
    assert lin4096.hadamard_block_size == 4096 and swiglu4096.hadamard_block_size == 4096


def test_discover_ggufs_4b_vs_9b_and_mtp_exclusion(tmp_path: Path):
    d4 = tmp_path / "bonsai4b"
    d4.mkdir()
    for fname in (
        "Ternary-Bonsai-2-4B-DFlash2-BF16.gguf",
        "Ternary-Bonsai-2-4B-PQ2_0-MTP-Q8_0.gguf",
        "Ternary-Bonsai-2-4B-PQ2_0.gguf",
        "Ternary-Bonsai-2-4B-PTQ1_0.gguf",
        "Ternary-Bonsai-2-4B-Q2_0.gguf",
        "Ternary-Bonsai-2-4B-mmproj-BF16.gguf",
        "Ternary-Bonsai-2-4B-mmproj-Q8_0.gguf",
    ):
        (d4 / fname).write_bytes(b"GGUF")

    trunk, mmproj, dflash = _discover_ggufs(d4)
    assert trunk.name == "Ternary-Bonsai-2-4B-PTQ1_0.gguf"
    assert mmproj is not None and mmproj.name == "Ternary-Bonsai-2-4B-mmproj-BF16.gguf"
    assert dflash is not None and dflash.name == "Ternary-Bonsai-2-4B-DFlash2-BF16.gguf"

    trunk_pq2, _, _ = _discover_ggufs(d4, prefer_quant="pq2")
    assert trunk_pq2.name == "Ternary-Bonsai-2-4B-PQ2_0.gguf"

    bad_pq_raised = False
    try:
        _discover_ggufs(d4, prefer_quant="ptq1_0")
    except ValueError:
        bad_pq_raised = True
    assert bad_pq_raised

    # Ensure 9B snapshots still default to PQ2_0 and ignore *-MTP-*.gguf.
    d9 = tmp_path / "bonsai9b"
    d9.mkdir()
    for fname in (
        "Ternary-Bonsai-2-9B-DFlash2-Q8_0.gguf",
        "Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf",
        "Ternary-Bonsai-2-9B-PQ2_0.gguf",
        "Ternary-Bonsai-2-9B-PTQ1_0.gguf",
        "Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf",
    ):
        (d9 / fname).write_bytes(b"GGUF")
    trunk9, mmproj9, dflash9 = _discover_ggufs(d9)
    assert trunk9.name == "Ternary-Bonsai-2-9B-PQ2_0.gguf"
    assert mmproj9 is not None and mmproj9.name == "Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf"
    assert dflash9 is not None and dflash9.name == "Ternary-Bonsai-2-9B-DFlash2-Q8_0.gguf"


def test_quantize_q4_0_from_dense_negative_weights_arm64_safe():
    g = torch.Generator().manual_seed(123)
    w = (torch.randn((64, 256), generator=g, dtype=torch.float32) * 0.7 - 0.35).to(torch.bfloat16)
    qs, scales = quantize_q4_0_from_dense_persistent(w, torch.device("cpu"), chunk_rows=16)
    assert qs.dtype == torch.int32 and qs.shape == (64 * (256 // 32) * 4,)
    assert scales.dtype == torch.float16 and scales.shape == (64 * (256 // 32),)

    # Decode packed nibbles back to FP32 and verify close reconstruction across negative & positive weights.
    packed_u8 = qs.view(torch.uint8).view(64, 256 // 32, 16)
    lo = (packed_u8 & 0x0F).to(torch.int32) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int32) - 8
    q_int = torch.cat((lo, hi), dim=-1).float()
    w_deq = (q_int * scales.view(64, 256 // 32, 1).float()).reshape(64, 256)
    rel_err = torch.norm(w.float() - w_deq) / torch.norm(w.float())
    assert rel_err.item() < 0.14
    assert (q_int < 0).any(), "negative weights must map to negative Q4_0 codes"


def test_bonsai4b_config_weights_dflash_bf16_and_tied_alias_manifest(tmp_path: Path):
    rng = np.random.default_rng(99)
    vocab = 128
    hidden = 2560
    inter = 9216
    num_layers = 4  # 3 GDN (0,1,2) + 1 GQA (3)

    def make_ptq1(rows: int, cols: int) -> bytes:
        nb = rows * (cols // 128)
        tr = rng.integers(0, 3, size=(nb, 128), dtype=np.int16)
        sc = np.full((nb,), 0.05, dtype=np.float16)
        return _encode_ptq1_0_blocks(tr, sc)

    had_names = []
    trunk_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (vocab, hidden), GGML_TYPE_PTQ1_0, make_ptq1(vocab, hidden)),
        ("output_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))),
    ]
    for i in range(num_layers):
        p = f"blk.{i}."
        trunk_tensors.append((p + "attn_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))))
        trunk_tensors.append((p + "post_attention_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))))
        for wn, shape in (
            (p + "ffn_up.weight", (inter, hidden)),
            (p + "ffn_gate.weight", (inter, hidden)),
            (p + "ffn_down.weight", (hidden, inter)),
        ):
            had_names.append(wn)
            trunk_tensors.append((wn, shape, GGML_TYPE_PTQ1_0, make_ptq1(*shape)))
        if i == 3:
            for wn, shape in (
                (p + "attn_q.weight", (8192, hidden)),
                (p + "attn_k.weight", (1024, hidden)),
                (p + "attn_v.weight", (1024, hidden)),
                (p + "attn_output.weight", (hidden, 4096)),
            ):
                had_names.append(wn)
                trunk_tensors.append((wn, shape, GGML_TYPE_PTQ1_0, make_ptq1(*shape)))
            trunk_tensors.append((p + "attn_q_norm.weight", (256,), GGML_TYPE_F32, _f32_bytes(torch.ones(256))))
            trunk_tensors.append((p + "attn_k_norm.weight", (256,), GGML_TYPE_F32, _f32_bytes(torch.ones(256))))
        else:
            for wn, shape in (
                (p + "attn_qkv.weight", (8192, hidden)),
                (p + "attn_gate.weight", (4096, hidden)),
                (p + "ssm_out.weight", (hidden, 4096)),
            ):
                had_names.append(wn)
                trunk_tensors.append((wn, shape, GGML_TYPE_PTQ1_0, make_ptq1(*shape)))
            trunk_tensors.append((p + "ssm_alpha.weight", (32, hidden), GGML_TYPE_BF16, _bf16_bytes(torch.full((32, hidden), 0.1))))
            trunk_tensors.append((p + "ssm_beta.weight", (32, hidden), GGML_TYPE_BF16, _bf16_bytes(torch.full((32, hidden), -0.1))))
            trunk_tensors.append((p + "ssm_a", (32,), GGML_TYPE_F32, _f32_bytes(torch.ones(32))))
            trunk_tensors.append((p + "ssm_dt.bias", (32,), GGML_TYPE_F32, _f32_bytes(torch.zeros(32))))
            trunk_tensors.append((p + "ssm_conv1d.weight", (8192, 4), GGML_TYPE_F32, _f32_bytes(torch.ones((8192, 4)))))
            trunk_tensors.append((p + "ssm_norm.weight", (128,), GGML_TYPE_F32, _f32_bytes(torch.ones(128))))

    sign_widths = [2560, 4096, 9216]
    sign_vals = [1.0 if (j % 2 == 0) else -1.0 for j in range(sum(sign_widths))]
    trunk_meta = {
        "general.architecture": "qwen35",
        "general.name": "Qwen3.5-4B",
        "qwen35.block_count": num_layers,
        "qwen35.context_length": 262144,
        "qwen35.embedding_length": hidden,
        "qwen35.feed_forward_length": inter,
        "qwen35.full_attention_interval": 4,
        "qwen35.attention.head_count": 16,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.rope.dimension_count": 64,
        "qwen35.rope.dimension_sections": [11, 11, 10],
        "qwen35.rope.freq_base": 10_000_000.0,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.group_count": 16,
        "qwen35.ssm.inner_size": 4096,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.time_step_rank": 32,
        "prism.hadamard.version": 2,
        "prism.hadamard.block_size": 512,
        "prism.hadamard.gdn_v_grouped": True,
        "prism.hadamard.tied_output": True,
        "prism.hadamard.sign_mode": "explicit",
        "prism.hadamard.sign_widths": sign_widths,
        "prism.hadamard.sign_values": sign_vals,
        "prism.hadamard.weight_names": had_names,
        "prism.hadamard.inverse_weight_names": ["token_embd.weight"],
        "tokenizer.ggml.tokens": [f"tok_{k}" for k in range(vocab)],
        "tokenizer.ggml.merges": ["t o", "to k"],
        "tokenizer.ggml.token_type": [1] * vocab,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.chat_template": (
            "{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}"
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
            "{%- endfor %}\n{%- if add_generation_prompt %}<|im_start|>assistant\n{%- endif %}"
        ),
    }
    _write_gguf_v3(tmp_path / "Ternary-Bonsai-2-4B-PTQ1_0.gguf", trunk_meta, trunk_tensors)

    # Vision mmproj header + position_embd matching 4B ViT (depth=24, hidden=1024, heads=16 -> head_dim=64).
    mmproj_meta = {
        "clip.vision.block_count": 24,
        "clip.vision.embedding_length": 1024,
        "clip.vision.attention.head_count": 16,
        "clip.vision.feed_forward_length": 4096,
        "clip.vision.projection_dim": hidden,
        "clip.vision.patch_size": 16,
        "clip.vision.spatial_merge_size": 2,
        "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.image_mean": [0.5, 0.5, 0.5],
        "clip.vision.image_std": [0.5, 0.5, 0.5],
    }
    mmproj_tensors = [
        ("v.position_embd.weight", (2304, 1024), GGML_TYPE_BF16, _bf16_bytes(torch.zeros((2304, 1024)))),
    ]
    _write_gguf_v3(tmp_path / "Ternary-Bonsai-2-4B-mmproj-BF16.gguf", mmproj_meta, mmproj_tensors)

    # DFlash2 BF16 GGUF matching 4B geometry (2 layers for fast CPU load test).
    df_layers = 2
    df_meta = {
        "dflash.block_count": df_layers,
        "dflash.embedding_length": hidden,
        "dflash.feed_forward_length": inter,
        "dflash.attention.head_count": 32,
        "dflash.attention.head_count_kv": 8,
        "dflash.attention.key_length": 128,
        "dflash.attention.layer_norm_rms_epsilon": 1e-6,
        "dflash.block_size": 16,
        "dflash.conv_kernel_size": 2,
        "dflash.conv_group_size": 16,
        "dflash.selector_rank": 256,
        "dflash.selector_top_k": 16,
        "dflash.target_layers": [0, 2],
        "dflash.attention.sliding_window": 4096,
        "dflash.attention.sliding_window_pattern": [True, False],
        "dflash.rope.freq_base": 10_000_000.0,
        "dflash.rope.scaling.type": "none",
        "dflash.rope.scaling.factor": 1.0,
        "tokenizer.ggml.mask_token_id": 99,
    }
    g = torch.Generator().manual_seed(2026)

    def rand_bf16(r: int, c: int) -> bytes:
        return _bf16_bytes((torch.randn((r, c), generator=g) * 0.05))

    df_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("fc.weight", (hidden, 2 * hidden), GGML_TYPE_BF16, rand_bf16(hidden, 2 * hidden)),
        ("enc.output_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))),
        ("output_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))),
        ("selector_hidden.weight", (256, hidden), GGML_TYPE_BF16, rand_bf16(256, hidden)),
        ("selector_predecessor.weight", (vocab, 256), GGML_TYPE_BF16, rand_bf16(vocab, 256)),
        ("selector_successor.weight", (vocab, 256), GGML_TYPE_BF16, rand_bf16(vocab, 256)),
    ]
    for i in range(df_layers):
        p = f"blk.{i}."
        df_tensors.extend([
            (p + "attn_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))),
            (p + "attn_conv_proj.weight", (640, hidden), GGML_TYPE_BF16, rand_bf16(640, hidden)),
            (p + "attn_conv_base", (2, 2, hidden), GGML_TYPE_F32, _f32_bytes(torch.zeros((2, 2, hidden)))),
            (p + "attn_q.weight", (4096, hidden), GGML_TYPE_BF16, rand_bf16(4096, hidden)),
            (p + "attn_k.weight", (1024, hidden), GGML_TYPE_BF16, rand_bf16(1024, hidden)),
            (p + "attn_v.weight", (1024, hidden), GGML_TYPE_BF16, rand_bf16(1024, hidden)),
            (p + "attn_q_norm.weight", (128,), GGML_TYPE_F32, _f32_bytes(torch.ones(128))),
            (p + "attn_k_norm.weight", (128,), GGML_TYPE_F32, _f32_bytes(torch.ones(128))),
            (p + "attn_output.weight", (hidden, 4096), GGML_TYPE_BF16, rand_bf16(hidden, 4096)),
            (p + "ffn_norm.weight", (hidden,), GGML_TYPE_F32, _f32_bytes(torch.ones(hidden))),
            (p + "ffn_conv_proj.weight", (640, hidden), GGML_TYPE_BF16, rand_bf16(640, hidden)),
            (p + "ffn_conv_base", (2, 2, hidden), GGML_TYPE_F32, _f32_bytes(torch.zeros((2, 2, hidden)))),
            (p + "ffn_up.weight", (inter, hidden), GGML_TYPE_BF16, rand_bf16(inter, hidden)),
            (p + "ffn_gate.weight", (inter, hidden), GGML_TYPE_BF16, rand_bf16(inter, hidden)),
            (p + "ffn_down.weight", (hidden, inter), GGML_TYPE_BF16, rand_bf16(hidden, inter)),
        ])
    _write_gguf_v3(tmp_path / "Ternary-Bonsai-2-4B-DFlash2-BF16.gguf", df_meta, df_tensors)

    cfg = Bonsai9BConfig.load(tmp_path, vision=True, dflash=True)
    assert cfg.hadamard_block_size == 512
    assert cfg.tied_output is True
    assert cfg.gdn_v_grouped is True
    assert cfg.gdn_conv_channels == 8192
    assert cfg.vision is not None and cfg.vision.depth == 24 and cfg.vision.head_dim == 64
    assert cfg.dflash is not None and cfg.dflash.rope_scaling_type == "none"
    inv_f, mscale = dflash_yarn_inv_freq_and_mscale(
        head_dim=cfg.dflash.head_dim,
        theta=cfg.dflash.rope_theta,
        scaling_type=cfg.dflash.rope_scaling_type,
        scaling_factor=cfg.dflash.rope_scaling_factor,
        original_context=cfg.dflash.rope_original_context,
        device=torch.device("cpu"),
    )
    assert inv_f.shape == (64,) and mscale == 1.0

    weights = Bonsai9BWeights.load(tmp_path, torch.device("cpu"), load_vision=False, load_dflash=True)
    assert isinstance(weights.token_embd, PTQ1Weight)
    assert isinstance(weights.output_head, PTQ1Weight)
    assert weights.output_head_tied is True
    assert weights.token_embd_inverse_hadamard is True
    assert weights.output_head.hadamard is True
    assert weights.output_head.data.data_ptr() == weights.token_embd.data.data_ptr()
    assert set(weights.hadamard_signs) == {2560, 4096, 9216}

    # Layer shapes & flags
    assert weights.layers[0].kind == "linear_attention"
    assert weights.layers[0].attn_qkvz_packed.out_features == 12288
    assert weights.layers[0].ssm_out.gdn_v_grouped is True
    assert weights.layers[0].ssm_alpha_beta.out_features == 64
    assert weights.layers[0].ffn_up_gate.out_features == inter
    assert weights.layers[3].kind == "full_attention"
    assert weights.layers[3].attn_qkv_packed.out_features == 10240

    # DFlash2 BF16 -> Q4_0 shapes
    assert weights.dflash is not None
    assert weights.dflash.fc.out_features == hidden and weights.dflash.fc.in_features == 2 * hidden
    assert weights.dflash.context_kv_packed.out_features == df_layers * 2 * 1024
    assert weights.dflash.layers[0].attn_conv_proj.out_features == 640
    assert weights.dflash.layers[0].attn_qkv_packed.out_features == 6144
    assert weights.dflash.layers[0].ffn_up_gate.out_features == inter

    # Heliopause declare_weights alias resolution via production tied_output_aliases() (PTQ1Weight + PQ2Weight)
    from dataclasses import dataclass as _dataclass
    from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.weights import PQ2Weight

    ptq1_aliases = tied_output_aliases(weights)
    assert ptq1_aliases == (("weights.output_head.data", "weights.token_embd.data"),)
    decl = declare_weights(
        weights,
        components=("token_embd", "output_norm", "output_head", "hadamard_signs", "dflash"),
        layers=("layers",),
        aliases=ptq1_aliases,
    )
    payload = weight_payload_declaration(decl)
    by_name = {v["name"]: v for v in payload["views"]}
    assert by_name["weights.output_head.data"]["alias_of"] == "weights.token_embd.data"

    @_dataclass
    class _PQ2Holder:
        token_embd: PQ2Weight
        output_head: PQ2Weight
        output_head_tied: bool = True

    pq2_emb = PQ2Weight(
        name="token_embd",
        qs=torch.zeros(64, dtype=torch.int32),
        scales=torch.ones(8, dtype=torch.float16),
        out_features=4,
        in_features=256,
    )
    pq2_head = PQ2Weight(
        name="output_head",
        qs=pq2_emb.qs,
        scales=pq2_emb.scales,
        out_features=4,
        in_features=256,
        hadamard=True,
    )
    pq2_holder = _PQ2Holder(token_embd=pq2_emb, output_head=pq2_head, output_head_tied=True)
    pq2_aliases = tied_output_aliases(pq2_holder)
    assert pq2_aliases == (
        ("weights.output_head.qs", "weights.token_embd.qs"),
        ("weights.output_head.scales", "weights.token_embd.scales"),
    )
    pq2_decl = declare_weights(pq2_holder, components=("token_embd", "output_head"), aliases=pq2_aliases)
    pq2_by_name = {v["name"]: v for v in weight_payload_declaration(pq2_decl)["views"]}
    assert pq2_by_name["weights.output_head.qs"]["alias_of"] == "weights.token_embd.qs"
    assert pq2_by_name["weights.output_head.scales"]["alias_of"] == "weights.token_embd.scales"

    # Frontend asset synthesis for 4B (chat_template boundary marks + 24-block ViT config)
    assets_dir, assets = materialize_bonsai9b_frontend_assets(
        cfg, tmp_path / ".bonsai4b-frontend-assets", vision=True,
    )
    assert "chat_template" in assets
    assert (assets_dir / "chat_template.jinja").read_text(encoding="utf-8").count("{%- mark -%}") == 2
    v_cfg = json.loads((assets_dir / "config.json").read_text(encoding="utf-8"))["vision_config"]
    assert v_cfg["depth"] == 24 and v_cfg["hidden_size"] == 1024 and v_cfg["out_hidden_size"] == 2560


def test_vit_rope_pad_64_to_128_parity():
    g = torch.Generator().manual_seed(314)
    N, H, D = 32, 16, 64
    q_raw = torch.randn((N, H * D), generator=g, dtype=torch.bfloat16)
    k_raw = torch.randn((N, H * D), generator=g, dtype=torch.bfloat16)
    v_raw = torch.randn((N, H * D), generator=g, dtype=torch.bfloat16)
    q_bias = torch.randn((H * D,), generator=g, dtype=torch.bfloat16)
    k_bias = torch.randn((H * D,), generator=g, dtype=torch.bfloat16)
    v_bias = torch.randn((H * D,), generator=g, dtype=torch.bfloat16)
    ang = torch.randn((N, D // 2), generator=g, dtype=torch.float32)
    emb = torch.cat((ang, ang), dim=-1)
    cos = emb.cos()
    sin = emb.sin()

    q_pad = torch.full((N, H, 128), -7.0, dtype=torch.bfloat16)
    k_pad = torch.full((N, H, 128), 5.0, dtype=torch.bfloat16)
    v_pad = torch.full((N, H, 128), 3.0, dtype=torch.bfloat16)
    vit_rope_pad_to_128_bf16(q_raw, q_bias, cos, sin, q_pad, D, True)
    vit_rope_pad_to_128_bf16(k_raw, k_bias, cos, sin, k_pad, D, True)
    vit_rope_pad_to_128_bf16(v_raw, v_bias, cos, sin, v_pad, D, False)

    assert torch.all(q_pad[:, :, D:] == 0)
    assert torch.all(k_pad[:, :, D:] == 0)
    assert torch.all(v_pad[:, :, D:] == 0)

    q_ref, k_ref = _apply_vision_rope(
        (q_raw.float() + q_bias.float()).view(N, H, D),
        (k_raw.float() + k_bias.float()).view(N, H, D),
        cos.unsqueeze(1),
        sin.unsqueeze(1),
    )
    q_ref = q_ref.to(torch.bfloat16)
    k_ref = k_ref.to(torch.bfloat16)
    v_ref = (v_raw.float() + v_bias.float()).to(torch.bfloat16).view(N, H, D)

    scale = 1.0 / math.sqrt(D)
    out_pad = F.scaled_dot_product_attention(
        q_pad.transpose(0, 1).unsqueeze(0).float(),
        k_pad.transpose(0, 1).unsqueeze(0).float(),
        v_pad.transpose(0, 1).unsqueeze(0).float(),
        scale=scale,
    ).squeeze(0).transpose(0, 1)[:, :, :D]
    out_ref = F.scaled_dot_product_attention(
        q_ref.transpose(0, 1).unsqueeze(0).float(),
        k_ref.transpose(0, 1).unsqueeze(0).float(),
        v_ref.transpose(0, 1).unsqueeze(0).float(),
        scale=scale,
    ).squeeze(0).transpose(0, 1)
    assert torch.max(torch.abs(out_pad - out_ref)).item() < 1e-5


def _full_4b_config(tmp_path: Path) -> Bonsai9BConfig:
    vis = Bonsai9BVisionConfig(
        mmproj_path=tmp_path / "mmproj.gguf",
        depth=24,
        hidden_size=1024,
        num_heads=16,
        head_dim=64,
        intermediate_size=4096,
        out_hidden_size=2560,
        patch_size=16,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=2304,
        eps=1e-6,
        image_mean=(0.5, 0.5, 0.5),
        image_std=(0.5, 0.5, 0.5),
    )
    df = Bonsai9BDFlashConfig(
        dflash_path=tmp_path / "dflash.gguf",
        num_layers=6,
        hidden_size=2560,
        intermediate_size=9216,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        block_size=16,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_rank=256,
        selector_top_k=16,
        mask_token_id=248077,
        target_layers=(2, 6, 10, 14, 18, 22, 26, 30),
        sliding_window=4096,
        sliding_window_pattern=(True, True, True, True, True, False),
        rope_theta=10_000_000.0,
        rope_scaling_type="none",
        rope_scaling_factor=1.0,
        rope_original_context=16384,
    )
    return Bonsai9BConfig(
        gguf_path=tmp_path / "trunk.gguf",
        architecture="qwen35",
        name="Qwen3.5-4B",
        hidden=2560,
        intermediate=9216,
        vocabulary=248320,
        num_layers=32,
        full_attention_interval=4,
        num_heads=16,
        num_kv_heads=4,
        head_dim=256,
        rope_dim=64,
        rope_theta=10_000_000.0,
        rotary_sections=(11, 11, 10),
        rms_norm_eps=1e-6,
        context_length=262144,
        ssm_conv_kernel=4,
        ssm_num_k_heads=16,
        ssm_num_v_heads=32,
        ssm_head_dim=128,
        ssm_inner_size=4096,
        hadamard_block_size=512,
        gdn_v_grouped=True,
        eos_token_id=248046,
        bos_token_id=248044,
        vision=vis,
        dflash=df,
        tied_output=True,
    )


def test_bonsai4b_registry_exact_rank_costs_8gb_jetson_planner_and_helios_contract(tmp_path: Path):
    by_alias = resolve("ternary-bonsai-2-4b")
    by_repo = resolve("prism-ml/Ternary-Bonsai-2-4B-gguf")
    assert by_alias.checkpoint == by_repo.checkpoint
    ckpt = by_alias.checkpoint
    assert ckpt.revision == "50ebba61be85e5be07e8083db468ace0fc1bac43"
    assert RECIPE.served_name(ckpt) == "Ternary-Bonsai-2-4B"

    # Byte-exact StateLayout & page_bytes check against Checkpoint.ranks / plain_ranks.
    cfg = _full_4b_config(tmp_path)
    spec_costs = RECIPE.costs(1, RECIPE.parameters.speculation, ckpt)
    plain_costs = RECIPE.costs(1, None, ckpt)
    assert continuation_layout(cfg, dflash=True, rotary_offset=False).row_bytes == spec_costs.state_row_bytes
    assert continuation_layout(cfg, dflash=True, rotary_offset=True).row_bytes == spec_costs.image_state_row_bytes
    assert page_bytes(cfg, dflash=True) == spec_costs.page_bytes
    assert continuation_layout(cfg, dflash=False, rotary_offset=False).row_bytes == plain_costs.state_row_bytes
    assert continuation_layout(cfg, dflash=False, rotary_offset=True).row_bytes == plain_costs.image_state_row_bytes
    assert page_bytes(cfg, dflash=False) == plain_costs.page_bytes

    # 8 GiB Jetson Orin Nano (SM87 integrated DRAM, conservative 7.20 GiB MemAvailable).
    orin_nano_8gb = (
        planning.Gpu(
            index=0,
            name="Orin",
            uuid="GPU-orin-nano-8gb",
            total_bytes=8_040_000_000,
            free_bytes=7_200_000_000,
            capability=(8, 7),
            integrated=True,
        ),
    )

    # C=1 (ga10b default branch): Vision ON + DFlash2 ON
    plan_c1 = planning.fit(RECIPE, ckpt, orin_nano_8gb, parameters=RECIPE.parameters)
    assert plan_c1.fits, f"C=1 must fit cleanly on 8 GiB Orin Nano: {plan_c1}"
    assert plan_c1.headroom_bytes == (128 << 20)
    assert plan_c1.pages >= 1500  # >= 192K context tokens on 8 GiB Orin Nano

    # C=4 (@c4 branch): Vision ON (both image_concurrency=1 and image_concurrency=4) + DFlash2 ON
    params_c4_img1 = replace(RECIPE.parameters, max_concurrency=4)
    plan_c4_img1 = planning.fit(RECIPE, ckpt, orin_nano_8gb, parameters=params_c4_img1)
    assert plan_c4_img1.fits
    assert plan_c4_img1.pages >= 1500

    params_c4_img4 = replace(
        RECIPE.parameters,
        max_concurrency=4,
        vision=VisionParameters(separable_encoder=True, image_concurrency=4),
    )
    plan_c4_img4 = planning.fit(RECIPE, ckpt, orin_nano_8gb, parameters=params_c4_img4)
    assert plan_c4_img4.fits
    assert plan_c4_img4.pages >= 1500

    # Full Helios ModelContract protobuf verification for 4B (Vision + DFlash2).
    cpu = torch.device("cpu")
    slots = request_capacity(4)
    blocks = 64
    pool = ContinuationPool.for_model(cfg, slots + 3, 8, cpu, dflash=True, rotary_offset=True)
    requests = DeviceRequestState.allocate(cpu, vocab_size=cfg.vocabulary, capacity=slots)
    inputs = RotaryBatchInputs.allocate(256, blocks, cpu, capacity=slots)
    admission = AdmissionBuffers.allocate(cpu, vocab_size=cfg.vocabulary, capacity=slots)
    commands = StateCommands.allocate(cpu, capacity=slots)
    completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + 8), device=cpu)
    frame = torch.zeros(1, dtype=torch.int32)
    sequence = torch.zeros(1, dtype=torch.int64)
    vision_inputs = VisionInputs.allocate(cpu)
    vision_prefill = PrefillVisionInputs.allocate(256, cpu)
    vision_state = VisionState(
        inputs,
        vision_prefill,
        requests,
        image_token=IMAGE_TOKEN_ID,
        features=FEATURES,
        hidden=cfg.hidden,
        image_slots=1,
    )
    assert vision_state.arena.shape == (1, FEATURES, 2560)

    buffers = dict(
        inputs.buffers(),
        **commands.buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=requests.pending_token,
        sampling_grammar_mask=requests.grammar_mask,
        frame_index=frame,
        submission_sequence=sequence,
        **completion.buffers(),
        **vision_inputs.buffers(),
        **vision_prefill.buffers(),
    )
    forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
    decode_inputs = tuple(f for f in forward_inputs if f != "prefill_positions")
    row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
    signatures = {
        "prefill256": GraphSignature(
            "prefill", 1, 256, (*forward_inputs, *vision_prefill.buffers()), speculation_enabled=True,
        ),
        "speculative1x8": GraphSignature(
            "speculative", 1, 8, tuple(f for f in decode_inputs if f != "token_ids"), speculation_enabled=True,
        ),
        "resume1": GraphSignature(
            "resume", 1, 1, (*row_inputs, "sampling_grammar_mask"), speculation_enabled=True,
        ),
        "init1": GraphSignature(
            "init", 1, 1, ("request_state_rows", *admission.__dataclass_fields__, "page_tables", *commands.buffers()),
            speculation_enabled=True,
        ),
        "restore1": GraphSignature(
            "restore", 1, 1, ("request_state_rows", *admission.__dataclass_fields__, "page_tables", *commands.buffers()),
            speculation_enabled=True,
        ),
        "snapshot1": GraphSignature(
            "snapshot", 1, 1, (*row_inputs, "page_tables", *commands.buffers()), speculation_enabled=True,
        ),
        "vision2048": GraphSignature(
            "vision", 1, PATCHES, (*vision_inputs.buffers(), "vision_feature_slot"), speculation_enabled=None,
        ),
    }
    contract_dict = bonsai9b_contract.prepare(
        signatures, buffers, pool, vocabulary=cfg.vocabulary, image_slots=1,
    )
    parsed = ParseDict(contract_dict, wire.ModelContract())
    assert parsed.vocabulary == 248320
    assert parsed.frontend.position_dimensions == 3
    assert parsed.vision.features_per_request == 512
    assert parsed.vision.feature_slots == 1
    assert parsed.cache.HasField("codec_layout")


def test_zero_request_session_tune_guard():
    from ignition.preparation.tuning import RecordedPreparationSession

    from hyperflare_jetson_recipes.recipes.ternary_bonsai_9b.bootstrap import (
        _tune_or_finalize_session,
    )

    checkpoint = "50ebba61be85e5be07e8083db468ace0fc1bac43"

    with RecordedPreparationSession(
        device=torch.device("cpu"),
        checkpoint=checkpoint,
        workload_schema="ternary_bonsai_9b",
        numerical_policy="default",
    ) as unguarded:
        with pytest.raises(RuntimeError, match="tuning requires recorded preparation requests"):
            unguarded.tune()

    class _ProbePreparationSession(RecordedPreparationSession):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.events: list[str] = []
            self.tune_calls: list[tuple[bool, object]] = []

        def synchronize(self) -> None:
            self.events.append("synchronize")
            super().synchronize()

        def tune(self, *, progress=None, show_progress=False, console=None):
            self.tune_calls.append((show_progress, console))
            if not self._recorded_requests:
                return super().tune(progress=progress, show_progress=show_progress, console=console)
            self._require_collecting()
            self._tune_status = "ready"
            return {
                "workload_schema": self._workload_schema,
                "autotune_effort": self.autotune_effort,
                "requests": len(self._recorded_requests),
                "selections": [{"name": next(iter(self._recorded_requests))}],
            }

    with _ProbePreparationSession(
        device=torch.device("cpu"),
        checkpoint=checkpoint,
        workload_schema="ternary_bonsai_9b",
        numerical_policy="default",
        autotune_effort="default",
    ) as empty_session:
        empty_session.register_finalizer(lambda: empty_session.events.append("finalizer_0"))
        empty_session.register_finalizer(lambda: empty_session.events.append("finalizer_1"))
        report = _tune_or_finalize_session(
            empty_session,
            autotune_effort="default",
            show_progress=False,
            console=None,
        )
        assert empty_session.tune_calls == []
        assert empty_session.events == ["finalizer_0", "finalizer_1", "synchronize"]
        assert empty_session._tune_status == "ready"
        assert report == {
            "workload_schema": "ternary_bonsai_9b",
            "autotune_effort": "default",
            "requests": 0,
            "selections": [],
        }
        empty_session.freeze()

    sentinel_console = object()
    with _ProbePreparationSession(
        device=torch.device("cpu"),
        checkpoint=checkpoint,
        workload_schema="ternary_bonsai_9b",
        numerical_policy="default",
        autotune_effort="default",
    ) as nonempty_session:
        nonempty_session.register_finalizer(
            lambda: nonempty_session.events.append("fallback_finalizer")
        )
        nonempty_session._recorded_requests["op_0"] = object()
        tuned = _tune_or_finalize_session(
            nonempty_session,
            autotune_effort="default",
            show_progress=True,
            console=sentinel_console,
        )
        assert nonempty_session.tune_calls == [(True, sentinel_console)]
        assert "fallback_finalizer" not in nonempty_session.events
        assert nonempty_session._tune_status == "ready"
        assert tuned["requests"] == 1
