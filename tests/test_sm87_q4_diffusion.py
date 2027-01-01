# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unmocked CPU and CUDA-guarded tests for SM87 Q4_G128 diffusion primitives, pre-packer, and Z-Image-Turbo."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

from ignition.errors import CapacityError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan as plan_memory
from ignition.preparation.rebuild_manifest import declare_weights, declared_views
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

from hyperflare_jetson_recipes.components import sm87_q4_diffusion as q4_mod
from hyperflare_jetson_recipes.components.diffusion_runtime import (
    COMPLETION_RECORD_FIELDS,
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
    DecodeGraphForward,
    DenoiseGraphForward,
    DiffusionExecutionBuffers,
    DiffusionResolutionSpec,
    DiffusionStateArena,
    EncodeGraphForward,
    diffusion_state_layout,
)
from hyperflare_jetson_recipes.components.sm87_int8tc import unpack_q4_nibbles
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Q4_G128_FORMAT_VERSION,
    Q4Embedding,
    Q4G128Linear,
    assert_sm87_q4_cuda_ready,
    enable_fused_rms_norm,
    enable_inplace_vae_silu,
    feathered_tiled_2d,
    finalize_q4_or_bf16_components,
    is_z_image_transformer_q4_linear,
    move_module_persistent,
    quantize_module_linears_to_q4_g128,
    quantize_per_row_s8_for_q4_g128,
    quantize_tensor_to_q4_0,
    quantize_tensor_to_q4_g128,
    resolve_quantization_and_embed_flag,
    stream_component_weights,
)
from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.recipe import (
    RECIPE as ZIMG_RECIPE,
    ZImageTurboSM87Parameters,
)
from hyperflare_jetson_recipes.tools import pack_diffusion_q4_sm87 as packer_mod
from hyperflare_jetson_recipes.tools.pack_diffusion_q4_sm87 import pack_diffusion_q4_sm87

_HAS_SM80_CUDA = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
_REQUIRES_SM80_CUDA = pytest.mark.skipif(
    not _HAS_SM80_CUDA, reason="Requires SM80+ CUDA GPU to execute SM87 Q4 CUDA kernels"
)

_HAS_DIFFUSERS = True
try:
    import diffusers  # noqa: F401
    import tokenizers  # noqa: F401
    import transformers  # noqa: F401
except ImportError:
    _HAS_DIFFUSERS = False

_REQUIRES_DIFFUSERS = pytest.mark.skipif(
    not _HAS_DIFFUSERS, reason="Requires optional [diffusion] dependencies (diffusers, transformers, tokenizers)"
)


def _jetson_orin_nano_8gb() -> Gpu:
    return Gpu(index=0, name="Orin", uuid="GPU-0", total_bytes=8_192 << 20, free_bytes=7_330 << 20, capability=(8, 7))


def _jetson_agx_orin_64gb() -> Gpu:
    return Gpu(index=0, name="Orin", uuid="GPU-0", total_bytes=64_000 << 20, free_bytes=56_000 << 20, capability=(8, 7))


@dataclass
class _FakeDeviceRegion:
    """Test double matching `ignition.preparation.core_storage.DeviceRegion` attributes."""

    address: int
    nbytes: int
    closed: bool = False


class _FakeCoreStorage:
    def __init__(self) -> None:
        self.persistent_regions: list[_FakeDeviceRegion] = []
        self.numeric_storage = None
        self.allocations: list[tuple[tuple[int, ...], torch.dtype, int]] = []
        self._backed: list[torch.Tensor] = []

    def allocate(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        t = torch.empty(shape, dtype=dtype, device="cpu")
        ptr = int(t.data_ptr())
        self.persistent_regions.append(_FakeDeviceRegion(address=ptr, nbytes=max(1, t.nbytes)))
        self.allocations.append((tuple(shape), dtype, ptr))
        self._backed.append(t)
        return t


def _patch_cpu_persistent_arena(monkeypatch, fake_storage: _FakeCoreStorage) -> None:
    def _cpu_materialize(src, *, device, dtype, core_storage=None, record_numeric=False):
        if (
            src.device == device
            and src.dtype == dtype
            and src.is_contiguous()
            and (core_storage is None or q4_mod._is_in_persistent_arena(src, core_storage))
        ):
            dst = src
        else:
            contig = src.detach().to(dtype=dtype).contiguous()
            if core_storage is not None:
                dst = fake_storage.allocate(tuple(contig.shape), dtype)
                dst.copy_(contig)
            else:
                dst = contig.to(device=device)
        if record_numeric:
            q4_mod.register_numeric_buffers((dst,), core_storage=core_storage, non_floating_only=False)
        return dst

    monkeypatch.setattr(q4_mod, "materialize_persistent_tensor", _cpu_materialize)


def _write_minimal_qwen_tokenizer(tok_dir: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {
        "<|endoftext|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|image_pad|>": 3,
        "<|video_pad|>": 4,
        "<|vision_start|>": 5,
        "<|vision_end|>": 6,
        "hello": 7,
        "world": 8,
        "cat": 9,
        "edit": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tok.pre_tokenizer = Whitespace()
    tok_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_dir / "tokenizer.json"))
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {"0": {"content": "<|endoftext|>"}},
                "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )


def _write_tiny_snapshot(root: Path, *, te_cfg, te_model, tr_model, vae_model) -> None:
    (root / "text_encoder").mkdir(parents=True)
    te_cfg.save_pretrained(root / "text_encoder")
    save_file(
        {f"model.{k}": v.contiguous() for k, v in te_model.state_dict().items()},
        str(root / "text_encoder" / "model.safetensors"),
    )
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(json.dumps(dict(tr_model.config)), encoding="utf-8")
    save_file(
        {k: v.contiguous() for k, v in tr_model.state_dict().items()},
        str(root / "transformer" / "diffusion_pytorch_model.safetensors"),
    )
    (root / "vae").mkdir(parents=True)
    (root / "vae" / "config.json").write_text(json.dumps(dict(vae_model.config)), encoding="utf-8")
    save_file(
        {k: v.contiguous() for k, v in vae_model.state_dict().items()},
        str(root / "vae" / "diffusion_pytorch_model.safetensors"),
    )
    _write_minimal_qwen_tokenizer(root / "tokenizer")


def _build_tiny_z_image_snapshot(root: Path) -> None:
    from diffusers.models.autoencoders import AutoencoderKL
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(21)
    qwen_cfg = Qwen3Config(
        vocab_size=32, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )
    te = Qwen3Model(qwen_cfg).to(torch.bfloat16)
    tr = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,), in_channels=4, dim=128,
        n_layers=1, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=128,
        axes_dims=(8, 12, 12), axes_lens=(64, 32, 32), t_scale=1000.0,
    ).to(torch.bfloat16)
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), block_out_channels=(16,), layers_per_block=1,
        latent_channels=4, norm_num_groups=8, scaling_factor=0.3611, shift_factor=0.1159,
    ).to(torch.bfloat16)
    _write_tiny_snapshot(root, te_cfg=qwen_cfg, te_model=te, tr_model=tr, vae_model=vae)


# ---------------------------------------------------------------------------
# 1. Offline Importability, CLI Options, & 8 GiB Jetson Planner Budgets
# ---------------------------------------------------------------------------


def test_z_image_recipe_imports_offline_without_torch_or_diffusers():
    """Recipe declaration and offline planning import zero torch/diffusers/transformers."""
    code = (
        "import sys\n"
        "for mod in ('torch', 'diffusers', 'transformers', 'safetensors', 'b12x'):\n"
        "    sys.modules[mod] = None\n"
        "from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.recipe import RECIPE as zimg\n"
        "assert zimg.name == 'z_image_turbo_sm87'\n"
        "assert zimg.checkpoints[0].alias == 'z-image-turbo-sm87'\n"
        "assert 'torch' not in [k for k, v in sys.modules.items() if v is not None]\n"
        "print('OFFLINE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OFFLINE_OK" in proc.stdout


def test_z_image_cli_parameters_parse_quantization_and_resolutions():
    """Z-Image-Turbo recipe registers and parses --quantization, --steps, and --resolutions."""
    init_src = (
        Path(__file__).resolve().parents[1] / "hyperflare_jetson_recipes" / "recipes" / "__init__.py"
    ).read_text(encoding="utf-8")
    assert "z_image_turbo_sm87" in init_src
    assert ZIMG_RECIPE.checkpoints[0].alias == "z-image-turbo-sm87"

    ctx = ParameterContext(ZIMG_RECIPE, ZIMG_RECIPE.checkpoints[0])
    parser = argparse.ArgumentParser(add_help=False)
    ZIMG_RECIPE.parameters.add_arguments(parser, ctx)
    ns = parser.parse_args(["--quantization", "bf16", "--steps", "6", "--resolutions", "512x512,768x768"])
    resolved = ZIMG_RECIPE.parameters.resolve(ns, None, ZIMG_RECIPE.checkpoints[0].alias, ctx)
    assert resolved.quantization == "bf16"
    assert resolved.steps == 6
    assert tuple(r.label for r in resolved.resolutions.parsed()) == ("512x512", "768x768")
    assert resolved.to_dict()["quantization"] == "bf16"
    manifest_keys = {key for key, _scope, _val in resolved.manifest_parameters(ctx)}
    assert {"quantization", "diffusion_steps", "resolutions"}.issubset(manifest_keys)


def test_8gb_jetson_orin_nano_z_image_planner_budgets():
    """Q4_G128 Z-Image-Turbo fits 8 GiB Orin Nano while BF16 is rejected on 8 GiB and fits 64 GiB."""
    nano = (_jetson_orin_nano_8gb(),)
    agx = (_jetson_agx_orin_64gb(),)

    z_q4_plan = plan_memory(ZIMG_RECIPE, ZIMG_RECIPE.checkpoints[0], nano, parameters=ZIMG_RECIPE.parameters)
    assert z_q4_plan.weights_bytes == 5_332_379_782
    assert z_q4_plan.fixed_bytes < nano[0].free_bytes

    z_bf16_params = ZImageTurboSM87Parameters(quantization="bf16", max_concurrency=1)
    with pytest.raises(CapacityError):
        plan_memory(ZIMG_RECIPE, ZIMG_RECIPE.checkpoints[0], nano, parameters=z_bf16_params)
    z_bf16_agx = plan_memory(ZIMG_RECIPE, ZIMG_RECIPE.checkpoints[0], agx, parameters=z_bf16_params)
    assert z_bf16_agx.weights_bytes == 32_600_000_000


# ---------------------------------------------------------------------------
# 2. Q4G128Linear, Q4Embedding, & Multi-Resolution DiffusionStateArena
# ---------------------------------------------------------------------------


def test_q4_g128_linear_and_embedding_parity_and_empty_guards():
    torch.manual_seed(11)
    lin = nn.Linear(256, 64, bias=True, dtype=torch.bfloat16)
    q4_lin = Q4G128Linear.from_linear(lin)

    x = torch.randn(2, 5, 256, dtype=torch.bfloat16)
    y = q4_lin(x)
    pre_q8 = quantize_per_row_s8_for_q4_g128(x.reshape(10, 256))
    assert torch.equal(y, q4_lin(x, pre_q8=pre_q8))

    w_unpacked = unpack_q4_nibbles(q4_lin.qs).float().reshape(64, 2, 128) * q4_lin.scales.float().unsqueeze(-1)
    y_float_ref = torch.nn.functional.linear(x.float(), w_unpacked.reshape(64, 256), lin.bias.float())
    cos = torch.nn.functional.cosine_similarity(y.float().reshape(1, -1), y_float_ref.reshape(1, -1)).item()
    assert cos > 0.999

    y_empty = q4_lin(torch.empty((0, 256), dtype=torch.bfloat16))
    assert y_empty.shape == (0, 64) and y_empty.dtype == torch.bfloat16

    bad_w = torch.zeros((16, 128), dtype=torch.float32)
    bad_w[0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        quantize_tensor_to_q4_g128(bad_w)

    emb = nn.Embedding(32, 128, dtype=torch.bfloat16)
    q4_emb = Q4Embedding.from_embedding(emb, device="cpu")
    ids = torch.tensor([[0, 5, -1, 32, 31]], dtype=torch.long)
    out_emb = q4_emb(ids)
    assert out_emb.shape == (1, 5, 128) and out_emb.dtype == torch.bfloat16
    assert torch.all(out_emb[0, 2] == 0) and torch.all(out_emb[0, 3] == 0)
    cos_e = torch.nn.functional.cosine_similarity(
        out_emb[0, [0, 1, 4]].float().reshape(1, -1),
        emb.weight[[0, 5, 31]].float().reshape(1, -1),
    ).item()
    assert cos_e > 0.99

    empty_emb = q4_emb(torch.empty((2, 0), dtype=torch.long))
    assert empty_emb.shape == (2, 0, 128) and empty_emb.dtype == torch.bfloat16


def test_diffusion_state_arena_cpu_multi_resolution_prefix_gather_scatter():
    """CPU gather_region/scatter_region slice trailing prefixes cleanly across distinct patch counts."""
    layout = diffusion_state_layout(prompt_shape=(16, 8), latent_shape=(64, 4), prompt_dtype=torch.bfloat16)
    arena = DiffusionStateArena.allocate_diffusion(layout, slots=3, device="cpu")

    small_lat = torch.arange(1 * 16 * 4, dtype=torch.float32).reshape(1, 16, 4) + 1.0
    mid_lat = torch.arange(1 * 32 * 4, dtype=torch.float32).reshape(1, 32, 4) + 100.0
    active = torch.tensor([1], dtype=torch.int32)
    inactive = torch.tensor([0], dtype=torch.int32)

    # Row 0 (null slot) and inactive writes must never mutate backing storage.
    arena.scatter_region("latents", small_lat, torch.tensor([0], dtype=torch.long), active)
    arena.scatter_region("latents", small_lat, torch.tensor([1], dtype=torch.long), inactive)
    assert torch.all(arena.backing == 0)

    # Write distinct smaller resolutions to rows 1 and 2 and gather exact prefixes back.
    arena.scatter_region("latents", small_lat, torch.tensor([1], dtype=torch.long), active)
    arena.scatter_region("latents", mid_lat, torch.tensor([2], dtype=torch.long), active)

    out_small = torch.empty((1, 16, 4), dtype=torch.float32)
    out_mid = torch.empty((1, 32, 4), dtype=torch.float32)
    arena.gather_region("latents", torch.tensor([1], dtype=torch.long), out_small)
    arena.gather_region("latents", torch.tensor([2], dtype=torch.long), out_mid)
    assert torch.equal(out_small, small_lat)
    assert torch.equal(out_mid, mid_lat)
    assert torch.all(arena.slot_view(1, "latents")[16:] == 0)
    assert torch.all(arena.slot_view(0, "latents") == 0)


# ---------------------------------------------------------------------------
# 3. Persistent Arena (DeviceRegion Bounds, Non-Aliasing Move, Multi-Shard Streaming)
# ---------------------------------------------------------------------------


def test_persistent_arena_device_region_bounds_and_move_module_non_aliasing(monkeypatch):
    """Verify DeviceRegion attribute inspection and multi-param/buffer non-aliasing in move_module_persistent."""
    fake_storage = _FakeCoreStorage()
    t_in = fake_storage.allocate((8, 4), torch.float32)
    t_out = torch.randn((8, 4), dtype=torch.float32)
    assert q4_mod._is_in_persistent_arena(t_in, fake_storage) is True
    assert q4_mod._is_in_persistent_arena(t_out, fake_storage) is False
    # Closed region must be ignored.
    fake_storage.persistent_regions[0].closed = True
    assert q4_mod._is_in_persistent_arena(t_in, fake_storage) is False

    # Move a multi-parameter module (distinct weight & bias shapes + aliased weight + non-float buffer)
    # from CPU into a fresh persistent arena and verify zero parameter corruption via wrapper reuse.
    class _MultiParamModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(16, 8, bias=True)
            self.fc2 = nn.Linear(8, 4, bias=True)
            self.shared = nn.Parameter(self.fc1.weight)
            self.register_buffer("idx_buf", torch.arange(12, dtype=torch.int32))
            self.register_buffer("scale_buf", torch.linspace(0.5, 2.0, 6, dtype=torch.float32))

    torch.manual_seed(17)
    mod = _MultiParamModule()
    expected = {
        "fc1.weight": mod.fc1.weight.detach().clone(),
        "fc1.bias": mod.fc1.bias.detach().clone(),
        "fc2.weight": mod.fc2.weight.detach().clone(),
        "fc2.bias": mod.fc2.bias.detach().clone(),
        "idx_buf": mod.idx_buf.detach().clone(),
        "scale_buf": mod.scale_buf.detach().clone(),
    }

    arena = _FakeCoreStorage()
    _patch_cpu_persistent_arena(monkeypatch, arena)
    move_module_persistent(mod, device="cpu", core_storage=arena)

    assert mod.fc1.weight.shape == (8, 16) and torch.equal(mod.fc1.weight, expected["fc1.weight"])
    assert mod.fc1.bias.shape == (8,) and torch.equal(mod.fc1.bias, expected["fc1.bias"])
    assert mod.fc2.weight.shape == (4, 8) and torch.equal(mod.fc2.weight, expected["fc2.weight"])
    assert mod.fc2.bias.shape == (4,) and torch.equal(mod.fc2.bias, expected["fc2.bias"])
    assert mod.idx_buf.shape == (12,) and torch.equal(mod.idx_buf, expected["idx_buf"])
    assert mod.scale_buf.shape == (6,) and torch.equal(mod.scale_buf, expected["scale_buf"])
    # Distinct tensors have distinct pointers; explicitly aliased `shared` retains fc1.weight's pointer.
    assert int(mod.shared.data_ptr()) == int(mod.fc1.weight.data_ptr())
    distinct_ptrs = {
        int(mod.fc1.weight.data_ptr()),
        int(mod.fc1.bias.data_ptr()),
        int(mod.fc2.weight.data_ptr()),
        int(mod.fc2.bias.data_ptr()),
        int(mod.idx_buf.data_ptr()),
        int(mod.scale_buf.data_ptr()),
    }
    assert len(distinct_ptrs) == 6
    assert len(arena.allocations) == 6

    # Second move_module_persistent is a zero-allocation no-op because every tensor is in an open DeviceRegion.
    move_module_persistent(mod, device="cpu", core_storage=arena)
    assert len(arena.allocations) == 6


def test_stream_q4_component_allocates_biases_once_and_handles_multishard_pairs(tmp_path, monkeypatch):
    """Verify single-allocation biases, cross-shard Q4 pairs, bias-after-weight, and unpaired error."""

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ada_pre = nn.Linear(128, 32, bias=True)      # bias before q4_qs (pre-packed)
            self.ada_online = nn.Linear(128, 32, bias=True)   # bias before weight (online)
            self.ada_after = nn.Linear(128, 32, bias=True)    # weight/q4_qs in shard 1, bias + q4_scales in shard 2
            self.ada_unaligned = nn.Linear(96, 32, bias=True)  # in_features % 128 != 0 -> stays nn.Linear
            self.norm_w = nn.Parameter(torch.ones(32))

    fake_storage = _FakeCoreStorage()
    _patch_cpu_persistent_arena(monkeypatch, fake_storage)

    torch.manual_seed(3)
    ref = _ToyBlock()
    qs_pre, sc_pre = quantize_tensor_to_q4_g128(ref.ada_pre.weight.data)
    qs_after, sc_after = quantize_tensor_to_q4_g128(ref.ada_after.weight.data)
    shard1 = tmp_path / "toy-00001-of-00002.safetensors"
    shard2 = tmp_path / "toy-00002-of-00002.safetensors"
    save_file(
        {
            "ada_pre.bias": ref.ada_pre.bias.data.to(torch.float32),
            "ada_pre.q4_qs": qs_pre,
            "ada_online.bias": ref.ada_online.bias.data.to(torch.float32),
            "ada_online.weight": ref.ada_online.weight.data.to(torch.bfloat16),
            "ada_after.q4_qs": qs_after,
            "ada_unaligned.bias": ref.ada_unaligned.bias.data.to(torch.bfloat16),
        },
        str(shard1),
    )
    save_file(
        {
            "ada_pre.q4_scales": sc_pre,
            "ada_after.q4_scales": sc_after,
            "ada_after.bias": ref.ada_after.bias.data.to(torch.float32),
            "ada_unaligned.weight": ref.ada_unaligned.weight.data.to(torch.bfloat16),
            "norm_w": ref.norm_w.data.to(torch.bfloat16),
        },
        str(shard2),
    )

    with torch.device("meta"):
        loaded = _ToyBlock()
    stream_component_weights(
        loaded,
        [shard1, shard2],
        component_label="toy",
        device=torch.device("cpu"),
        dtype=torch.float32,  # Deliberately FP32 to verify Q4 biases stay BF16.
        quantization="q4_g128",
        is_q4_linear=lambda name: name in ("ada_pre", "ada_online", "ada_after", "ada_unaligned"),
        core_storage=fake_storage,
    )

    assert isinstance(loaded.ada_pre, Q4G128Linear)
    assert isinstance(loaded.ada_online, Q4G128Linear)
    assert isinstance(loaded.ada_after, Q4G128Linear)
    assert isinstance(loaded.ada_unaligned, nn.Linear)
    for mod in (loaded.ada_pre, loaded.ada_online, loaded.ada_after):
        assert mod.bias is not None and mod.bias.dtype == torch.bfloat16
    assert torch.equal(loaded.ada_after.bias, ref.ada_after.bias.data.to(torch.bfloat16))

    # Exactly 5 persistent allocations of shape (32,): 4 biases + norm_w (zero double-allocation leaks).
    bias_sized_allocs = [a for a in fake_storage.allocations if a[0] == (32,)]
    assert len(bias_sized_allocs) == 5

    live_ptrs = {int(t.data_ptr()) for _, t in loaded.named_parameters()} | {int(b.data_ptr()) for _, b in loaded.named_buffers()}
    allocated_ptrs = {ptr for _, _, ptr in fake_storage.allocations}
    assert allocated_ptrs == live_ptrs

    decl = declare_weights({"toy": loaded}, components={"toy": "toy"}, layers=())
    views = list(declared_views(decl))
    weight_ptrs = {int(t.data_ptr()) for _, _, t, _, _ in views}
    view_names = [name for name, _, _, _, _ in views]
    assert len(view_names) == len(set(view_names))
    assert allocated_ptrs == weight_ptrs

    # Unpaired q4_qs without q4_scales raises RuntimeError.
    bad_shard = tmp_path / "unpaired.safetensors"
    save_file({"ada_pre.q4_qs": qs_pre}, str(bad_shard))
    with torch.device("meta"):
        broken = _ToyBlock()
    with pytest.raises(RuntimeError, match="unpaired"):
        stream_component_weights(
            broken,
            [bad_shard],
            component_label="toy",
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            quantization="q4_g128",
            is_q4_linear=lambda name: name == "ada_pre",
        )


def test_q4_manifest_embed_tokens_flag_and_finalize_require_q4_embed(tmp_path, monkeypatch):
    (tmp_path / "q4_manifest.json").write_text(json.dumps({"format": "legacy_q4_0"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported pre-packed Q4 manifest format"):
        resolve_quantization_and_embed_flag(tmp_path, quantization="q4_g128")

    (tmp_path / "q4_manifest.json").write_text(
        json.dumps({"format": Q4_G128_FORMAT_VERSION, "embed_tokens_quantized": False}), encoding="utf-8"
    )
    manifest, embed_flag = resolve_quantization_and_embed_flag(tmp_path, quantization="q4_g128", quantize_embed_tokens=True)
    assert manifest is not None and embed_flag is False

    with pytest.raises(ValueError, match="--quantization q4_g128"):
        resolve_quantization_and_embed_flag(tmp_path, quantization="bf16")

    class _ToyTE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, 128)

    bf16_shard = tmp_path / "bf16_te.safetensors"
    save_file({"embed_tokens.weight": torch.randn(16, 128, dtype=torch.bfloat16)}, str(bf16_shard))
    with torch.device("meta"):
        te = _ToyTE()
    stream_component_weights(
        te, [bf16_shard], component_label="te", device=torch.device("cpu"), dtype=torch.bfloat16,
        quantization="q4_g128", quantize_embed_tokens=False,
    )
    assert isinstance(te.embed_tokens, nn.Embedding) and not isinstance(te.embed_tokens, Q4Embedding)

    qs_e, sc_e = quantize_tensor_to_q4_0(torch.randn(16, 128, dtype=torch.bfloat16))
    q4_shard = tmp_path / "q4_te.safetensors"
    save_file({"embed_tokens.q4_qs": qs_e, "embed_tokens.q4_scales": sc_e}, str(q4_shard))
    with torch.device("meta"):
        te_bad = _ToyTE()
    with pytest.raises(ValueError, match="embed_tokens_quantized is False"):
        stream_component_weights(
            te_bad, [q4_shard], component_label="te", device=torch.device("cpu"), dtype=torch.bfloat16,
            quantization="q4_g128", quantize_embed_tokens=False,
        )

    # finalize_q4_or_bf16_components derives require_q4_embed=False when transformer is already Q4 and embed_tokens is BF16.
    seen_require: list[bool] = []
    monkeypatch.setattr(
        q4_mod,
        "assert_sm87_q4_cuda_ready",
        lambda _dev, *, require_q4_embed=True: seen_require.append(bool(require_q4_embed)),
    )
    tr_q4 = nn.Sequential(Q4G128Linear.from_linear(nn.Linear(128, 16, bias=False)))
    finalize_q4_or_bf16_components(
        te, tr_q4, nn.Identity(), quantization="q4_g128",
        is_dit_q4_linear=lambda _n: False, post_q4_hook=lambda _t, _v: None, device="cpu",
    )
    assert seen_require == [False]


# ---------------------------------------------------------------------------
# 4. Shared Feathered 2-D Tiled VAE (Upsampling 2/1, Downsampling 1/8, Guards)
# ---------------------------------------------------------------------------


def test_feathered_tiled_2d_upsample_downsample_and_validation():
    x = torch.ones((1, 4, 16, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="tile_latent_size"):
        feathered_tiled_2d(x, lambda t: t, tile_latent_size=0, tile_latent_overlap=2, scale_num=1, scale_den=1, out_channels=4)
    with pytest.raises(ValueError, match="tile_latent_overlap"):
        feathered_tiled_2d(x, lambda t: t, tile_latent_size=8, tile_latent_overlap=-1, scale_num=1, scale_den=1, out_channels=4)
    with pytest.raises(ValueError, match="divisible by scale_den"):
        feathered_tiled_2d(
            torch.zeros((1, 3, 18, 16), dtype=torch.float32),
            lambda t: t,
            tile_latent_size=4,
            tile_latent_overlap=1,
            scale_num=1,
            scale_den=8,
            out_channels=4,
        )

    # tile_latent_size=None passes directly to tile_fn without tiling.
    sentinel = torch.randn((1, 4, 8, 8), dtype=torch.float32)
    assert torch.equal(
        feathered_tiled_2d(sentinel, lambda t: t * 3.0, tile_latent_size=None, tile_latent_overlap=2, scale_num=1, scale_den=1, out_channels=4),
        sentinel * 3.0,
    )

    # 1. Upsampling decode path (scale_num=2, scale_den=1): linear ramp in overlap.
    calls = {"n": 0}

    def _tile_id_decoder(tile_in: torch.Tensor) -> torch.Tensor:
        idx = calls["n"]
        calls["n"] += 1
        b, _, th, tw = tile_in.shape
        return torch.full((b, 3, th * 2, tw * 2), float(idx), dtype=torch.float32)

    out_up = feathered_tiled_2d(
        torch.zeros((1, 4, 8, 12), dtype=torch.float32),
        _tile_id_decoder,
        tile_latent_size=8,
        tile_latent_overlap=4,
        scale_num=2,
        scale_den=1,
        out_channels=3,
    )
    assert calls["n"] == 2
    row_up = out_up[0, 0, 0]
    assert torch.allclose(row_up[:8], torch.zeros(8))
    assert torch.allclose(row_up[16:], torch.ones(8))
    expected_ramp_up = torch.arange(1, 9, dtype=torch.float32) / 9.0
    assert torch.allclose(row_up[8:16], expected_ramp_up, atol=1e-5)

    # 2. Downsampling encode path (scale_num=1, scale_den=8): 12 latent cols = 96 input px, 2 tiles of 8 latents, overlap 4.
    enc_calls = {"n": 0}

    def _tile_id_encoder(tile_in: torch.Tensor) -> torch.Tensor:
        idx = enc_calls["n"]
        enc_calls["n"] += 1
        b, _, ih, iw = tile_in.shape
        assert ih % 8 == 0 and iw % 8 == 0
        return torch.full((b, 4, ih // 8, iw // 8), float(idx), dtype=torch.float32)

    out_dn = feathered_tiled_2d(
        torch.zeros((1, 3, 64, 96), dtype=torch.float32),
        _tile_id_encoder,
        tile_latent_size=8,
        tile_latent_overlap=4,
        scale_num=1,
        scale_den=8,
        out_channels=4,
    )
    assert enc_calls["n"] == 2
    assert out_dn.shape == (1, 4, 8, 12)
    row_dn = out_dn[0, 0, 0]
    assert torch.allclose(row_dn[:4], torch.zeros(4))
    assert torch.allclose(row_dn[8:], torch.ones(4))
    expected_ramp_dn = torch.arange(1, 5, dtype=torch.float32) / 5.0
    assert torch.allclose(row_dn[4:8], expected_ramp_dn, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Pre-Packer CLI, Page-Cache Eviction, & Z-Image Pre-Packed vs Online Parity
# ---------------------------------------------------------------------------


@_REQUIRES_DIFFUSERS
def test_packer_cli_page_cache_eviction_and_z_image_forward_roundtrip(tmp_path, monkeypatch, capsys):
    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.bootstrap import load_z_image_turbo_components
    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.model import ZImageTurboDenoiser, ZImageTurboTextEncoder

    z_src = tmp_path / "z_src"
    _build_tiny_z_image_snapshot(z_src)

    # Disjointness guard raises BEFORE rmtree.
    for bad_dst in (z_src, tmp_path, z_src / "nested_dst"):
        with pytest.raises(ValueError, match="must not overlap"):
            pack_diffusion_q4_sm87("z-image-turbo", z_src, bad_dst, overwrite=True)
    assert (z_src / "transformer" / "config.json").is_file()

    # Exercise CLI main() for --dry-run, real pack, --overwrite, and --no-quantize-embed-tokens,
    # and assert drop_file_page_cache is invoked on both source shards and flushed output shards.
    dropped_paths: list[Path] = []
    monkeypatch.setattr(packer_mod, "drop_file_page_cache", lambda p: dropped_paths.append(Path(p)))

    z_dst = tmp_path / "z_dst"
    assert packer_mod.main(["--model", "z-image-turbo", "--src", str(z_src), "--dst", str(z_dst), "--dry-run"]) == 0
    dry_manifest = json.loads(capsys.readouterr().out)

    assert packer_mod.main([
        "--model", "z-image-turbo", "--src", str(z_src), "--dst", str(z_dst),
    ]) == 0
    real_manifest = json.loads(capsys.readouterr().out)
    assert dry_manifest["total_output_bytes"] == real_manifest["total_output_bytes"]
    assert (z_dst / "SHA256SUMS").is_file() and (z_dst / "q4_manifest.json").is_file()
    # Both source shards (text_encoder, transformer, vae) and flushed temp shards were evicted.
    assert any(p.parent == z_src / "transformer" for p in dropped_paths)
    assert any(p.parent == z_dst / "transformer" for p in dropped_paths)

    with pytest.raises(FileExistsError):
        pack_diffusion_q4_sm87("z-image-turbo", z_src, z_dst, overwrite=False)

    # Re-pack via CLI --overwrite --no-quantize-embed-tokens into separate destination and verify manifest.
    z_dst_bf16_emb = tmp_path / "z_dst_bf16_emb"
    assert packer_mod.main([
        "--model", "z-image-turbo", "--src", str(z_src), "--dst", str(z_dst_bf16_emb),
        "--mse-grid-steps", "4", "--no-quantize-embed-tokens",
    ]) == 0
    m_bf16 = json.loads(capsys.readouterr().out)
    assert m_bf16["embed_tokens_quantized"] is False
    assert packer_mod.main([
        "--model", "z-image-turbo", "--src", str(z_src), "--dst", str(z_dst_bf16_emb),
        "--mse-grid-steps", "4", "--overwrite", "--no-quantize-embed-tokens",
    ]) == 0
    capsys.readouterr()

    # Reload Z-Image-Turbo pre-packed vs online-quantized and verify transformer + text-encoder forward parity.
    te_p, tr_p, vae_p = load_z_image_turbo_components(z_dst, device="cpu", dtype=torch.bfloat16, quantization="q4_g128")
    te_o, tr_o, vae_o = load_z_image_turbo_components(z_src, device="cpu", dtype=torch.bfloat16, quantization="q4_g128")
    assert isinstance(te_p.embed_tokens, Q4Embedding)
    assert any(isinstance(m, Q4G128Linear) for m in tr_p.modules())
    assert vae_p.encoder is None and vae_o.encoder is None

    ids = torch.tensor([[1, 7, 8, 2] + [0] * 28], dtype=torch.long)
    tlen = torch.tensor([4], dtype=torch.int32)
    pe_p = ZImageTurboTextEncoder(te_p)(ids, text_length=tlen)
    pe_o = ZImageTurboTextEncoder(te_o)(ids, text_length=tlen)
    assert torch.equal(pe_p, pe_o)

    den_p = ZImageTurboDenoiser(tr_p, width=16, height=16, text_seq_len=32, num_steps=4, vae_spatial_compression=1)
    den_o = ZImageTurboDenoiser(tr_o, width=16, height=16, text_seq_len=32, num_steps=4, vae_spatial_compression=1)
    lat = torch.randn(1, 64, 16, dtype=torch.float32)
    v_p = den_p.predict_velocity(lat, pe_p, 1, text_length=tlen)
    v_o = den_o.predict_velocity(lat, pe_o, 1, text_length=tlen)
    assert torch.equal(v_p, v_o)


# ---------------------------------------------------------------------------
# 6. Z-Image-Turbo Hooks Parity & Full Production CPU E2E Path
# ---------------------------------------------------------------------------


@_REQUIRES_DIFFUSERS
def test_z_image_hooks_shared_qkv_and_tiled_vae_parity():
    from diffusers.models.autoencoders import AutoencoderKL
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.bootstrap import (
        ZImageTurboFastAttnProcessor,
        _enable_inplace_ffn_silu_gating,
    )
    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.model import ZImageTurboDecoder

    torch.manual_seed(41)
    tr_ref = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,), in_channels=4, dim=128,
        n_layers=1, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=128,
        axes_dims=(8, 12, 12), axes_lens=(64, 32, 32), t_scale=1000.0,
    ).to(torch.float32).eval()
    tr_fast = ZImageTransformer2DModel.from_config(dict(tr_ref.config)).to(torch.float32).eval()
    tr_fast.load_state_dict(tr_ref.state_dict())

    # 1. ZImageTurboFastAttnProcessor matches unmodified Diffusers attention + FP32 complex RoPE.
    attn_ref = tr_ref.layers[0].attention
    attn_fast = tr_fast.layers[0].attention
    attn_fast.set_processor(ZImageTurboFastAttnProcessor())
    x = torch.randn(1, 24, 128, dtype=torch.float32)
    freqs_table = tr_ref.rope_embedder.precompute_freqs_cis((8, 12, 12), (64, 32, 32), theta=tr_ref.rope_embedder.theta)
    freqs_cis = torch.cat([freqs_table[0][:24], freqs_table[1][:24], freqs_table[2][:24]], dim=-1).unsqueeze(0)
    mask_2d = torch.ones((1, 24), dtype=torch.bool)
    mask_2d[0, 20:] = False
    assert torch.allclose(attn_fast(x, attention_mask=mask_2d, freqs_cis=freqs_cis), attn_ref(x, attention_mask=mask_2d, freqs_cis=freqs_cis), atol=1e-5, rtol=1e-5)

    # 2. enable_fused_rms_norm patched vs unpatched forward parity on real Diffusers RMSNorm.
    norm_ref = tr_ref.layers[0].attention.norm_q
    norm_fused = tr_fast.layers[0].attention.norm_q
    enable_fused_rms_norm(tr_fast)
    q_in = torch.randn(1, 24, 4, 32, dtype=torch.float32)
    assert torch.allclose(norm_fused(q_in), norm_ref(q_in), atol=1e-5, rtol=1e-5)

    # 3. Shared Q4_G128 QKV & chunked FFN (seq_len=1600 > 1536) bit-exact vs explicit unshared Q4G128Linear.
    tr_q4 = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,), in_channels=4, dim=384,
        n_layers=1, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=128,
        axes_dims=(24, 36, 36), axes_lens=(64, 32, 32), t_scale=1000.0,
    ).to(torch.bfloat16).eval()
    quantize_module_linears_to_q4_g128(tr_q4, predicate=lambda n, _l: is_z_image_transformer_q4_linear(n))
    ffn = tr_q4.layers[0].feed_forward
    assert isinstance(ffn.w1, Q4G128Linear) and isinstance(ffn.w2, Q4G128Linear) and isinstance(ffn.w3, Q4G128Linear)
    x_long = torch.randn(1, 1600, 384, dtype=torch.bfloat16)
    y_unshared_ffn = ffn.w2(torch.nn.functional.silu(ffn.w1(x_long)) * ffn.w3(x_long))
    _enable_inplace_ffn_silu_gating(tr_q4)
    assert torch.equal(ffn(x_long), y_unshared_ffn)

    attn_q4 = tr_q4.layers[0].attention
    assert isinstance(attn_q4.to_q, Q4G128Linear) and isinstance(attn_q4.to_k, Q4G128Linear) and isinstance(attn_q4.to_v, Q4G128Linear)
    x_qkv = torch.randn(1, 16, 384, dtype=torch.bfloat16)
    # Explicit unshared Q4G128Linear attention baseline.
    q_u = attn_q4.norm_q(attn_q4.to_q(x_qkv).unflatten(-1, (attn_q4.heads, -1)))
    k_u = attn_q4.norm_k(attn_q4.to_k(x_qkv).unflatten(-1, (attn_q4.heads, -1)))
    v_u = attn_q4.to_v(x_qkv).unflatten(-1, (attn_q4.heads, -1))
    out_u = torch.nn.functional.scaled_dot_product_attention(
        q_u.transpose(1, 2), k_u.transpose(1, 2), v_u.transpose(1, 2), dropout_p=0.0, is_causal=False
    ).transpose(1, 2).flatten(2, 3)
    y_unshared_attn = attn_q4.to_out[0](out_u)
    attn_q4.set_processor(ZImageTurboFastAttnProcessor())
    assert torch.equal(attn_q4(x_qkv), y_unshared_attn)

    # 4. enable_inplace_vae_silu parity + multi-tile AutoencoderKL decode parity on packed 3-D latents.
    vae_ref = AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"), block_out_channels=(16, 16),
        layers_per_block=1, latent_channels=4, norm_num_groups=8, scaling_factor=0.3611, shift_factor=0.1159,
    ).to(torch.bfloat16).eval()
    vae_inplace = AutoencoderKL.from_config(dict(vae_ref.config)).to(torch.bfloat16).eval()
    vae_inplace.load_state_dict(vae_ref.state_dict())
    enable_inplace_vae_silu(vae_inplace)
    assert any(isinstance(m, nn.SiLU) and m.inplace for m in vae_inplace.decoder.modules())
    lat_4d = torch.randn(1, 4, 12, 16, dtype=torch.bfloat16)
    assert torch.equal(vae_inplace.decoder(lat_4d), vae_ref.decoder(lat_4d))

    dec_untiled = ZImageTurboDecoder(vae_inplace, width=32, height=24, vae_spatial_compression=2)
    dec_tiled = ZImageTurboDecoder(
        vae_inplace, width=32, height=24, vae_spatial_compression=2, tile_latent_size=8, tile_latent_overlap=2
    )
    lat_3d = torch.randn(1, (12 // 2) * (16 // 2), 2 * 2 * 4, dtype=torch.bfloat16)
    rgb_u = dec_untiled(lat_3d)
    rgb_t = dec_tiled(lat_3d)
    assert rgb_u.shape == (1, 24, 32, 3) and rgb_t.shape == (1, 24, 32, 3) and rgb_t.dtype == torch.uint8
    assert (rgb_u.float() - rgb_t.float()).abs().mean().item() < 12.0


@_REQUIRES_DIFFUSERS
def test_z_image_production_cpu_e2e_multi_resolution_and_weight_declaration():
    """Exercise ZImageTurboTextEncoder, 3-D ZImageTurboDenoiser (image_pad_len>0, WxH vs HxW, text_length),
    EncodeGraphForward -> DenoiseGraphForward (step 0 -> step 1) -> DecodeGraphForward, and declare_z_image_turbo_weights.
    """
    from diffusers.models.autoencoders import AutoencoderKL
    from diffusers.models.transformers.transformer_z_image import ZImageTransformer2DModel
    from transformers import Qwen3Config, Qwen3Model

    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.bootstrap import (
        declare_z_image_turbo_weights,
        z_image_identity,
    )
    from hyperflare_jetson_recipes.recipes.z_image_turbo_sm87.model import (
        ZImageTurboDecoder,
        ZImageTurboDenoiser,
        ZImageTurboTextEncoder,
    )

    torch.manual_seed(61)
    qwen_cfg = Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    )
    te = Qwen3Model(qwen_cfg).to(torch.float32).eval()
    enc_stage = ZImageTurboTextEncoder(te)
    assert len(enc_stage.layers) == 2

    # 32x16 and 16x32 @ vae_spatial_compression=2, patch_size=2 -> 8x4 / 4x8 = 32? Use 48x16 vs 16x48 -> 12x4 / 4x12 = 48 patches (image_pad_len=16 > 0!).
    tr = ZImageTransformer2DModel(
        all_patch_size=(2,), all_f_patch_size=(1,), in_channels=4, dim=32,
        n_layers=1, n_refiner_layers=1, n_heads=4, n_kv_heads=4, cap_feat_dim=32,
        axes_dims=(2, 2, 4), axes_lens=(64, 32, 32), t_scale=1000.0,
    ).to(torch.float32).eval()
    vae = AutoencoderKL(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"), block_out_channels=(16, 16),
        layers_per_block=1, latent_channels=4, norm_num_groups=8, scaling_factor=0.3611, shift_factor=0.1159,
    ).to(torch.float32).eval()
    vae.encoder = None
    vae.quant_conv = None

    # Aspect-swapped canvases sharing 48 patches with image_pad_len=16 > 0!
    den = ZImageTurboDenoiser(
        tr, width=48, height=16, text_seq_len=32, resolutions=((48, 16), (16, 48)), num_steps=4, vae_spatial_compression=2
    )
    assert den.ori_image_tokens == 48 and den.image_pad_len == 16
    lat = torch.randn(1, 48, 16, dtype=torch.float32)
    ids_a = torch.tensor([[1, 7, 8, 2] + [9] * 28], dtype=torch.long)
    ids_b = torch.tensor([[1, 7, 8, 2] + [10] * 28], dtype=torch.long)
    pe_a = enc_stage(ids_a, text_length=torch.tensor([4], dtype=torch.int32))
    pe_b = enc_stage(ids_b, text_length=torch.tensor([4], dtype=torch.int32))
    # First 4 token embeddings must be identical despite differing trailing padding tokens.
    assert torch.allclose(pe_a[:, :4], pe_b[:, :4], atol=1e-5)

    # Distinct outputs for 48x16 vs 16x48 RoPE selection, and text_length masking invariance on padded tail.
    v_land = den.predict_velocity(
        lat, pe_a, 1, text_length=torch.tensor([4]), image_width=torch.tensor([48]), image_height=torch.tensor([16])
    )
    v_port = den.predict_velocity(
        lat, pe_a, 1, text_length=torch.tensor([4]), image_width=torch.tensor([16]), image_height=torch.tensor([48])
    )
    assert not torch.allclose(v_land, v_port)
    v_land_b = den.predict_velocity(
        lat, pe_b, 1, text_length=torch.tensor([4]), image_width=torch.tensor([48]), image_height=torch.tensor([16])
    )
    assert torch.allclose(v_land, v_land_b, atol=1e-5)

    # Clamped OOB step_index.
    assert torch.equal(den(lat, pe_a, -5), den(lat, pe_a, 0))
    assert torch.equal(den(lat, pe_a, 99), den(lat, pe_a, 3))

    # Full EncodeGraphForward -> DenoiseGraphForward (step 0 & step 1) -> DecodeGraphForward E2E!
    # Two resolutions with distinct patch counts (48 < 64) also verify CPU multi-resolution prefix slicing.
    specs = (
        DiffusionResolutionSpec(width=48, height=16, patch_tokens=48),
        DiffusionResolutionSpec(width=32, height=32, patch_tokens=64),
    )
    layout = diffusion_state_layout(prompt_shape=(32, 32), latent_shape=(64, 16), prompt_dtype=torch.float32)
    buffers = DiffusionExecutionBuffers.allocate(
        max_active=1, max_text_tokens=32, layout=layout, resolutions=specs, device=torch.device("cpu")
    )
    encode_fwd = EncodeGraphForward(enc_stage, buffers, token_capacity=32, max_text_tokens=32, prompt_dtype=torch.float32)
    denoise_fwd = DenoiseGraphForward(den, buffers, patch_tokens=48, patch_dim=16, prompt_dtype=torch.float32)
    decode_fwd = DecodeGraphForward(
        ZImageTurboDecoder(vae, width=48, height=16, vae_spatial_compression=2),
        buffers,
        resolution=specs[0],
        patch_dim=16,
    )

    # Inactive row isolation.
    buffers.live_rows.fill_(0)
    encode_fwd()
    assert torch.all(buffers.arena.backing == 0)
    assert buffers.completion_records.shape[-1] == COMPLETION_RECORD_FIELDS
    assert torch.all(buffers.completion_records[0, :, 5] == STATUS_INACTIVE)

    # Active E2E: ENCODE -> DENOISE step 0 -> DENOISE step 1 -> DECODE.
    buffers.live_rows.fill_(1)
    buffers.row_slot_ids[0] = 0
    buffers.row_generations[0] = 5
    buffers.request_state_rows[0, 0] = 1
    buffers.sampling_seed[0] = 123
    buffers.query_lengths[0] = 4
    buffers.token_ids[:4] = torch.tensor([1, 7, 8, 2], dtype=torch.int32)
    buffers.image_width.fill_(48)
    buffers.image_height.fill_(16)
    buffers.diffusion_step_count.fill_(4)
    encode_fwd()
    assert int(buffers.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(buffers.arena.slot_view(1, "text_length").item()) == 4

    buffers.diffusion_step_index.fill_(0)
    denoise_fwd()
    assert int(buffers.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(buffers.arena.slot_view(1, "step_index").item()) == 1
    lat_after_step0 = buffers.arena.slot_view(1, "latents")[:48].clone()
    assert torch.isfinite(lat_after_step0).all()

    buffers.diffusion_step_index.fill_(1)
    denoise_fwd()
    assert int(buffers.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(buffers.arena.slot_view(1, "step_index").item()) == 2
    lat_after_step1 = buffers.arena.slot_view(1, "latents")[:48].clone()
    assert not torch.equal(lat_after_step1, lat_after_step0)

    decode_fwd()
    assert int(buffers.completion_records[0, 0, 5].item()) == STATUS_FINISHED
    rgb_out = buffers.rgb_outputs["rgb_output_48x16"]
    assert rgb_out.shape == (1, 16, 48, 3) and rgb_out.dtype == torch.uint8

    # Identity uniqueness & weight declaration coverage.
    assert z_image_identity(model_id="z", resolutions=specs, steps=8, max_text_tokens=32, quantization="q4_g128") != (
        z_image_identity(model_id="z", resolutions=specs, steps=8, max_text_tokens=32, quantization="bf16")
    )
    decl = declare_z_image_turbo_weights(enc_stage, tr, vae)
    views = list(declared_views(decl))
    view_names = [name for name, _, _, _, _ in views]
    assert len(view_names) == len(set(view_names))
    declared_ptrs = {int(t.data_ptr()) for _, _, t, _, _ in views}
    for mod in (enc_stage, tr, vae):
        for p in mod.parameters():
            assert int(p.data_ptr()) in declared_ptrs


# ---------------------------------------------------------------------------
# 7. CUDA-Guarded SM80+ Kernel Parity, Fail-Closed Capability, & CUDAGraph
# ---------------------------------------------------------------------------


def test_assert_sm87_q4_cuda_ready_fails_closed_on_sub_sm80(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (7, 5))
    with pytest.raises(RuntimeError, match="SM80\\+"):
        assert_sm87_q4_cuda_ready("cuda:0")


@_REQUIRES_SM80_CUDA
def test_cuda_q4_g128_linear_and_embedding_parity_and_cudagraph():
    assert_sm87_q4_cuda_ready("cuda:0", require_q4_embed=True)
    torch.manual_seed(77)
    for use_bias in (True, False):
        lin = nn.Linear(256, 64, bias=use_bias, dtype=torch.bfloat16)
        q4_cpu = Q4G128Linear.from_linear(lin, device="cpu")
        q4_gpu = Q4G128Linear.from_linear(lin, device="cuda:0")
        for m in (1, 19, 32):
            x_cpu = torch.randn(m, 256, dtype=torch.bfloat16)
            y_cpu = q4_cpu(x_cpu)
            y_gpu = q4_gpu(x_cpu.to("cuda:0")).cpu()
            assert torch.allclose(y_gpu.float(), y_cpu.float(), atol=2e-2, rtol=1e-2)

    emb = nn.Embedding(64, 128, dtype=torch.bfloat16)
    e_cpu = Q4Embedding.from_embedding(emb, device="cpu")
    e_gpu = Q4Embedding.from_embedding(emb, device="cuda:0")
    ids = torch.tensor([[0, 7, -1, 64, 15, 63]], dtype=torch.long)
    out_gpu = e_gpu(ids.to("cuda:0")).cpu()
    assert torch.equal(out_gpu, e_cpu(ids))
    assert torch.all(out_gpu[0, 2] == 0) and torch.all(out_gpu[0, 3] == 0)

    # CUDAGraph capture & mutated-input replay.
    lin = nn.Linear(256, 64, bias=True, dtype=torch.bfloat16)
    q4_gpu = Q4G128Linear.from_linear(lin, device="cuda:0")
    x_buf = torch.randn(32, 256, dtype=torch.bfloat16, device="cuda:0")
    out_buf = torch.empty((32, 64), dtype=torch.bfloat16, device="cuda:0")
    out_buf.copy_(q4_gpu(x_buf))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf.copy_(q4_gpu(x_buf))
    x_new = torch.randn(32, 256, dtype=torch.bfloat16, device="cuda:0")
    x_buf.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, q4_gpu(x_new))
