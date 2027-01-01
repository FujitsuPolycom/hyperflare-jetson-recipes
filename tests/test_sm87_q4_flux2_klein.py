# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unmocked CPU tests for SM87 Q4_G128 FLUX.2-klein-4B unified T2I and /v1/images/edits recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from google.protobuf import json_format
from ignition.components.capacity import image_capacity
from ignition.errors import CapacityError
from ignition.parameters import ParameterContext
from ignition.planning import Gpu, plan as plan_memory
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.rebuild_manifest import declared_views
import pytest
from safetensors.torch import save_file
import torch
import torch.nn as nn

from hyperflare_jetson_recipes.components.diffusion_runtime import (
    COMPLETION_RECORD_FIELDS,
    STATUS_ERROR,
    STATUS_FINISHED,
    STATUS_INACTIVE,
    STATUS_RUNNING,
    DiffusionResolutionSpec,
    flow_match_shifted_sigmas,
)
from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Q4Embedding,
    Q4G128Linear,
    enable_fused_rms_norm,
    enable_inplace_vae_silu,
)
from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.recipe import (
    RECIPE as FLUX2_RECIPE,
    Flux2KleinSM87Parameters,
)
from hyperflare_jetson_recipes.tools import pack_diffusion_q4_sm87 as packer_mod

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


def _build_tiny_flux2_snapshot(root: Path) -> None:
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from transformers import Qwen3Config, Qwen3Model

    torch.manual_seed(29)
    qwen_cfg = Qwen3Config(
        vocab_size=32, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )
    te = Qwen3Model(qwen_cfg).to(torch.bfloat16)
    tr = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, out_channels=16, num_layers=1, num_single_layers=1,
        attention_head_dim=32, num_attention_heads=4, joint_attention_dim=256, timestep_guidance_channels=128,
        mlp_ratio=2.0, axes_dims_rope=(8, 8, 8, 8), rope_theta=2000, guidance_embeds=False,
    ).to(torch.bfloat16)
    vae = AutoencoderKLFlux2(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"), block_out_channels=(16, 16), layers_per_block=1,
        latent_channels=4, norm_num_groups=8, patch_size=(2, 2),
    ).to(torch.bfloat16)

    (root / "text_encoder").mkdir(parents=True)
    qwen_cfg.save_pretrained(root / "text_encoder")
    save_file({f"model.{k}": v.contiguous() for k, v in te.state_dict().items()}, str(root / "text_encoder" / "model.safetensors"))
    (root / "transformer").mkdir(parents=True)
    (root / "transformer" / "config.json").write_text(json.dumps(dict(tr.config)), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in tr.state_dict().items()}, str(root / "transformer" / "diffusion_pytorch_model.safetensors"))
    (root / "vae").mkdir(parents=True)
    (root / "vae" / "config.json").write_text(json.dumps(dict(vae.config)), encoding="utf-8")
    save_file({k: v.contiguous() for k, v in vae.state_dict().items()}, str(root / "vae" / "diffusion_pytorch_model.safetensors"))
    _write_minimal_qwen_tokenizer(root / "tokenizer")


# ---------------------------------------------------------------------------
# 1. Offline Importability, CLI Parsing, & 8 GiB Planner Budgets
# ---------------------------------------------------------------------------


def test_flux2_recipe_imports_offline_without_torch_or_diffusers():
    """FLUX.2-klein recipe declaration and offline planning import zero torch/diffusers/transformers."""
    code = (
        "import sys\n"
        "for mod in ('torch', 'diffusers', 'transformers', 'safetensors', 'b12x'):\n"
        "    sys.modules[mod] = None\n"
        "from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.recipe import RECIPE as flux2\n"
        "assert flux2.name == 'flux2_klein_sm87'\n"
        "assert flux2.checkpoints[0].alias == 'flux2-klein-4b-sm87'\n"
        "assert 'torch' not in [k for k, v in sys.modules.items() if v is not None]\n"
        "print('OFFLINE_OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "OFFLINE_OK" in proc.stdout


def test_flux2_cli_parses_enable_edits_no_enable_edits_and_quantization():
    """FLUX2_RECIPE.parameters parses --enable-edits, --no-enable-edits, --quantization, and --steps."""
    init_src = (
        Path(__file__).resolve().parents[1] / "hyperflare_jetson_recipes" / "recipes" / "__init__.py"
    ).read_text(encoding="utf-8")
    assert "flux2_klein_sm87" in init_src
    assert FLUX2_RECIPE.checkpoints[0].alias == "flux2-klein-4b-sm87"

    ctx = ParameterContext(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0])
    parser = argparse.ArgumentParser(add_help=False)
    FLUX2_RECIPE.parameters.add_arguments(parser, ctx)

    ns_no_edits = parser.parse_args(["--no-enable-edits", "--quantization", "bf16", "--steps", "6"])
    res_no_edits = FLUX2_RECIPE.parameters.resolve(ns_no_edits, None, FLUX2_RECIPE.checkpoints[0].alias, ctx)
    assert res_no_edits.enable_edits is False
    assert res_no_edits.quantization == "bf16"
    assert res_no_edits.steps == 6
    assert res_no_edits.to_dict()["enable_edits"] is False

    ns_edits = parser.parse_args(["--enable-edits"])
    res_edits = FLUX2_RECIPE.parameters.resolve(ns_edits, None, FLUX2_RECIPE.checkpoints[0].alias, ctx)
    assert res_edits.enable_edits is True
    assert res_edits.quantization == "q4_g128"
    manifest_keys = {key for key, _scope, _val in res_edits.manifest_parameters(ctx)}
    assert {"quantization", "enable_edits", "diffusion_steps"}.issubset(manifest_keys)


def test_8gb_jetson_orin_nano_flux2_planner_budgets_and_image_slots_delta():
    """FLUX.2-klein Q4_G128 fits 8 GiB Orin Nano and folds exact image_slots * vision_slot_bytes into graph_bytes."""
    nano = (_jetson_orin_nano_8gb(),)
    agx = (_jetson_agx_orin_64gb(),)

    f_q4_unified = plan_memory(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0], nano, parameters=FLUX2_RECIPE.parameters)
    assert f_q4_unified.weights_bytes == 4_045_065_806
    assert f_q4_unified.fixed_bytes < nano[0].free_bytes

    f_q4_t2i_params = Flux2KleinSM87Parameters(quantization="q4_g128", enable_edits=False, max_concurrency=1)
    f_q4_t2i = plan_memory(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0], nano, parameters=f_q4_t2i_params)
    assert f_q4_t2i.weights_bytes == 3_976_214_094
    assert f_q4_unified.weights_bytes - f_q4_t2i.weights_bytes == 68_851_712
    assert f_q4_t2i.fixed_bytes < f_q4_unified.fixed_bytes

    # Exact graph_bytes delta across max_concurrency proves with_image_slots contributes image_slots * vision_slot_bytes.
    ctx = ParameterContext(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0])
    rc_c1 = Flux2KleinSM87Parameters(enable_edits=True, max_concurrency=1).adjust_rank_costs(FLUX2_RECIPE.ranks[1], ctx)
    rc_c4 = Flux2KleinSM87Parameters(enable_edits=True, max_concurrency=4).adjust_rank_costs(FLUX2_RECIPE.ranks[1], ctx)
    expected_slot_delta = (image_capacity(4) - image_capacity(1)) * rc_c1.vision_slot_bytes
    assert expected_slot_delta > 0
    assert rc_c4.graph_bytes - rc_c1.graph_bytes == expected_slot_delta
    assert rc_c1.vision_bytes == 16 << 20

    # In T2I-only mode, vision_slot_bytes is 0 and graph_bytes does not grow with max_concurrency.
    rc_t2i_c1 = Flux2KleinSM87Parameters(enable_edits=False, max_concurrency=1).adjust_rank_costs(FLUX2_RECIPE.ranks[1], ctx)
    rc_t2i_c4 = Flux2KleinSM87Parameters(enable_edits=False, max_concurrency=4).adjust_rank_costs(FLUX2_RECIPE.ranks[1], ctx)
    assert rc_t2i_c1.vision_bytes == 0 and rc_t2i_c4.graph_bytes == rc_t2i_c1.graph_bytes

    f_bf16_params = Flux2KleinSM87Parameters(quantization="bf16", max_concurrency=1)
    with pytest.raises(CapacityError):
        plan_memory(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0], nano, parameters=f_bf16_params)
    f_bf16_agx = plan_memory(FLUX2_RECIPE, FLUX2_RECIPE.checkpoints[0], agx, parameters=f_bf16_params)
    assert f_bf16_agx.weights_bytes == 14_147_358_286


# ---------------------------------------------------------------------------
# 2. Chunked DiT Parity vs Raw Flux2Transformer2DModel, Single-Round BF16
#    Timestep Sensitivity, Hooks Parity, & 2-Block Tiled VAE Encode/Decode
# ---------------------------------------------------------------------------


@_REQUIRES_DIFFUSERS
def test_flux2_chunked_dit_direct_parity_single_round_bf16_and_hooks():
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.bootstrap import _enable_inplace_swiglu_and_chunked_ffn
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.model import (
        Flux2KleinDenoiser,
        build_flux2_latent_ids,
        build_flux2_text_ids,
    )

    torch.manual_seed(53)
    sig_dyn, ts_dyn = flow_match_shifted_sigmas(4, use_dynamic_shifting=True, mu=0.5)
    assert sig_dyn.dtype == torch.float32 and ts_dyn.dtype == torch.float32

    tr = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, out_channels=16, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, timestep_guidance_channels=32,
        mlp_ratio=2.0, axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, guidance_embeds=False,
    ).to(torch.float32).eval()

    # 1. Direct parity against raw unmodified Flux2Transformer2DModel for seq_len > 2048 in BOTH
    #    max_ref_tokens == 0 (--no-enable-edits, chunked unified path) AND max_ref_tokens > 0 (has_ref=0).
    den_t2i = Flux2KleinDenoiser(tr, width=128, height=64, text_seq_len=32, num_steps=4, vae_spatial_compression=1, max_ref_tokens=0)
    den_uni = Flux2KleinDenoiser(tr, width=128, height=64, text_seq_len=32, num_steps=4, vae_spatial_compression=1, max_ref_tokens=32)
    lat = torch.randn(1, 2048, 16, dtype=torch.float32)
    pe = torch.randn(1, 32, 32, dtype=torch.float32)
    txt_ids = build_flux2_text_ids(32).unsqueeze(0)
    img_ids = build_flux2_latent_ids(32, 64).unsqueeze(0)
    t_step1 = den_t2i.schedule.timestep_at(1)
    v_raw = tr(
        hidden_states=lat,
        encoder_hidden_states=pe,
        timestep=t_step1,
        img_ids=img_ids,
        txt_ids=txt_ids,
        return_dict=False,
    )[0]
    v_t2i = den_t2i.predict_velocity(lat, pe, 1)
    poison_ref = torch.full((1, 32, 16), 1e3, dtype=torch.float32)
    v_uni = den_uni.predict_velocity(lat, pe, 1, ref_latents=poison_ref, ref_grid=torch.tensor([4, 8]), has_ref=torch.tensor([0]))
    assert torch.allclose(v_t2i, v_raw, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_uni, v_raw, atol=1e-5, rtol=1e-5)

    # Clamped OOB step_index.
    assert torch.equal(den_uni(lat, pe, -7), den_uni(lat, pe, 0))
    assert torch.equal(den_uni(lat, pe, 55), den_uni(lat, pe, 3))

    # 2. Single-round BF16 timestep sensitivity across non-trivial steps (1, 2, 3):
    #    every step must match (t * 1000.0).to(bf16) AND at least one step must differ from
    #    double-rounded (t.to(bf16) * 1000.0).to(bf16).
    tr_bf16 = Flux2Transformer2DModel.from_config(dict(tr.config)).to(torch.bfloat16).eval()
    tr_bf16.load_state_dict({k: v.to(torch.bfloat16) for k, v in tr.state_dict().items()})
    den_bf16 = Flux2KleinDenoiser(tr_bf16, width=32, height=32, text_seq_len=16, num_steps=4, vae_spatial_compression=1)
    seen_t: list[torch.Tensor] = []
    hook = tr_bf16.time_guidance_embed.register_forward_pre_hook(lambda _m, args: seen_t.append(args[0].detach().clone()))
    try:
        for step in (1, 2, 3):
            den_bf16.predict_velocity(torch.randn(1, 256, 16), torch.randn(1, 16, 32), step)
    finally:
        hook.remove()
    assert len(seen_t) == 3
    any_differs_from_double_round = False
    for idx, step in enumerate((1, 2, 3)):
        t_f32 = den_bf16.schedule.timestep_at(step)
        single_round = (t_f32 * 1000.0).to(torch.bfloat16)
        double_round = (t_f32.to(torch.bfloat16) * 1000.0).to(torch.bfloat16)
        assert seen_t[idx].dtype == torch.bfloat16 and torch.equal(seen_t[idx], single_round)
        if not torch.equal(single_round, double_round):
            any_differs_from_double_round = True
    assert any_differs_from_double_round, "expected at least one step in (1, 2, 3) to distinguish single- vs double-round BF16"

    # 3. Patched vs unpatched forward parity for _enable_inplace_swiglu_and_chunked_ffn (seq_len > 1536) and enable_fused_rms_norm.
    tr_patched = Flux2Transformer2DModel.from_config(dict(tr.config)).to(torch.float32).eval()
    tr_patched.load_state_dict(tr.state_dict())
    _enable_inplace_swiglu_and_chunked_ffn(tr_patched)
    enable_fused_rms_norm(tr_patched)
    ff_ref = tr.transformer_blocks[0].ff
    ff_patched = tr_patched.transformer_blocks[0].ff
    x_long = torch.randn(1, 1600, 32, dtype=torch.float32)
    assert torch.allclose(ff_patched(x_long), ff_ref(x_long), atol=1e-5, rtol=1e-5)
    norm_ref = tr.transformer_blocks[0].attn.norm_q
    norm_patched = tr_patched.transformer_blocks[0].attn.norm_q
    q_in = torch.randn(1, 16, 2, 16, dtype=torch.float32)
    assert torch.allclose(norm_patched(q_in), norm_ref(q_in), atol=1e-5, rtol=1e-5)


@_REQUIRES_DIFFUSERS
def test_flux2_2block_tiled_vae_encode_decode_canvas_selection_and_inplace_silu():
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.model import (
        Flux2KleinDecoder,
        Flux2KleinVisionEncoder,
    )

    torch.manual_seed(67)
    # 2-block AutoencoderKLFlux2 -> vae_spatial_compression=2 (downsampling 1/2 and upsampling 2/1!).
    vae_ref = AutoencoderKLFlux2(
        in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D", "DownEncoderBlock2D"),
        up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(16, 16), layers_per_block=1,
        latent_channels=4, norm_num_groups=8, patch_size=(2, 2),
    ).to(torch.bfloat16).eval()
    vae_inplace = AutoencoderKLFlux2.from_config(dict(vae_ref.config)).to(torch.bfloat16).eval()
    vae_inplace.load_state_dict(vae_ref.state_dict())
    enable_inplace_vae_silu(vae_inplace)
    assert any(isinstance(m, nn.SiLU) and m.inplace for m in vae_inplace.encoder.modules())
    assert any(isinstance(m, nn.SiLU) and m.inplace for m in vae_inplace.decoder.modules())

    # Patched vs unpatched parity on BOTH AutoencoderKLFlux2 encoder and decoder.
    img = torch.randn(1, 3, 24, 48, dtype=torch.bfloat16)
    assert torch.equal(vae_inplace.encoder(img), vae_ref.encoder(img))
    lat_4d = torch.randn(1, 4, 12, 24, dtype=torch.bfloat16)
    assert torch.equal(vae_inplace.decoder(lat_4d), vae_ref.decoder(lat_4d))

    # Tiled vs untiled encode & decode parity at vae_spatial_compression=2 (patch_stride=4).
    canvases = ((32, 32), (48, 24), (24, 48))
    ve_untiled = Flux2KleinVisionEncoder(
        vae_inplace, patch_capacity=16, vae_canvases=canvases, max_ref_tokens=72, vae_spatial_compression=2
    )
    ve_tiled = Flux2KleinVisionEncoder(
        vae_inplace, patch_capacity=16, vae_canvases=canvases, max_ref_tokens=72,
        vae_spatial_compression=2, tile_latent_size=12, tile_latent_overlap=4,
    )
    enc_u = ve_untiled.encode_image_tensor(img)
    enc_t = ve_tiled.encode_image_tensor(img)
    assert enc_u.shape == enc_t.shape == (1, 72, 16)
    assert torch.nn.functional.cosine_similarity(enc_u.float().reshape(1, -1), enc_t.float().reshape(1, -1)).item() > 0.90

    dec_u = Flux2KleinDecoder(vae_inplace, width=48, height=24, vae_spatial_compression=2)
    dec_t = Flux2KleinDecoder(vae_inplace, width=48, height=24, vae_spatial_compression=2, tile_latent_size=12, tile_latent_overlap=4)
    rgb_u = dec_u(enc_u)
    rgb_t = dec_t(enc_u)
    assert rgb_u.shape == rgb_t.shape == (1, 24, 48, 3) and rgb_u.dtype == torch.uint8 and rgb_t.dtype == torch.uint8
    assert (rgb_u.float() - rgb_t.float()).abs().mean().item() < 20.0

    # Invoke ve_tiled.forward(pixels, position_ids, num_patches) on landscape (2x4 patches) and portrait (4x2 patches)
    # inputs to verify canvas_log_aspects selects the exact matching vae_packed_grids entry!
    pixels = torch.randn(16, 1536, dtype=torch.float32) * 0.2
    pos_land = torch.zeros((16, 2), dtype=torch.int64)
    for idx in range(8):
        pos_land[idx, 0] = idx // 4  # rows 0..1 (height=32)
        pos_land[idx, 1] = idx % 4   # cols 0..3 (width=64, aspect 2:1 -> (48, 24) -> grid [6, 12])
    vae_land, grid_land = ve_tiled(pixels, pos_land, torch.tensor([8], dtype=torch.int32))
    assert torch.equal(grid_land, torch.tensor([6, 12], dtype=torch.int32))
    assert torch.isfinite(vae_land).all()

    pos_port = torch.zeros((16, 2), dtype=torch.int64)
    for idx in range(8):
        pos_port[idx, 0] = idx // 2  # rows 0..3 (height=64)
        pos_port[idx, 1] = idx % 2   # cols 0..1 (width=32, aspect 1:2 -> (24, 48) -> grid [12, 6])
    vae_port, grid_port = ve_tiled(pixels, pos_port, torch.tensor([8], dtype=torch.int32))
    assert torch.equal(grid_port, torch.tensor([12, 6], dtype=torch.int32))
    assert torch.isfinite(vae_port).all()


# ---------------------------------------------------------------------------
# 3. Pre-Packer CLI for flux2-klein-4b & Pre-Packed vs Online Forward Parity
# ---------------------------------------------------------------------------


@_REQUIRES_DIFFUSERS
def test_flux2_packer_cli_and_prepacked_vs_online_forward_parity(tmp_path, capsys):
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.bootstrap import load_flux2_klein_components
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.model import (
        Flux2KleinDecoder,
        Flux2KleinDenoiser,
        Flux2KleinTextEncoder,
        Flux2KleinVisionEncoder,
    )

    f_src = tmp_path / "f_src"
    _build_tiny_flux2_snapshot(f_src)
    f_dst = tmp_path / "f_dst"

    assert packer_mod.main([
        "--model", "flux2-klein-4b", "--src", str(f_src), "--dst", str(f_dst),
        "--max-text-layers", "2", "--dry-run",
    ]) == 0
    dry_m = json.loads(capsys.readouterr().out)

    assert packer_mod.main([
        "--model", "flux2-klein-4b", "--src", str(f_src), "--dst", str(f_dst),
        "--max-text-layers", "2",
    ]) == 0
    real_m = json.loads(capsys.readouterr().out)
    assert dry_m["total_output_bytes"] == real_m["total_output_bytes"]
    assert real_m["embed_tokens_quantized"] is True and real_m["vae_encoder_included"] is True

    # Reload pre-packed vs online-quantized and verify bit-exact text-encoder, transformer, and VAE forward parity.
    te_p, tr_p, vae_p = load_flux2_klein_components(
        f_dst, device="cpu", dtype=torch.bfloat16, quantization="q4_g128", include_vae_encoder=True, max_retained_layers=2
    )
    te_o, tr_o, vae_o = load_flux2_klein_components(
        f_src, device="cpu", dtype=torch.bfloat16, quantization="q4_g128", include_vae_encoder=True, max_retained_layers=2
    )
    assert isinstance(te_p.embed_tokens, Q4Embedding)
    assert any(isinstance(m, Q4G128Linear) for m in tr_p.modules())
    assert vae_p.encoder is not None and vae_o.encoder is not None

    ids = torch.tensor([[1, 7, 8, 2] + [0] * 12], dtype=torch.long)
    tlen = torch.tensor([4], dtype=torch.int32)
    pe_p = Flux2KleinTextEncoder(te_p, out_layers=(1, 2), pad_token_id=0)(ids, text_length=tlen)
    pe_o = Flux2KleinTextEncoder(te_o, out_layers=(1, 2), pad_token_id=0)(ids, text_length=tlen)
    assert torch.equal(pe_p, pe_o)

    den_p = Flux2KleinDenoiser(tr_p, width=32, height=32, text_seq_len=16, num_steps=4, vae_spatial_compression=2, max_ref_tokens=0)
    den_o = Flux2KleinDenoiser(tr_o, width=32, height=32, text_seq_len=16, num_steps=4, vae_spatial_compression=2, max_ref_tokens=0)
    lat = torch.randn(1, 64, 16, dtype=torch.float32)
    assert torch.equal(den_p.predict_velocity(lat, pe_p, 1), den_o.predict_velocity(lat, pe_o, 1))

    img = torch.randn(1, 3, 32, 32, dtype=torch.bfloat16)
    ve_p = Flux2KleinVisionEncoder(vae_p, patch_capacity=16, vae_canvases=((32, 32),), max_ref_tokens=64, vae_spatial_compression=2)
    ve_o = Flux2KleinVisionEncoder(vae_o, patch_capacity=16, vae_canvases=((32, 32),), max_ref_tokens=64, vae_spatial_compression=2)
    enc_p = ve_p.encode_image_tensor(img)
    assert torch.equal(enc_p, ve_o.encode_image_tensor(img))
    dec_p = Flux2KleinDecoder(vae_p, width=32, height=32, vae_spatial_compression=2)
    dec_o = Flux2KleinDecoder(vae_o, width=32, height=32, vae_spatial_compression=2)
    assert torch.equal(dec_p(enc_p), dec_o(enc_p))

    # Also test --overwrite --no-quantize-embed-tokens via CLI.
    f_dst_bf16 = tmp_path / "f_dst_bf16"
    assert packer_mod.main([
        "--model", "flux2-klein-4b", "--src", str(f_src), "--dst", str(f_dst_bf16),
        "--max-text-layers", "2", "--mse-grid-steps", "4", "--no-quantize-embed-tokens",
    ]) == 0
    m_no_emb = json.loads(capsys.readouterr().out)
    assert m_no_emb["embed_tokens_quantized"] is False
    te_bf, _, _ = load_flux2_klein_components(
        f_dst_bf16, device="cpu", dtype=torch.bfloat16, quantization="q4_g128", include_vae_encoder=True, max_retained_layers=2
    )
    assert isinstance(te_bf.embed_tokens, nn.Embedding) and not isinstance(te_bf.embed_tokens, Q4Embedding)


# ---------------------------------------------------------------------------
# 4. Positive /v1/images/edits E2E (VISION -> ENCODE -> DENOISE step 0&1 -> DECODE)
#    + Mismatched Vision Generation Error Guard + Protobuf Contract & Weights
# ---------------------------------------------------------------------------


@_REQUIRES_DIFFUSERS
def test_flux2_positive_edits_e2e_multistep_and_vision_generation_guard(tmp_path):
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from transformers import Qwen3Config, Qwen3Model

    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.bootstrap import (
        build_flux2_edit_contract_and_config,
        build_flux2_edit_runtime_graph_modules,
        declare_flux2_klein_weights,
        flux2_klein_identity,
        prepare_flux2_edit_frontend_and_assets,
    )
    from hyperflare_jetson_recipes.recipes.flux2_klein_sm87.model import Flux2KleinTextEncoder

    torch.manual_seed(83)
    qwen_cfg = Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8,
    )
    te = Qwen3Model(qwen_cfg).to(torch.float32).eval()
    tr = Flux2Transformer2DModel(
        patch_size=1, in_channels=16, out_channels=16, num_layers=1, num_single_layers=1,
        attention_head_dim=16, num_attention_heads=2, joint_attention_dim=32, timestep_guidance_channels=32,
        mlp_ratio=2.0, axes_dims_rope=(4, 4, 4, 4), rope_theta=2000, guidance_embeds=False,
    ).to(torch.float32).eval()
    vae = AutoencoderKLFlux2(
        in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), block_out_channels=(16,), layers_per_block=1,
        latent_channels=4, norm_num_groups=8, patch_size=(2, 2),
    ).to(torch.float32).eval()

    enc_stage = Flux2KleinTextEncoder(
        te, out_layers=(1, 2), pad_token_id=0, image_token_id=3, vision_start_token_id=5, vision_end_token_id=6
    )
    specs = (DiffusionResolutionSpec(width=16, height=16, patch_tokens=64),)
    built = build_flux2_edit_runtime_graph_modules(
        encode_stage=enc_stage, transformer=tr, vae=vae, resolutions=specs,
        max_active=2, max_text_tokens=16, default_steps=4, prompt_dtype=torch.float32, device="cpu",
        patch_capacities=(16,), features_per_request=4, vae_canvases=((16, 16),), vae_canvases_small=((16, 16),),
        max_ref_tokens=64, text_buckets=(16, 24), vae_spatial_compression=1,
    )

    tok_dir = tmp_path / "tok"
    _write_minimal_qwen_tokenizer(tok_dir)
    frontend, assets = prepare_flux2_edit_frontend_and_assets(tok_dir, image_token_id=3, video_token_id=4)
    server_cfg = build_flux2_edit_contract_and_config(
        built=built, model_id="black-forest-labs/FLUX.2-klein-4B", served_model_name="FLUX.2-klein-4B",
        input_vocabulary=32, max_active=2, resolutions=specs, max_text_tokens=16, max_ref_tokens=64,
        features_per_request=4, max_images=1, image_token_id=3, default_steps=4, quantization="q4_g128",
        frontend=frontend, assets=assets,
    )
    mc_pb = json_format.ParseDict(server_cfg["model_contract"], pb.ModelContract())
    json_format.ParseDict(server_cfg["frontend"], pb.FrontendSettings())
    assert mc_pb.iteration_bounds.default_steps == mc_pb.iteration_bounds.min_steps == mc_pb.iteration_bounds.max_steps == 4

    # Distinct identities across quantization and enable_edits.
    id_q4_edit = flux2_klein_identity(model_id="m", resolutions=specs, default_steps=4, max_text_tokens=16, quantization="q4_g128", enable_edits=True)
    id_bf16_edit = flux2_klein_identity(model_id="m", resolutions=specs, default_steps=4, max_text_tokens=16, quantization="bf16", enable_edits=True)
    id_q4_t2i = flux2_klein_identity(model_id="m", resolutions=specs, default_steps=4, max_text_tokens=16, quantization="q4_g128", enable_edits=False)
    assert len({id_q4_edit, id_bf16_edit, id_q4_t2i}) == 3

    b = built.buffers
    b.arena.backing.zero_()
    b.live_rows.fill_(0)
    b.row_slot_ids.fill_(-1)
    built.forwards["encode_b1_t16"]()
    assert torch.all(b.arena.backing == 0)
    assert b.completion_records.shape[-1] == COMPLETION_RECORD_FIELDS
    assert torch.all(b.completion_records[0, :, 5] == STATUS_INACTIVE)

    # Vision error paths (slot=-1 and NaN pixels).
    b.vision_inputs.vision_slot.fill_(-1)
    built.forwards["vision_p16"]()
    assert torch.all(b.vision_state.count == 0)

    b.vision_inputs.seed_for_capture(16)
    b.vision_inputs.vision_pixel_values[0, 0] = float("nan")
    b.vision_state.feature_slot.fill_(0)
    built.forwards["vision_p16"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_ERROR
    assert int(b.completion_records[0, 0, 6].item()) == 1
    assert torch.all(b.vision_state.count == 0)

    # Positive VISION stage: upload valid non-zero 4x4 patches (16 patches -> 4 features) for slot=0, generation=7.
    b.vision_inputs.seed_for_capture(16)
    b.vision_inputs.vision_slot.fill_(0)
    b.vision_inputs.vision_generation.fill_(7)
    b.vision_inputs.vision_pixel_values[:16].copy_(torch.randn(16, 1536, dtype=torch.float32) * 0.5)
    b.vision_state.feature_slot.fill_(0)
    built.forwards["vision_p16"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(b.vision_state.generation[0].item()) == 7
    assert int(b.vision_state.count[0].item()) == 4
    assert torch.isfinite(b.vision_state.vae_latents[0]).all()
    assert b.vision_state.vae_latents[0].abs().sum().item() > 0.0

    # Negative _Flux2EditEncodeForward test: mismatched row_generations (99 != vision_state.generation 7) ->
    # must emit STATUS_ERROR with error_code=1 and perform ZERO arena mutation!
    b.arena.backing.zero_()
    b.live_rows.fill_(1)
    b.row_slot_ids[0] = 0
    b.row_generations[0] = 99
    b.request_state_rows[0, 0] = 1
    b.sampling_seed[0] = 42
    b.query_lengths[0] = 10
    # Prompt tokens: [1, 5(<|vision_start|>), 3, 3, 3, 3(<|image_pad|>x4), 6(<|vision_end|>), 10(edit), 9(cat), 2]
    prompt_toks = torch.tensor([1, 5, 3, 3, 3, 3, 6, 10, 9, 2], dtype=torch.int32)
    b.token_ids.zero_()
    b.token_ids[:10] = prompt_toks
    b.vision_token_indices.fill_(-1)
    b.vision_token_indices[2:6] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    b.vision_state.feature_slot.fill_(0)
    built.forwards["encode_b1_t24"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_ERROR
    assert int(b.completion_records[0, 0, 6].item()) == 1
    assert torch.all(b.arena.backing == 0)

    # Positive ENCODE stage with matching generation=7: sets has_ref_image=1, compacts text_length from 10 -> 4
    # (drops <|vision_start|>, 4x <|image_pad|>, <|vision_end|>, retaining [1, 10, 9, 2]).
    b.row_generations[0] = 7
    b.image_width.fill_(16)
    b.image_height.fill_(16)
    b.diffusion_step_count.fill_(4)
    built.forwards["encode_b1_t24"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(b.arena.slot_view(1, "has_ref_image").item()) == 1
    assert int(b.arena.slot_view(1, "text_length").item()) == 4
    assert torch.equal(b.arena.slot_view(1, "ref_latents"), b.vision_state.vae_latents[0])
    assert torch.equal(b.arena.slot_view(1, "ref_grid"), b.vision_state.vae_grid[0])

    # Positive DENOISE step 0 -> step 1 persistence + stored latent reuse + has_ref=1 vs has_ref=0 velocity delta!
    b.diffusion_step_index.fill_(0)
    built.forwards["denoise_b1_p64"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(b.arena.slot_view(1, "step_index").item()) == 1
    lat_step0_edit = b.arena.slot_view(1, "latents").clone()
    assert torch.isfinite(lat_step0_edit).all()

    # Compare step 0 with has_ref_image=0 (same seed, same prompt_embeds) -> velocity & resulting latents MUST differ!
    b.arena.slot_view(1, "has_ref_image").fill_(0)
    b.diffusion_step_index.fill_(0)
    built.forwards["denoise_b1_p64"]()
    lat_step0_no_ref = b.arena.slot_view(1, "latents").clone()
    assert not torch.allclose(lat_step0_edit, lat_step0_no_ref)

    # Restore edit step-0 state and run step 1; then perturb stored latents and verify step 1 reads stored latents!
    b.arena.slot_view(1, "has_ref_image").fill_(1)
    b.arena.slot_view(1, "latents").copy_(lat_step0_edit)
    b.diffusion_step_index.fill_(1)
    built.forwards["denoise_b1_p64"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_RUNNING
    assert int(b.arena.slot_view(1, "step_index").item()) == 2
    lat_step1_a = b.arena.slot_view(1, "latents").clone()
    assert not torch.equal(lat_step1_a, lat_step0_edit)

    b.arena.slot_view(1, "latents").copy_(lat_step0_edit + 0.5)
    b.diffusion_step_index.fill_(1)
    built.forwards["denoise_b1_p64"]()
    lat_step1_b = b.arena.slot_view(1, "latents").clone()
    assert not torch.equal(lat_step1_b, lat_step1_a)

    # Positive DECODE stage -> STATUS_FINISHED + valid uint8 RGB output.
    built.forwards["decode_b1_16x16"]()
    assert int(b.completion_records[0, 0, 5].item()) == STATUS_FINISHED
    rgb_out = b.rgb_outputs["rgb_output_16x16"]
    assert rgb_out.shape == (1, 16, 16, 3) and rgb_out.dtype == torch.uint8

    # Full weight declaration coverage & uniqueness check.
    decl = declare_flux2_klein_weights(enc_stage, tr, vae, include_vae_encoder=True)
    views = list(declared_views(decl))
    view_names = [name for name, _, _, _, _ in views]
    assert len(view_names) == len(set(view_names))
    declared_ptrs = {int(t.data_ptr()) for _, _, t, _, _ in views}
    for mod in (enc_stage, tr, vae):
        for p in mod.parameters():
            assert int(p.data_ptr()) in declared_ptrs
