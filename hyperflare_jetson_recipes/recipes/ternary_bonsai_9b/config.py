# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Configuration parsed from Ternary Bonsai 2 9B PQ2_0, mmproj Q8_0, and DFlash2 Q8_0 GGUFs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import torch

from hyperflare_jetson_recipes.gguf_reader import GGUFReader

PAGE_TOKENS = 128
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
DEFAULT_MROPE_SECTIONS = (11, 11, 10)


def rotary_axes(sections: tuple[int, int, int], pairs: int) -> torch.Tensor:
    """Axis index for each rotary frequency pair of a three-axis interleaved M-RoPE checkpoint."""
    if len(sections) != 3 or sum(sections) != pairs:
        raise ValueError(f"M-RoPE sections {sections} must be 3 positive integers summing to {pairs}")
    axes = torch.zeros(pairs, dtype=torch.int64)
    for axis, size in enumerate(sections):
        axes[axis : size * 3 : 3] = axis
    return axes


def dflash_yarn_inv_freq_and_mscale(
    *,
    head_dim: int,
    theta: float,
    scaling_type: str,
    scaling_factor: float,
    original_context: int,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Compute exact llama.cpp YaRN inverse frequencies and attention mscale for DFlash2."""
    half = head_dim // 2
    j = torch.arange(half, dtype=torch.float32, device=device)
    inv_ext = 1.0 / (theta ** (2.0 * j / head_dim))
    if scaling_type != "yarn" or scaling_factor <= 1.0:
        return inv_ext, 1.0

    def corr_dim(n_rot: float) -> float:
        return head_dim * math.log(original_context / (n_rot * 2.0 * math.pi)) / (2.0 * math.log(theta))

    low = max(0, math.floor(corr_dim(32.0)))
    high = min(head_dim - 1, math.ceil(corr_dim(1.0)))
    ramp = 1.0 - torch.clamp((j - low) / max(0.001, float(high - low)), 0.0, 1.0)
    inv_int = inv_ext / float(scaling_factor)
    inv_freq = inv_int * (1.0 - ramp) + inv_ext * ramp
    mscale = 1.0 + 0.1 * math.log(float(scaling_factor))
    return inv_freq, float(mscale)


@dataclass(frozen=True)
class Bonsai9BVisionConfig:
    mmproj_path: Path
    depth: int
    hidden_size: int
    num_heads: int
    head_dim: int
    intermediate_size: int
    out_hidden_size: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    num_position_embeddings: int
    eps: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID

    @classmethod
    def load(cls, path: Path) -> Bonsai9BVisionConfig:
        with GGUFReader(path) as r:
            m = r.metadata
            depth = int(m["clip.vision.block_count"])
            hidden = int(m["clip.vision.embedding_length"])
            heads = int(m["clip.vision.attention.head_count"])
            intermediate = int(m["clip.vision.feed_forward_length"])
            out_hidden = int(m["clip.vision.projection_dim"])
            patch = int(m["clip.vision.patch_size"])
            merge = int(m["clip.vision.spatial_merge_size"])
            eps = float(m.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
            pos_info = r.tensors["v.position_embd.weight"]
            num_pos = int(pos_info.shape[0])
            mean = tuple(float(x) for x in m.get("clip.vision.image_mean", (0.5, 0.5, 0.5)))
            std = tuple(float(x) for x in m.get("clip.vision.image_std", (0.5, 0.5, 0.5)))
        if hidden % heads != 0:
            raise ValueError(f"Vision hidden {hidden} not divisible by heads {heads}")
        return cls(
            mmproj_path=path,
            depth=depth,
            hidden_size=hidden,
            num_heads=heads,
            head_dim=hidden // heads,
            intermediate_size=intermediate,
            out_hidden_size=out_hidden,
            patch_size=patch,
            temporal_patch_size=2,
            spatial_merge_size=merge,
            num_position_embeddings=num_pos,
            eps=eps,
            image_mean=mean,
            image_std=std,
        )


@dataclass(frozen=True)
class Bonsai9BDFlashConfig:
    dflash_path: Path
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    block_size: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    mask_token_id: int
    target_layers: tuple[int, ...]
    sliding_window: int
    sliding_window_pattern: tuple[bool, ...]
    rope_theta: float
    rope_scaling_type: str
    rope_scaling_factor: float
    rope_original_context: int

    @classmethod
    def load(cls, path: Path) -> Bonsai9BDFlashConfig:
        with GGUFReader(path) as r:
            m = r.metadata
            num_layers = int(m["dflash.block_count"])
            pattern = tuple(bool(x) for x in m.get("dflash.attention.sliding_window_pattern", [True] * num_layers))
            if len(pattern) != num_layers:
                raise ValueError(f"DFlash2 sliding_window_pattern len {len(pattern)} != num_layers {num_layers}")
            return cls(
                dflash_path=path,
                num_layers=num_layers,
                hidden_size=int(m["dflash.embedding_length"]),
                intermediate_size=int(m["dflash.feed_forward_length"]),
                num_heads=int(m["dflash.attention.head_count"]),
                num_kv_heads=int(m["dflash.attention.head_count_kv"]),
                head_dim=int(m["dflash.attention.key_length"]),
                rms_norm_eps=float(m["dflash.attention.layer_norm_rms_epsilon"]),
                block_size=int(m["dflash.block_size"]),
                conv_kernel_size=int(m["dflash.conv_kernel_size"]),
                conv_group_size=int(m["dflash.conv_group_size"]),
                selector_rank=int(m["dflash.selector_rank"]),
                selector_top_k=int(m["dflash.selector_top_k"]),
                mask_token_id=int(m.get("tokenizer.ggml.mask_token_id", 248077)),
                target_layers=tuple(int(x) for x in m["dflash.target_layers"]),
                sliding_window=int(m.get("dflash.attention.sliding_window", 4096)),
                sliding_window_pattern=pattern,
                rope_theta=float(m.get("dflash.rope.freq_base", 10_000_000.0)),
                rope_scaling_type=str(m.get("dflash.rope.scaling.type", "none")),
                rope_scaling_factor=float(m.get("dflash.rope.scaling.factor", 1.0)),
                rope_original_context=int(m.get("dflash.rope.scaling.original_context_length", 16384)),
            )


def _discover_ggufs(
    snapshot: str | Path,
    *,
    prefer_quant: str | None = None,
) -> tuple[Path, Path | None, Path | None]:
    p = Path(snapshot).resolve()
    if p.is_file():
        directory = p.parent
        trunk = p
    elif p.is_dir():
        directory = p
        all_ggufs = sorted(directory.glob("*.gguf"))
        trunks = [
            f
            for f in all_ggufs
            if "mmproj" not in f.name.lower()
            and "dflash" not in f.name.lower()
            and "mtp" not in f.name.lower()
        ]
        if not trunks:
            raise FileNotFoundError(f"No trunk .gguf file found in {directory}")
        if prefer_quant not in (None, "ptq1", "pq2"):
            raise ValueError(f"Unsupported prefer_quant: {prefer_quant!r}; expected None, 'ptq1', or 'pq2'")
        ptq1 = [f for f in trunks if "ptq1" in f.name.lower()]
        pq2 = [f for f in trunks if "pq2" in f.name.lower()]
        want_ptq1 = prefer_quant == "ptq1" or (
            prefer_quant is None and any("4b" in f.name.lower() for f in ptq1)
        )
        if want_ptq1:
            trunk = ptq1[0] if ptq1 else (pq2[0] if pq2 else trunks[0])
        else:
            trunk = pq2[0] if pq2 else (ptq1[0] if ptq1 else trunks[0])
    else:
        raise FileNotFoundError(f"Snapshot path not found: {p}")

    mmproj_candidates = sorted(f for f in directory.glob("*.gguf") if "mmproj" in f.name.lower())
    dflash_candidates = sorted(f for f in directory.glob("*.gguf") if "dflash" in f.name.lower())
    return (
        trunk,
        mmproj_candidates[0] if mmproj_candidates else None,
        dflash_candidates[0] if dflash_candidates else None,
    )


@dataclass(frozen=True)
class Bonsai9BConfig:
    gguf_path: Path
    architecture: str
    name: str
    hidden: int
    intermediate: int
    vocabulary: int
    num_layers: int
    full_attention_interval: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    rotary_sections: tuple[int, int, int]
    rms_norm_eps: float
    context_length: int
    ssm_conv_kernel: int
    ssm_num_k_heads: int
    ssm_num_v_heads: int
    ssm_head_dim: int
    ssm_inner_size: int
    hadamard_block_size: int
    gdn_v_grouped: bool
    eos_token_id: int
    bos_token_id: int
    vision: Bonsai9BVisionConfig | None = None
    dflash: Bonsai9BDFlashConfig | None = None
    tied_output: bool = False

    @property
    def layers(self) -> tuple[str, ...]:
        return tuple(
            "full_attention" if ((i + 1) % self.full_attention_interval == 0) else "linear_attention"
            for i in range(self.num_layers)
        )

    @property
    def gdn_conv_channels(self) -> int:
        return 2 * self.ssm_num_k_heads * self.ssm_head_dim + self.ssm_num_v_heads * self.ssm_head_dim

    @classmethod
    def load(
        cls,
        snapshot: str | Path,
        *,
        vision: bool = False,
        dflash: bool = False,
        mmproj_path: str | Path | None = None,
        dflash_path: str | Path | None = None,
        prefer_quant: str | None = None,
    ) -> Bonsai9BConfig:
        trunk, discovered_mmproj, discovered_dflash = _discover_ggufs(snapshot, prefer_quant=prefer_quant)
        mmproj = Path(mmproj_path).resolve() if mmproj_path is not None else discovered_mmproj
        df = Path(dflash_path).resolve() if dflash_path is not None else discovered_dflash

        with GGUFReader(trunk) as r:
            m = r.metadata
            arch = str(m["general.architecture"])
            if arch != "qwen35":
                raise ValueError(f"Expected qwen35 trunk GGUF, got {arch!r}")
            raw_sections = m.get("qwen35.rope.dimension_sections", list(DEFAULT_MROPE_SECTIONS))
            sections = (int(raw_sections[0]), int(raw_sections[1]), int(raw_sections[2]))
            num_layers = int(m["qwen35.block_count"])
            hidden = int(m["qwen35.embedding_length"])
            vocab = len(m["tokenizer.ggml.tokens"])
            hadamard_block_size = int(m.get("prism.hadamard.block_size", 4096))
            if hadamard_block_size not in (512, 1024, 4096):
                raise ValueError(f"Unsupported Prism Hadamard block size: {hadamard_block_size}")
            if hidden % hadamard_block_size != 0:
                raise ValueError(f"Trunk hidden {hidden} not divisible by hadamard_block_size {hadamard_block_size}")
            tied_output = bool(m.get("prism.hadamard.tied_output", "output.weight" not in r.tensors))

            vision_cfg = None
            if vision:
                if mmproj is None or not mmproj.is_file():
                    raise FileNotFoundError(f"Vision requested, but no *mmproj*.gguf found alongside {trunk}")
                vision_cfg = Bonsai9BVisionConfig.load(mmproj)
                if vision_cfg.out_hidden_size != hidden:
                    raise ValueError(f"Vision out_hidden_size {vision_cfg.out_hidden_size} != trunk hidden {hidden}")

            dflash_cfg = None
            if dflash:
                if df is None or not df.is_file():
                    raise FileNotFoundError(f"DFlash2 requested, but no *DFlash2*.gguf found alongside {trunk}")
                dflash_cfg = Bonsai9BDFlashConfig.load(df)
                if dflash_cfg.hidden_size != hidden:
                    raise ValueError(f"DFlash2 hidden {dflash_cfg.hidden_size} != trunk hidden {hidden}")
                if any(not 0 <= idx < num_layers for idx in dflash_cfg.target_layers):
                    raise ValueError(f"DFlash2 target_layers {dflash_cfg.target_layers} out of range [0, {num_layers})")

            return cls(
                gguf_path=trunk,
                architecture=arch,
                name=str(m.get("general.name", trunk.stem)),
                hidden=hidden,
                intermediate=int(m["qwen35.feed_forward_length"]),
                vocabulary=vocab,
                num_layers=num_layers,
                full_attention_interval=int(m["qwen35.full_attention_interval"]),
                num_heads=int(m["qwen35.attention.head_count"]),
                num_kv_heads=int(m["qwen35.attention.head_count_kv"]),
                head_dim=int(m["qwen35.attention.key_length"]),
                rope_dim=int(m["qwen35.rope.dimension_count"]),
                rope_theta=float(m["qwen35.rope.freq_base"]),
                rotary_sections=sections,
                rms_norm_eps=float(m["qwen35.attention.layer_norm_rms_epsilon"]),
                context_length=int(m["qwen35.context_length"]),
                ssm_conv_kernel=int(m["qwen35.ssm.conv_kernel"]),
                ssm_num_k_heads=int(m["qwen35.ssm.group_count"]),
                ssm_num_v_heads=int(m["qwen35.ssm.time_step_rank"]),
                ssm_head_dim=int(m["qwen35.ssm.state_size"]),
                ssm_inner_size=int(m["qwen35.ssm.inner_size"]),
                hadamard_block_size=hadamard_block_size,
                gdn_v_grouped=bool(m.get("prism.hadamard.gdn_v_grouped", False)),
                eos_token_id=int(m.get("tokenizer.ggml.eos_token_id", 248046)),
                bos_token_id=int(m.get("tokenizer.ggml.bos_token_id", 248044)),
                vision=vision_cfg,
                dflash=dflash_cfg,
                tied_output=tied_output,
            )
