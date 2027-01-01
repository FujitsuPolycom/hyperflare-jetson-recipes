#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline CPU shard-by-shard SM87 Q4_G128 pre-packer for diffusion models.

Reuses `components/sm87_q4_diffusion.py` quantizers, predicates, and page-cache
eviction with a declarative model-spec table and strict `--src`/`--dst`
disjointness checks before `--overwrite` directory removal.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from hyperflare_jetson_recipes.components.sm87_q4_diffusion import (
    Q4_0_FORMAT_VERSION,
    Q4_0_GROUP_SIZE,
    Q4_G128_FORMAT_VERSION,
    Q4_G128_GROUP_SIZE,
    discover_component_shards,
    drop_file_page_cache,
    is_dropped_qwen3_key,
    is_flux2_transformer_q4_linear,
    is_qwen3_text_encoder_q4_linear,
    is_z_image_transformer_q4_linear,
    q4_0_tensor_bytes,
    q4_g128_tensor_bytes,
    quantize_tensor_to_q4_0,
    quantize_tensor_to_q4_g128,
)

_COPY_SUBDIRS = ("tokenizer", "scheduler")
_COPY_ROOT_FILES = ("model_index.json", "LICENSE", "LICENSE.md", "README.md")

_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
_SAFETENSORS_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64", "F8_E4M3", "F8_E5M2"})


@dataclass(frozen=True)
class ModelPackSpec:
    """Declarative pre-packing profile for one SM87 Q4_G128 diffusion model."""

    name: str
    source_repository: str
    is_dit_q4_linear: Callable[[str], bool]
    default_max_text_layers: int | None  # None -> num_hidden_layers - 1 from text_encoder/config.json.
    default_include_vae_encoder: bool


MODEL_SPECS: dict[str, ModelPackSpec] = {
    "z-image-turbo": ModelPackSpec(
        name="z-image-turbo",
        source_repository="Tongyi-MAI/Z-Image-Turbo",
        is_dit_q4_linear=is_z_image_transformer_q4_linear,
        default_max_text_layers=None,
        default_include_vae_encoder=False,
    ),
    "flux2-klein-4b": ModelPackSpec(
        name="flux2-klein-4b",
        source_repository="black-forest-labs/FLUX.2-klein-4B",
        is_dit_q4_linear=is_flux2_transformer_q4_linear,
        default_max_text_layers=27,
        default_include_vae_encoder=True,
    ),
}


@dataclass
class ComponentStats:
    quantized_tensors: int = 0
    kept_tensors: int = 0
    dropped_tensors: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    shards_written: int = 0


class _ShardedSafetensorsWriter:
    """Accumulates packed tensors up to `max_shard_bytes` and writes numbered shards."""

    def __init__(self, dst_dir: Path, *, stem: str, max_shard_bytes: int) -> None:
        self.dst_dir = dst_dir
        self.stem = stem
        self.max_shard_bytes = max(1 << 20, int(max_shard_bytes))
        self._buf: dict[str, torch.Tensor] = {}
        self._buf_bytes = 0
        self._temp_files: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        t = tensor.detach().to("cpu").contiguous()
        nbytes = int(t.numel() * t.element_size())
        if self._buf and self._buf_bytes + nbytes > self.max_shard_bytes:
            self._flush()
        self._buf[name] = t
        self._buf_bytes += nbytes
        self.total_bytes += nbytes

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._temp_files) + 1
        tmp_path = self.dst_dir / f".{self.stem}.tmp-{idx:05d}.safetensors"
        keys = list(self._buf.keys())
        save_file(self._buf, str(tmp_path))
        drop_file_page_cache(tmp_path)
        self._temp_files.append((tmp_path, keys))
        self._buf.clear()
        self._buf_bytes = 0

    def finalize(self) -> int:
        self._flush()
        n_shards = len(self._temp_files)
        if n_shards == 0:
            raise RuntimeError(f"no tensors written for {self.dst_dir}")
        if n_shards == 1:
            self._temp_files[0][0].replace(self.dst_dir / f"{self.stem}.safetensors")
            return 1
        weight_map: dict[str, str] = {}
        for idx, (tmp_path, keys) in enumerate(self._temp_files, start=1):
            shard_name = f"{self.stem}-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_path.replace(self.dst_dir / shard_name)
            for key in keys:
                weight_map[key] = shard_name
        index_payload = {
            "metadata": {"total_size": self.total_bytes, "format": Q4_G128_FORMAT_VERSION},
            "weight_map": weight_map,
        }
        (self.dst_dir / f"{self.stem}.safetensors.index.json").write_text(
            json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return n_shards


def _pack_component(
    src_dir: Path,
    dst_dir: Path,
    *,
    stem: str,
    index_names: tuple[str, ...],
    is_linear_q4: Callable[[str], bool] | None,
    mse_grid_steps: int,
    max_shard_bytes: int,
    dry_run: bool,
    strip_prefix: str = "",
    is_dropped: Callable[[str], bool] | None = None,
    quantize_embed_tokens: bool = False,
    copy_optional_files: tuple[str, ...] = (),
) -> ComponentStats:
    stats = ComponentStats()
    writer: _ShardedSafetensorsWriter | None = None
    if not dry_run:
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "config.json", dst_dir / "config.json")
        for opt_name in copy_optional_files:
            opt_path = src_dir / opt_name
            if opt_path.is_file():
                shutil.copy2(opt_path, dst_dir / opt_name)
        writer = _ShardedSafetensorsWriter(dst_dir, stem=stem, max_shard_bytes=max_shard_bytes)

    for shard_path in discover_component_shards(src_dir, index_names=index_names):
        with safe_open(str(shard_path), framework="pt", device="cpu") as reader:
            for key in reader.keys():
                norm_key = key.removeprefix(strip_prefix) if strip_prefix else key
                if is_dropped is not None and is_dropped(norm_key):
                    stats.dropped_tensors += 1
                    continue
                module_path, _, attr_name = norm_key.rpartition(".")
                is_embed = attr_name == "weight" and quantize_embed_tokens and module_path == "embed_tokens"
                is_lin = attr_name == "weight" and is_linear_q4 is not None and is_linear_q4(module_path)

                if dry_run:
                    t_slice = reader.get_slice(key)
                    shape = tuple(int(d) for d in t_slice.get_shape())
                    numel = math.prod(shape) if shape else 1
                    dtype_str = str(t_slice.get_dtype())
                    in_bpe = _SAFETENSORS_DTYPE_BYTES.get(dtype_str, 2)
                    stats.input_bytes += numel * in_bpe
                    if is_embed and len(shape) == 2 and shape[1] % Q4_0_GROUP_SIZE == 0:
                        stats.quantized_tensors += 1
                        stats.output_bytes += q4_0_tensor_bytes(shape[0], shape[1])
                    elif is_lin and len(shape) == 2 and shape[1] % Q4_G128_GROUP_SIZE == 0:
                        stats.quantized_tensors += 1
                        stats.output_bytes += q4_g128_tensor_bytes(shape[0], shape[1])
                    else:
                        out_bpe = 2 if dtype_str in _SAFETENSORS_FLOAT_DTYPES else in_bpe
                        stats.kept_tensors += 1
                        stats.output_bytes += numel * out_bpe
                    continue

                tensor = reader.get_tensor(key)
                stats.input_bytes += int(tensor.numel() * tensor.element_size())
                assert writer is not None
                if is_embed and tensor.ndim == 2 and tensor.shape[1] % Q4_0_GROUP_SIZE == 0:
                    qs, scales = quantize_tensor_to_q4_0(tensor)
                elif is_lin and tensor.ndim == 2 and tensor.shape[1] % Q4_G128_GROUP_SIZE == 0:
                    qs, scales = quantize_tensor_to_q4_g128(tensor, mse_clip=True, mse_grid_steps=mse_grid_steps)
                else:
                    out_t = (tensor.to(torch.bfloat16) if tensor.is_floating_point() else tensor).contiguous()
                    del tensor
                    writer.add(norm_key, out_t)
                    stats.kept_tensors += 1
                    stats.output_bytes += int(out_t.nbytes)
                    continue

                del tensor
                writer.add(f"{module_path}.q4_qs", qs)
                writer.add(f"{module_path}.q4_scales", scales)
                stats.quantized_tensors += 1
                stats.output_bytes += int(qs.nbytes + scales.nbytes)
        drop_file_page_cache(shard_path)

    if writer is not None:
        stats.shards_written = writer.finalize()
    return stats


def _write_sha256sums(root_dir: Path) -> Path:
    lines: list[str] = []
    for path in sorted(root_dir.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                digest.update(chunk)
        lines.append(f"{digest.hexdigest()}  {path.relative_to(root_dir).as_posix()}")
    out_path = root_dir / "SHA256SUMS"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _resolve_max_text_layers(spec: ModelPackSpec, text_encoder_dir: Path, override: int | None) -> int:
    if override is not None:
        return int(override)
    if spec.default_max_text_layers is not None:
        return spec.default_max_text_layers
    cfg = json.loads((text_encoder_dir / "config.json").read_text(encoding="utf-8"))
    return int(cfg["num_hidden_layers"]) - 1


def pack_diffusion_q4_sm87(
    model: str,
    src: str | Path,
    dst: str | Path,
    *,
    mse_grid_steps: int = 16,
    include_vae_encoder: bool | None = None,
    quantize_embed_tokens: bool = True,
    max_text_layers: int | None = None,
    max_shard_bytes: int = 2 << 30,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stream and pack a diffusion snapshot into SM87 Q4_G128."""
    if model not in MODEL_SPECS:
        raise ValueError(f"unsupported model {model!r}; expected one of {tuple(MODEL_SPECS)}")
    spec = MODEL_SPECS[model]
    src_path = Path(src).resolve()
    dst_path = Path(dst).resolve()
    if any(not (src_path / sub).is_dir() for sub in ("transformer", "text_encoder", "vae")):
        raise FileNotFoundError(
            f"source directory {src_path} must contain transformer/, text_encoder/, and vae/ subdirectories"
        )
    if not dry_run:
        if dst_path == src_path or src_path.is_relative_to(dst_path) or dst_path.is_relative_to(src_path):
            raise ValueError(f"destination {dst_path} must not overlap source {src_path}")
        if dst_path.exists():
            if not overwrite:
                raise FileExistsError(f"destination {dst_path} already exists (pass --overwrite to replace)")
            shutil.rmtree(dst_path)
        dst_path.mkdir(parents=True, exist_ok=True)
        for subdir in _COPY_SUBDIRS:
            src_sub = src_path / subdir
            if src_sub.is_dir():
                shutil.copytree(src_sub, dst_path / subdir)
        for fname in _COPY_ROOT_FILES:
            src_file = src_path / fname
            if src_file.is_file():
                shutil.copy2(src_file, dst_path / fname)

    retained_layers = _resolve_max_text_layers(spec, src_path / "text_encoder", max_text_layers)
    keep_vae_enc = spec.default_include_vae_encoder if include_vae_encoder is None else bool(include_vae_encoder)

    transformer_stats = _pack_component(
        src_path / "transformer",
        dst_path / "transformer",
        stem="diffusion_pytorch_model",
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
        is_linear_q4=spec.is_dit_q4_linear,
        mse_grid_steps=mse_grid_steps,
        max_shard_bytes=max_shard_bytes,
        dry_run=dry_run,
    )
    text_encoder_stats = _pack_component(
        src_path / "text_encoder",
        dst_path / "text_encoder",
        stem="model",
        index_names=("model.safetensors.index.json", "pytorch_model.safetensors.index.json"),
        is_linear_q4=lambda path: is_qwen3_text_encoder_q4_linear(path, max_text_layers=retained_layers),
        mse_grid_steps=mse_grid_steps,
        max_shard_bytes=max_shard_bytes,
        dry_run=dry_run,
        strip_prefix="model.",
        is_dropped=lambda k: is_dropped_qwen3_key(k, retained_layers),
        quantize_embed_tokens=quantize_embed_tokens,
        copy_optional_files=("generation_config.json",),
    )
    vae_stats = _pack_component(
        src_path / "vae",
        dst_path / "vae",
        stem="diffusion_pytorch_model",
        index_names=("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"),
        is_linear_q4=None,
        mse_grid_steps=mse_grid_steps,
        max_shard_bytes=max_shard_bytes,
        dry_run=dry_run,
        is_dropped=None if keep_vae_enc else (lambda k: k.startswith(("encoder.", "quant_conv."))),
    )

    manifest: dict[str, Any] = {
        "format": Q4_G128_FORMAT_VERSION,
        "group_size": Q4_G128_GROUP_SIZE,
        "model": spec.name,
        "source_repository": spec.source_repository,
        "quantized_components": ["text_encoder", "transformer"],
        "text_encoder_retained_layers": retained_layers,
        "embed_tokens_quantized": bool(quantize_embed_tokens),
        "embed_tokens_format": Q4_0_FORMAT_VERSION if quantize_embed_tokens else "bf16",
        "vae_dtype": "bfloat16",
        "vae_encoder_included": keep_vae_enc,
        "total_output_bytes": transformer_stats.output_bytes + text_encoder_stats.output_bytes + vae_stats.output_bytes,
        "stats": {
            "transformer": asdict(transformer_stats),
            "text_encoder": asdict(text_encoder_stats),
            "vae": asdict(vae_stats),
        },
    }
    if not dry_run:
        (dst_path / "q4_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _write_sha256sums(dst_path)
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline CPU SM87 Q4_G128 pre-packer for diffusion models.",
    )
    parser.add_argument("--model", choices=tuple(MODEL_SPECS), required=True, help="Diffusion model profile to pack")
    parser.add_argument("--src", type=Path, required=True, help="Source Diffusers snapshot directory")
    parser.add_argument("--dst", type=Path, required=True, help="Destination directory for pre-packed Q4_G128 snapshot")
    parser.add_argument("--mse-grid-steps", type=int, default=16, help="MSE clipping grid steps (default: 16)")
    parser.add_argument(
        "--include-vae-encoder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Retain VAE encoder + quant_conv (defaults to model profile)",
    )
    parser.add_argument(
        "--quantize-embed-tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Quantize Qwen3 embed_tokens to aligned Q4_0 (default: true)",
    )
    parser.add_argument("--max-text-layers", type=int, default=None, help="Override retained Qwen3 text layers")
    parser.add_argument("--shard-max-gb", type=float, default=2.0, help="Max safetensors shard size in GiB (default: 2.0)")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing --dst directory")
    parser.add_argument("--dry-run", action="store_true", help="Audit tensor shapes and packed sizes without writing")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = pack_diffusion_q4_sm87(
        args.model,
        args.src,
        args.dst,
        mse_grid_steps=args.mse_grid_steps,
        include_vae_encoder=args.include_vae_encoder,
        quantize_embed_tokens=args.quantize_embed_tokens,
        max_text_layers=args.max_text_layers,
        max_shard_bytes=int(args.shard_max_gb * (1 << 30)),
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
