# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline preparation and signed core export for SM87 Q4_G128 and dense LoRA/LoKR adapters."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any
import zlib

from ignition.errors import PreparationError, UsageError
from ignition.preparation import contract as contract_mod
from ignition.preparation.capture import reset_captured_graphs
from ignition.preparation.core_snapshot import export_options
from ignition.preparation.core_storage import AliasedFixedVaGuard, CoreStorage, choose_disjoint_device_window
from ignition.preparation.execution import GraphSignature, PreparedExecution
from ignition.preparation.model_core import export_core
from ignition.preparation.module_images import ModuleImages
from ignition.preparation.persistent import persistent_empty, tensor_from_pointer
from ignition.preparation.prepared_weights import PreparedWeightImporter, PreparedWeightViewSpec
import torch

from .sm87_int8tc import _pack_s4_split_half, unpack_q4_nibbles
from .sm87_q4_diffusion import Q4_G128_GROUP_SIZE

_FLOAT_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_Q4_SCALE_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_Q4_SUFFIXES = (
    ("std", "qs", ".qs"),
    ("std", "scales", ".scales"),
    ("prepacked", "qs", ".q4_qs"),
    ("prepacked", "scales", ".q4_scales"),
)
_COMPONENT_PREFIX_ALIASES = (
    ("transformer.", ("dit.", "diffusion_model.", "unet.", "model.diffusion_model.", "")),
    ("dit.", ("transformer.", "diffusion_model.", "unet.", "model.diffusion_model.", "")),
    ("text_encoder.", ("te.", "te1.", "text_encoder_1.", "text_encoder.model.")),
    ("text_encoder_2.", ("te2.",)),
)
_KOHYA_PREFIXES = (
    ("lora_transformer_", ("transformer.", "dit.")),
    ("lora_unet_", ("transformer.", "dit.")),
    ("lycoris_", ("transformer.", "dit.")),
    ("lora_te1_", ("text_encoder.",)),
    ("lora_te2_", ("text_encoder_2.",)),
    ("lora_te_", ("text_encoder.",)),
)
_KEY_PATTERNS = (
    (r"\.lora_A(?:\.[^.]+)?\.weight$", "lora_a"),
    (r"\.lora_B(?:\.[^.]+)?\.weight$", "lora_b"),
    (r"\.lora_down(?:\.[^.]+)?\.weight$", "lora_a"),
    (r"\.lora_up(?:\.[^.]+)?\.weight$", "lora_b"),
    (r"\.lokr_(w1|w1_a|w1_b|w2|w2_a|w2_b|t2)$", "lokr"),
    (r"\.alpha$", "alpha"),
)
_Q4_COMMIT_DEFAULT_SEED = 0x5F3759DF
_MAX_ADAPTER_CACHE_KEY_LEN = 128

# Jetson Orin (GA10B / SM87) exposes ~96.5 GiB VMM on 8 GiB Nano and 128 GiB on 64 GiB AGX,
# with EXTERNAL_FLOOR at 36 GiB (0x9_0000_0000) and default base DEVICE_BASE at 48 GiB.
_SM87_EXTERNAL_FLOOR = 0x9_0000_0000
_SM87_DEFAULT_BASE = 0x0C_0000_0000
_SM87_VMM_CEILING = 0x18_0000_0000
_SM87_WINDOW_ALIGN = 1 << 30
_SM87_ADAPTER_EXTENTS = (8 << 30, 4 << 30)
_SM87_HOST_VMM_BYTES = 8 << 30
# Exterior clearance matching Helios va_guard::HOST_VMM_BOOKEND_ALIGN (32 MiB) so
# cuMemAddressReserve never overlaps pre-cuInit bookend guards around base ranges.
_SM87_VA_GUARD_MARGIN = 32 << 20


@dataclass(frozen=True)
class LoraPatch:
    target_key: str
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    alpha_scale: float

    @property
    def delta_shape(self) -> tuple[int, ...]:
        if self.lora_b.ndim in (2, 4) and self.lora_a.ndim == self.lora_b.ndim:
            return (int(self.lora_b.shape[0]), *(int(d) for d in self.lora_a.shape[1:]))
        raise ValueError(f"unsupported LoRA ranks for {self.target_key!r}: A={tuple(self.lora_a.shape)}, B={tuple(self.lora_b.shape)}")


@dataclass(frozen=True)
class LokrPatch:
    target_key: str
    w1_factors: tuple[torch.Tensor, ...]
    w2_factors: tuple[torch.Tensor, ...]
    t2: torch.Tensor | None
    alpha_scale: float

    @property
    def delta_shape(self) -> tuple[int, ...]:
        m1, n1 = int(self.w1_factors[0].shape[0]), int(self.w1_factors[-1].shape[1])
        if self.t2 is not None:
            w2_s = (int(self.w2_factors[0].shape[0]), int(self.w2_factors[1].shape[0]), int(self.t2.shape[2]), int(self.t2.shape[3]))
        elif len(self.w2_factors) == 1:
            w2_s = tuple(int(d) for d in self.w2_factors[0].shape)
        else:
            w2_s = (int(self.w2_factors[0].shape[0]), int(self.w2_factors[1].shape[1]))
        return (m1 * w2_s[0], n1 * w2_s[1], *w2_s[2:])


AdapterPatch = LoraPatch | LokrPatch


@dataclass(frozen=True)
class BaseWeightSpan:
    allocation_name: str
    allocation_fixed_va: int
    byte_offset: int
    byte_length: int
    base_va: int


@dataclass(frozen=True)
class MatchedQ4G128Target:
    scales_span: BaseWeightSpan
    scales_dtype: torch.dtype
    out_features: int
    in_features: int


@dataclass(frozen=True)
class MatchedPatch:
    patch: AdapterPatch
    view: Mapping[str, Any]
    span: BaseWeightSpan
    dtype: torch.dtype
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    q4: MatchedQ4G128Target | None = None

    @property
    def base_spans(self) -> tuple[BaseWeightSpan, ...]:
        return (self.span, self.q4.scales_span) if self.q4 is not None else (self.span,)


def _encode_adapter_cache_key(name: str) -> str:
    """Encode an adapter identity with Helios `cache::model_key` lossless `_XX` byte escaping."""
    akey = "".join(
        chr(b) if ((48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b in (45, 46)) else f"_{b:02X}"
        for b in name.encode("utf-8")
    )
    if not akey or akey in (".", "..", "refs") or akey.startswith(".") or len(akey) > _MAX_ADAPTER_CACHE_KEY_LEN:
        raise UsageError(f"adapter name {name!r} produces invalid or oversized cache key {akey!r}")
    return akey


def _is_sm87_integrated(device: int) -> bool:
    try:
        props = torch.cuda.get_device_properties(device)
    except Exception:
        return False
    return bool(getattr(props, "is_integrated", False)) and (int(props.major), int(props.minor)) == (8, 7)


def _choose_adapter_device_window(
    base_allocations: Sequence[Mapping[str, Any]],
    base_reservations: Sequence[Mapping[str, Any]],
    device: int,
) -> tuple[int, int]:
    """Select a fixed adapter VA window disjoint from base ranges, honoring Jetson SM87 VA limits."""
    if not _is_sm87_integrated(device):
        return choose_disjoint_device_window(base_allocations, base_reservations)

    forbidden: list[tuple[int, int]] = []
    for entry in (*base_allocations, *base_reservations):
        addr = entry.get("address")
        nbytes = int(entry.get("nbytes", 0))
        if addr is not None and nbytes > 0:
            forbidden.append(
                (
                    max(0, int(addr) - _SM87_VA_GUARD_MARGIN),
                    int(addr) + nbytes + _SM87_VA_GUARD_MARGIN,
                )
            )

    def _disjoint(start: int, end: int) -> bool:
        return not any(start < f_end and f_start < end for f_start, f_end in forbidden)

    for extent in _SM87_ADAPTER_EXTENTS:
        # Prefer [48 GiB, 96 GiB) with a free adjacent 8 GiB host-VMM neighbor inside [36 GiB, 96 GiB).
        for base in range(_SM87_DEFAULT_BASE, _SM87_VMM_CEILING - extent + 1, _SM87_WINDOW_ALIGN):
            end = base + extent
            if not _disjoint(base, end):
                continue
            before = base - _SM87_HOST_VMM_BYTES
            after = end + _SM87_HOST_VMM_BYTES
            if (before >= _SM87_EXTERNAL_FLOOR and _disjoint(before, base)) or (
                after <= _SM87_VMM_CEILING and _disjoint(end, after)
            ):
                return (base, extent)
        # Fallback: any 1 GiB-aligned disjoint window in [48 GiB, 96 GiB), then [36 GiB, 48 GiB).
        for base in (
            *range(_SM87_DEFAULT_BASE, _SM87_VMM_CEILING - extent + 1, _SM87_WINDOW_ALIGN),
            *range(_SM87_EXTERNAL_FLOOR, _SM87_DEFAULT_BASE, _SM87_WINDOW_ALIGN),
        ):
            if _disjoint(base, base + extent):
                return (base, extent)
    raise PreparationError(
        f"could not find a disjoint SM87 device VA window in [{_SM87_EXTERNAL_FLOOR:#x}, {_SM87_VMM_CEILING:#x})"
    )


def _split_adapter_tensor_key(raw_key: str) -> tuple[str, str]:
    key = raw_key
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    for pattern, role in _KEY_PATTERNS:
        match = re.search(pattern, key)
        if match is not None:
            return key[: match.start()], (f"lokr_{match.group(1)}" if role == "lokr" else role)
    raise UsageError(f"unsupported adapter tensor key {raw_key!r}")


def _check_positive_shape(module_key: str, tensor: torch.Tensor, label: str) -> None:
    if any(int(d) <= 0 for d in tensor.shape):
        raise UsageError(f"{label} {module_key!r} tensor has non-positive dimension: {tuple(tensor.shape)}")


def _extract_lokr_factors(
    module_key: str, roles: Mapping[str, torch.Tensor], name: str, *, allow_4d: bool = False
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None]:
    full, fa, fb = roles.get(f"lokr_{name}"), roles.get(f"lokr_{name}_a"), roles.get(f"lokr_{name}_b")
    t2 = roles.get("lokr_t2") if name == "w2" else None
    if (full is None) == (fa is None and fb is None) or (fa is None) != (fb is None):
        raise UsageError(f"LoKR {module_key!r} must provide either lokr_{name} or (lokr_{name}_a, lokr_{name}_b)")
    if t2 is not None and full is not None:
        raise UsageError(f"LoKR {module_key!r} lokr_t2 requires factorized (lokr_w2_a, lokr_w2_b)")
    if full is not None:
        if full.ndim not in ((2, 4) if allow_4d else (2,)):
            raise UsageError(f"LoKR {module_key!r} lokr_{name} has invalid rank {tuple(full.shape)}")
        _check_positive_shape(module_key, full, "LoKR")
        return (full,), None
    assert fa is not None and fb is not None
    _check_positive_shape(module_key, fa, "LoKR")
    _check_positive_shape(module_key, fb, "LoKR")
    if t2 is not None:
        _check_positive_shape(module_key, t2, "LoKR")
        if t2.ndim != 4 or fa.ndim != 2 or fb.ndim != 2 or int(fa.shape[1]) != int(t2.shape[0]) or int(fb.shape[1]) != int(t2.shape[1]):
            raise UsageError(f"LoKR {module_key!r} Tucker mismatch: t2={tuple(t2.shape)}, a={tuple(fa.shape)}, b={tuple(fb.shape)}")
        return (fa, fb), t2
    if fa.ndim != 2 or fb.ndim != 2 or int(fa.shape[1]) != int(fb.shape[0]):
        raise UsageError(f"LoKR {module_key!r} {name.upper()} factor mismatch: {tuple(fa.shape)} vs {tuple(fb.shape)}")
    return (fa, fb), None


def parse_adapter_state_dict(
    tensors: Mapping[str, torch.Tensor], *, default_alpha: float | None = None
) -> list[AdapterPatch]:
    """Parse LoRA and LoKR tensors into normalized additive patch descriptors."""
    if default_alpha is not None and not math.isfinite(default_alpha):
        raise UsageError(f"adapter metadata alpha must be finite, got {default_alpha!r}")
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for raw_key, tensor in sorted(tensors.items()):
        module_key, role = _split_adapter_tensor_key(raw_key)
        if not bool(torch.isfinite(tensor).all().item()):
            raise UsageError(f"adapter tensor {raw_key!r} contains non-finite values")
        bucket = grouped.setdefault(module_key, {})
        if role in bucket:
            raise UsageError(f"duplicate adapter tensor role {role!r} for module {module_key!r}")
        bucket[role] = tensor

    patches: list[AdapterPatch] = []
    lokr_allowed = {"lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2"}
    for module_key, roles in sorted(grouped.items()):
        alpha_t = roles.pop("alpha", None)
        if alpha_t is not None:
            if alpha_t.numel() != 1:
                raise UsageError(f"adapter alpha for {module_key!r} must be scalar, got shape {tuple(alpha_t.shape)}")
            alpha_val: float | None = float(alpha_t.item())
        else:
            alpha_val = default_alpha
        if alpha_val is not None and not math.isfinite(alpha_val):
            raise UsageError(f"adapter alpha for {module_key!r} must be finite")
        role_names = set(roles)
        if role_names == {"lora_a", "lora_b"}:
            la, lb = roles["lora_a"], roles["lora_b"]
            if la.ndim not in (2, 4) or la.ndim != lb.ndim:
                raise UsageError(f"LoRA {module_key!r} expects matching 2D/4D tensors, got A={tuple(la.shape)}, B={tuple(lb.shape)}")
            _check_positive_shape(module_key, la, "LoRA")
            _check_positive_shape(module_key, lb, "LoRA")
            rank = int(la.shape[0])
            if int(lb.shape[1]) != rank or (lb.ndim == 4 and tuple(lb.shape[2:]) != (1, 1)):
                raise UsageError(f"LoRA {module_key!r} shape mismatch: A={tuple(la.shape)}, B={tuple(lb.shape)}")
            patches.append(LoraPatch(module_key, la, lb, 1.0 if alpha_val is None else alpha_val / float(rank)))
        elif role_names and role_names <= lokr_allowed:
            w1_f, _ = _extract_lokr_factors(module_key, roles, "w1")
            w2_f, t2 = _extract_lokr_factors(module_key, roles, "w2", allow_4d=True)
            rank_opt = (int(t2.shape[0]) if t2 is not None else int(w2_f[1].shape[0])) if len(w2_f) == 2 else (int(w1_f[1].shape[0]) if len(w1_f) == 2 else None)
            patches.append(LokrPatch(module_key, w1_f, w2_f, t2, 1.0 if (rank_opt is None or alpha_val is None) else alpha_val / float(rank_opt)))
        else:
            raise UsageError(f"unsupported or incomplete adapter tensor group for {module_key!r}: {sorted(role_names)}")
    if not patches:
        raise UsageError("adapter checkpoint contains no supported LoRA or LoKR patches")
    return patches


def resolve_adapter_checkpoint(
    source: str | Path, *, hub_cache: Path | None = None, filename: str | None = None
) -> tuple[Path, str]:
    """Resolve a local safetensors file, directory, or HF repo ID to `(safetensors_path, default_name)`."""
    if filename is not None and Path(filename).suffix != ".safetensors":
        raise UsageError(f"adapter weight file must be .safetensors, got {filename!r}")
    raw = Path(source)
    if raw.is_file():
        if raw.suffix != ".safetensors":
            raise UsageError(f"adapter file must be .safetensors, got {raw}")
        return raw.parent.resolve() / raw.name, raw.stem
    if raw.is_dir():
        if filename is not None:
            cand = raw / filename
            if not cand.is_file():
                raise UsageError(f"adapter weight file {filename!r} not found in {raw}")
            return cand.parent.resolve() / cand.name, cand.stem
        st_files = sorted(p for p in raw.glob("*.safetensors") if p.is_file())
        if len(st_files) != 1:
            raise UsageError(f"expected 1 .safetensors file in {raw}, found {len(st_files)}; pass --weight-name")
        return st_files[0].parent.resolve() / st_files[0].name, raw.name

    spec = str(source).strip()
    if (
        spec.count("/") != 1
        or spec.startswith(("/", ".", "~"))
        or "\\" in spec
        or not all(part and part not in (".", "..") for part in spec.split("/"))
    ):
        raise UsageError(f"adapter source {source!r} does not exist and is not a Hugging Face repo ID")
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    cache_str = None if hub_cache is None else str(hub_cache)
    if filename is not None:
        st_path = Path(hf_hub_download(repo_id=spec, filename=filename, cache_dir=cache_str))
        cfg_name = str(Path(filename).with_name("adapter_config.json")).replace("\\", "/")
        try:
            hf_hub_download(repo_id=spec, filename=cfg_name, cache_dir=cache_str)
        except Exception:
            pass
        return st_path.parent.resolve() / st_path.name, spec
    patterns = ["*.safetensors", "adapter_config.json"]
    st_files = []
    try:
        snap = Path(snapshot_download(repo_id=spec, allow_patterns=patterns, cache_dir=cache_str, local_files_only=True))
        st_files = sorted(p for p in snap.glob("*.safetensors") if p.is_file())
    except Exception:
        st_files = []
    if not st_files:
        snap = Path(snapshot_download(repo_id=spec, allow_patterns=patterns, cache_dir=cache_str))
        st_files = sorted(p for p in snap.glob("*.safetensors") if p.is_file())
    if len(st_files) != 1:
        avail = [f for f in HfApi().list_repo_files(spec) if f.endswith(".safetensors")] if not st_files else [p.name for p in st_files]
        raise UsageError(f"expected 1 .safetensors file in {spec} (found: {avail}); pass --weight-name")
    return st_files[0].parent.resolve() / st_files[0].name, spec


def load_adapter_patches(safetensors_path: Path) -> list[AdapterPatch]:
    from safetensors import safe_open

    with safe_open(str(safetensors_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
    raw_alpha = metadata.get("alpha")
    default_alpha: float | None = None
    if raw_alpha is not None and str(raw_alpha).strip():
        try:
            default_alpha = float(raw_alpha)
        except ValueError as exc:
            raise UsageError(f"invalid adapter metadata alpha {raw_alpha!r}") from exc
    cfg_path = safetensors_path.with_name("adapter_config.json")
    if not cfg_path.is_file() and safetensors_path.is_symlink():
        cfg_path = safetensors_path.resolve().with_name("adapter_config.json")
    if cfg_path.is_file():
        try:
            peft_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise UsageError(f"invalid adapter_config.json at {cfg_path}: {exc}") from exc
        if not isinstance(peft_cfg, Mapping):
            raise UsageError(f"adapter_config.json at {cfg_path} must be a JSON object")
        if bool(peft_cfg.get("use_rslora")):
            raise UsageError("PEFT use_rslora=True adapters are not supported")
        if bool(peft_cfg.get("use_dora")):
            raise UsageError("PEFT use_dora=True adapters are not supported")
        if peft_cfg.get("alpha_pattern"):
            raise UsageError("PEFT alpha_pattern per-module overrides are not supported")
        if default_alpha is None and peft_cfg.get("lora_alpha") is not None:
            cfg_alpha = peft_cfg["lora_alpha"]
            if isinstance(cfg_alpha, bool):
                raise UsageError(f"invalid adapter_config.json lora_alpha {cfg_alpha!r}")
            try:
                default_alpha = float(cfg_alpha)
            except (TypeError, ValueError) as exc:
                raise UsageError(f"invalid adapter_config.json lora_alpha {cfg_alpha!r}") from exc
    return parse_adapter_state_dict(tensors, default_alpha=default_alpha)


def _normalize_brackets(name: str) -> str:
    return re.sub(r"\['([^']+)'\]", r".\1", re.sub(r"\[(\d+)\]", r".\1", name))


def _validate_device_span(view: Mapping[str, Any], alloc_by_name: Mapping[str, Mapping[str, Any]]) -> BaseWeightSpan:
    name = str(view["name"])
    if str(view.get("memory", "")) != "device":
        raise UsageError(f"base weight {name!r} is not stored in device memory")
    if str(view.get("storage_class", "")) not in ("weights", "tuned_weights", "mixed"):
        raise UsageError(f"base weight {name!r} has non-weight storage_class {view.get('storage_class')!r}")
    alloc_name = str(view["allocation_name"])
    alloc = alloc_by_name.get(alloc_name)
    if alloc is None or alloc.get("address") is None:
        raise PreparationError(f"base core allocation {alloc_name!r} lacks a fixed virtual address")
    fixed_va, off, nbytes = int(alloc["address"]), int(view["offset"]), int(view["nbytes"])
    if nbytes <= 0 or off < 0:
        raise UsageError(f"base weight {name!r} has invalid span offset={off} nbytes={nbytes}")
    alloc_nbytes = alloc.get("nbytes")
    if alloc_nbytes is not None and off + nbytes > int(alloc_nbytes):
        raise UsageError(f"base weight {name!r} span [{off}, {off + nbytes}) exceeds allocation {alloc_name!r} size {int(alloc_nbytes)}")
    return BaseWeightSpan(alloc_name, fixed_va, off, nbytes, fixed_va + off)


def resolve_base_views(
    patches: Sequence[AdapterPatch],
    base_views: Sequence[PreparedWeightViewSpec | Mapping[str, Any]],
    base_allocations: Sequence[Mapping[str, Any]],
) -> list[MatchedPatch]:
    """Bind every adapter patch to a unique paired SM87 Q4_G128 or dense floating-point base view."""
    alloc_by_name = {str(a["name"]): a for a in base_allocations}
    views = [
        v if not isinstance(v, PreparedWeightViewSpec) else {
            "name": v.name, "dtype": v.dtype, "shape": v.shape, "stride": v.stride,
            "allocation_name": v.allocation_name, "memory": v.memory, "offset": v.offset,
            "nbytes": v.nbytes, "storage_class": v.storage_class,
            "packing": None if v.packing is None else v.packing.format,
        }
        for v in base_views
    ]

    q4_groups: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    q4_members: set[str] = set()
    for view in views:
        raw_name, norm_name = str(view["name"]), _normalize_brackets(str(view["name"]))
        for family, role, suf in _Q4_SUFFIXES:
            if norm_name.endswith(suf):
                q4_groups.setdefault((norm_name[: -len(suf)], family), {})[role] = view
                q4_members.add(raw_name)
                break

    dotted_idx: dict[str, list[tuple[str, Any]]] = {}
    under_idx: dict[str, list[tuple[str, Any]]] = {}
    for (stem, family), pair in sorted(q4_groups.items()):
        entry = ("q4_g128", (pair["qs"], pair["scales"])) if ("qs" in pair and "scales" in pair) else ("incomplete_q4", (stem, family, sorted(pair)))
        dotted_idx.setdefault(stem, []).append(entry)
        under_idx.setdefault(stem.replace(".", "_"), []).append(entry)
    for view in views:
        if str(view["name"]) not in q4_members:
            canon = _normalize_brackets(str(view["name"])).removesuffix(".weight")
            dotted_idx.setdefault(canon, []).append(("dense", view))
            under_idx.setdefault(canon.replace(".", "_"), []).append(("dense", view))

    def _one(hits: list[tuple[str, Any]], key: str) -> tuple[str, Any]:
        if len(hits) > 1:
            raise UsageError(f"adapter target {key!r} matched multiple base views: {[str(p['name']) if k == 'dense' else (str(p[0]['name']) if k == 'q4_g128' else str(p[0])) for k, p in hits]}")
        return hits[0]

    def _lookup(target_key: str) -> tuple[str, Any]:
        clean = _normalize_brackets(target_key).removesuffix(".weight")
        if clean in dotted_idx:
            return _one(dotted_idx[clean], target_key)
        alias_hits: list[tuple[str, Any]] = []
        seen_cands: set[str] = set()
        for cp, aliases in _COMPONENT_PREFIX_ALIASES:
            for alias in aliases:
                cand = (cp + clean[len(alias) :]) if (alias and clean.startswith(alias)) else (cp + clean if not alias and "." in clean else "")
                if cand and cand not in seen_cands:
                    seen_cands.add(cand)
                    alias_hits.extend(dotted_idx.get(cand, ()))
        if alias_hits:
            return _one(alias_hits, target_key)
        for kp, cps in _KOHYA_PREFIXES:
            if clean.startswith(kp):
                kh = [e for cp in cps for e in under_idx.get(cp.replace(".", "_") + clean[len(kp) :], ())]
                if kh:
                    return _one(kh, target_key)
        if clean.replace(".", "_") in under_idx:
            return _one(under_idx[clean.replace(".", "_")], target_key)
        raise UsageError(f"adapter target {target_key!r} does not match any prepared weight view in the base core")

    matched: list[MatchedPatch] = []
    seen_views: set[str] = set()
    all_spans: list[BaseWeightSpan] = []

    for patch in patches:
        kind, payload = _lookup(patch.target_key)
        if kind == "incomplete_q4":
            raise UsageError(f"incomplete Q4_G128 base weight pair for {payload[0]!r} ({payload[1]}): only {payload[2]} present")
        primary_view = payload if kind == "dense" else payload[0]
        primary_name = str(primary_view["name"])
        if primary_name in seen_views:
            raise UsageError(f"multiple adapter patches target the same base weight {primary_name!r}")
        seen_views.add(primary_name)

        if kind == "dense":
            view, vname = payload, primary_name
            rp = view.get("packing")
            pack_fmt = rp if isinstance(rp, str) else (str(rp.get("format", "")) if isinstance(rp, Mapping) else str(getattr(rp, "format", "") or ""))
            if pack_fmt:
                raise UsageError(f"base weight {vname!r} uses unsupported packed layout {pack_fmt!r}")
            tdtype = _FLOAT_DTYPES.get(str(view["dtype"]))
            if tdtype is None:
                raise UsageError(f"base weight {vname!r} has unsupported dtype {view['dtype']!r}")
            span = _validate_device_span(view, alloc_by_name)
            vshape, vstride = tuple(int(d) for d in view["shape"]), tuple(int(s) for s in view["stride"])
            if not vshape or any(d <= 0 for d in vshape):
                raise UsageError(f"base weight {vname!r} has non-positive shape {vshape}")
            if len(vstride) != len(vshape) or any(s < 0 for s in vstride):
                raise UsageError(f"base weight {vname!r} has invalid stride {vstride} for shape {vshape}")
            elem_span = 1
            for step, size in sorted((s, d) for d, s in zip(vshape, vstride) if d > 1):
                if step < elem_span:
                    raise UsageError(f"base weight {vname!r} has overlapping stride {vstride} for shape {vshape}")
                elem_span += (size - 1) * step
            if elem_span * tdtype.itemsize > span.byte_length:
                raise UsageError(f"base weight {vname!r} strided byte extent {elem_span * tdtype.itemsize} exceeds span length {span.byte_length}")
            if patch.delta_shape != vshape:
                raise UsageError(f"adapter target {patch.target_key!r} delta shape {patch.delta_shape} != base weight {vname!r} shape {vshape}")
            all_spans.append(span)
            matched.append(MatchedPatch(patch, view, span, tdtype, vshape, vstride))
            continue

        qs_view, sc_view = payload
        qs_name, sc_name = primary_name, str(sc_view["name"])
        if str(qs_view["dtype"]) != "uint8":
            raise UsageError(f"Q4_G128 qs view {qs_name!r} expected dtype 'uint8', got {qs_view['dtype']!r}")
        sc_dtype = _Q4_SCALE_DTYPES.get(str(sc_view["dtype"]))
        if sc_dtype is None:
            raise UsageError(f"Q4_G128 scales view {sc_name!r} expected dtype 'float16' or 'bfloat16', got {sc_view['dtype']!r}")
        qs_span, sc_span = _validate_device_span(qs_view, alloc_by_name), _validate_device_span(sc_view, alloc_by_name)
        if len(patch.delta_shape) != 2 or patch.delta_shape[1] <= 0 or patch.delta_shape[1] % Q4_G128_GROUP_SIZE != 0:
            raise UsageError(f"Q4_G128 target {patch.target_key!r} requires 2-D {Q4_G128_GROUP_SIZE}-aligned delta, got {patch.delta_shape}")
        out_f, in_f = patch.delta_shape
        qs_shape, qs_stride = tuple(int(d) for d in qs_view["shape"]), tuple(int(s) for s in qs_view["stride"])
        sc_shape, sc_stride = tuple(int(d) for d in sc_view["shape"]), tuple(int(s) for s in sc_view["stride"])
        exp_qs, exp_sc = (out_f, in_f // 2), (out_f, in_f // Q4_G128_GROUP_SIZE)
        if qs_shape != exp_qs or qs_stride != (exp_qs[1], 1) or qs_span.byte_length != out_f * exp_qs[1]:
            raise UsageError(f"Q4_G128 qs view {qs_name!r} mismatch: shape={qs_shape} stride={qs_stride} nbytes={qs_span.byte_length}, expected {exp_qs}")
        if sc_shape != exp_sc or sc_stride != (exp_sc[1], 1) or sc_span.byte_length != out_f * exp_sc[1] * 2:
            raise UsageError(f"Q4_G128 scales view {sc_name!r} mismatch for group_size={Q4_G128_GROUP_SIZE}: shape={sc_shape} stride={sc_stride} nbytes={sc_span.byte_length}, expected {exp_sc}")
        all_spans.extend((qs_span, sc_span))
        matched.append(MatchedPatch(patch, qs_view, qs_span, torch.bfloat16, qs_shape, qs_stride, MatchedQ4G128Target(sc_span, sc_dtype, out_f, in_f)))

    ordered = sorted(all_spans, key=lambda s: (s.base_va, s.base_va + s.byte_length))
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.base_va + prev.byte_length > curr.base_va:
            raise UsageError(f"overlapping base weight VA spans: [{prev.base_va:#x}, {prev.base_va + prev.byte_length:#x}) and [{curr.base_va:#x}, {curr.base_va + curr.byte_length:#x})")
    matched.sort(key=lambda m: (m.span.allocation_name, m.span.byte_offset))
    return matched


def _q4_commit_seed(target_key: str) -> int:
    return (zlib.crc32(target_key.encode("utf-8")) ^ _Q4_COMMIT_DEFAULT_SEED) & 0x7FFFFFFF


@lru_cache(maxsize=1)
def _get_q4_g128_begin_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_g128_begin_kernel(qs_ptr, scales_ptr, staged_ptr, out_features, num_groups, BLOCK_ROWS: tl.constexpr):
        pid_r, pid_g = tl.program_id(0), tl.program_id(1)
        rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_valid = rows < out_features
        rows_i64, ng_i64 = rows.to(tl.int64), num_groups.to(tl.int64)
        sc = tl.load(scales_ptr + rows_i64 * ng_i64 + pid_g, mask=row_valid, other=0.0).to(tl.float32)
        sb, lane = tl.arange(0, 4), tl.arange(0, 16)
        byte_col = (pid_g * 64 + sb[:, None] * 16 + lane[None, :]).to(tl.int64)
        packed = tl.load(qs_ptr + rows_i64[:, None, None] * (ng_i64 * 64) + byte_col[None, :, :], mask=row_valid[:, None, None], other=0x88).to(tl.int32)
        k_stride = ng_i64 * 128
        col_lo = (pid_g * 128 + sb[:, None] * 32 + lane[None, :]).to(tl.int64)
        tl.store(staged_ptr + rows_i64[:, None, None] * k_stride + col_lo[None, :, :], ((packed & 0x0F) - 8).to(tl.float32) * sc[:, None, None], mask=row_valid[:, None, None])
        tl.store(staged_ptr + rows_i64[:, None, None] * k_stride + (col_lo + 16)[None, :, :], (((packed >> 4) & 0x0F) - 8).to(tl.float32) * sc[:, None, None], mask=row_valid[:, None, None])

    return _q4_g128_begin_kernel


@lru_cache(maxsize=1)
def _get_q4_g128_commit_sr_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_g128_commit_sr_kernel(staged_ptr, qs_ptr, scales_ptr, out_features, num_groups, seed, BLOCK_ROWS: tl.constexpr):
        pid_r, pid_g = tl.program_id(0), tl.program_id(1)
        rows = pid_r * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        row_valid = rows < out_features
        rows_i64, ng_i64 = rows.to(tl.int64), num_groups.to(tl.int64)
        k_stride = ng_i64 * 128
        sb, lane = tl.arange(0, 4), tl.arange(0, 16)
        col_lo_i32 = pid_g * 128 + sb[:, None] * 32 + lane[None, :]
        col_hi_i32 = col_lo_i32 + 16
        v_lo = tl.load(staged_ptr + rows_i64[:, None, None] * k_stride + col_lo_i32.to(tl.int64)[None, :, :], mask=row_valid[:, None, None], other=0.0).to(tl.float32)
        v_hi = tl.load(staged_ptr + rows_i64[:, None, None] * k_stride + col_hi_i32.to(tl.int64)[None, :, :], mask=row_valid[:, None, None], other=0.0).to(tl.float32)

        max_v = tl.maximum(tl.max(tl.max(v_lo, axis=2), axis=1), tl.max(tl.max(v_hi, axis=2), axis=1))
        min_v = tl.minimum(tl.min(tl.min(v_lo, axis=2), axis=1), tl.min(tl.min(v_hi, axis=2), axis=1))
        sc_off = rows_i64 * ng_i64 + pid_g
        old_s_raw = tl.load(scales_ptr + sc_off, mask=row_valid, other=0.0)
        old_s = old_s_raw.to(tl.float32)
        req_s = tl.maximum(tl.div_rn(tl.maximum(max_v, 0.0), 7.0), tl.div_rn(tl.maximum(-min_v, 0.0), 8.0))
        valid_old = (old_s > 0.0) & (old_s < float("inf"))
        needs_new = (~valid_old & (req_s > 0.0)) | (valid_old & ((max_v > 7.0 * old_s) | (min_v < -8.0 * old_s)))
        out_s_raw = tl.where(needs_new, req_s.to(scales_ptr.dtype.element_ty), tl.where(valid_old, old_s_raw, tl.zeros([BLOCK_ROWS], dtype=scales_ptr.dtype.element_ty)))
        tl.store(scales_ptr + sc_off, out_s_raw, mask=row_valid)

        s_f32 = out_s_raw.to(tl.float32)
        s_pos = (s_f32 > 0.0) & (s_f32 < float("inf"))
        s_safe = tl.where(s_pos, s_f32, 1.0)[:, None, None]
        x_lo = tl.where(s_pos[:, None, None], tl.clamp(tl.div_rn(v_lo, s_safe), -8.0, 7.0), 0.0)
        x_hi = tl.where(s_pos[:, None, None], tl.clamp(tl.div_rn(v_hi, s_safe), -8.0, 7.0), 0.0)
        q0_lo, q0_hi = tl.floor(x_lo), tl.floor(x_hi)

        k_u32 = (num_groups * 128).to(tl.uint32)
        row_u32, seed_u32 = rows[:, None, None].to(tl.uint32), seed.to(tl.uint32)
        mult_u32 = tl.full([1, 1, 1], 0x45D9F3B, dtype=tl.uint32)
        h_lo = (row_u32 * k_u32 + col_lo_i32[None, :, :].to(tl.uint32)) ^ seed_u32
        h_lo = (h_lo ^ (h_lo >> 16)) * mult_u32
        h_lo = (h_lo ^ (h_lo >> 16)) * mult_u32
        u_lo = ((h_lo ^ (h_lo >> 16)) & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)
        h_hi = (row_u32 * k_u32 + col_hi_i32[None, :, :].to(tl.uint32)) ^ seed_u32
        h_hi = (h_hi ^ (h_hi >> 16)) * mult_u32
        h_hi = (h_hi ^ (h_hi >> 16)) * mult_u32
        u_hi = ((h_hi ^ (h_hi >> 16)) & 0x00FFFFFF).to(tl.float32) * (1.0 / 16777216.0)

        q_lo = tl.clamp(q0_lo + tl.where(u_lo < (x_lo - q0_lo), 1.0, 0.0), -8.0, 7.0).to(tl.int32)
        q_hi = tl.clamp(q0_hi + tl.where(u_hi < (x_hi - q0_hi), 1.0, 0.0), -8.0, 7.0).to(tl.int32)
        byte_col = (pid_g * 64 + sb[:, None] * 16 + lane[None, :]).to(tl.int64)
        tl.store(qs_ptr + rows_i64[:, None, None] * (ng_i64 * 64) + byte_col[None, :, :], (((q_hi + 8) << 4) | (q_lo + 8)).to(tl.uint8), mask=row_valid[:, None, None])

    return _q4_g128_commit_sr_kernel


def _q4_g128_begin_to_staging(qs_src: torch.Tensor, scales_src: torch.Tensor, staged_2d: torch.Tensor) -> None:
    """Dequantize SM87 Q4_G128 `(qs, scales)` directly into FP32 `staged_2d` (zero memcpy on CUDA)."""
    out_f, k_half = int(qs_src.shape[0]), int(qs_src.shape[1])
    num_groups = (k_half * 2) // Q4_G128_GROUP_SIZE
    if staged_2d.is_cuda:
        _get_q4_g128_begin_kernel()[((out_f + 3) // 4, num_groups)](qs_src, scales_src, staged_2d, out_f, num_groups, BLOCK_ROWS=4, num_warps=4)
        return
    q_i8 = unpack_q4_nibbles(qs_src).reshape(out_f, num_groups, Q4_G128_GROUP_SIZE).to(torch.float32)
    staged_2d.copy_((q_i8 * scales_src.to(torch.float32).unsqueeze(-1)).reshape(out_f, k_half * 2))


def _q4_g128_commit_from_staging(
    staged_2d: torch.Tensor, qs_dst: torch.Tensor, scales_dst: torch.Tensor, *, seed: int = _Q4_COMMIT_DEFAULT_SEED
) -> None:
    """Requantize FP32 `staged_2d` into SM87 Q4_G128 `(qs_dst, scales_dst)` in place with stochastic rounding."""
    out_f, in_f = int(staged_2d.shape[0]), int(staged_2d.shape[1])
    num_groups, seed_i = in_f // Q4_G128_GROUP_SIZE, int(seed) & 0x7FFFFFFF
    if staged_2d.is_cuda:
        _get_q4_g128_commit_sr_kernel()[((out_f + 3) // 4, num_groups)](staged_2d, qs_dst, scales_dst, out_f, num_groups, seed_i, BLOCK_ROWS=4, num_warps=4)
        return
    vals = staged_2d.to(torch.float32).reshape(out_f, num_groups, Q4_G128_GROUP_SIZE)
    max_v, min_v, old_s = vals.amax(dim=-1), vals.amin(dim=-1), scales_dst.to(torch.float32)
    req_s = torch.maximum(max_v.clamp_min(0.0) / 7.0, (-min_v).clamp_min(0.0) / 8.0)
    valid_old = (old_s > 0.0) & torch.isfinite(old_s)
    needs_new = (~valid_old & (req_s > 0.0)) | (valid_old & ((max_v > 7.0 * old_s) | (min_v < -8.0 * old_s)))
    out_s = torch.where(needs_new, req_s.to(scales_dst.dtype), torch.where(valid_old, scales_dst, torch.zeros_like(scales_dst)))
    scales_dst.copy_(out_s)
    s_f32 = out_s.to(torch.float32)
    s_pos = (s_f32 > 0.0) & torch.isfinite(s_f32)
    x = torch.where(s_pos.unsqueeze(-1), (vals / torch.where(s_pos, s_f32, torch.ones_like(s_f32)).unsqueeze(-1)).clamp(-8.0, 7.0), torch.zeros_like(vals)).reshape(out_f, in_f)
    q0 = torch.floor(x)
    h = ((torch.arange(out_f, dtype=torch.int64, device=staged_2d.device)[:, None] * in_f + torch.arange(in_f, dtype=torch.int64, device=staged_2d.device)[None, :]) & 0xFFFFFFFF) ^ seed_i
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    u = ((h ^ (h >> 16)) & 0x00FFFFFF).to(torch.float32) * (1.0 / 16777216.0)
    q_i8 = (q0 + (u < (x - q0)).to(torch.float32)).clamp(-8.0, 7.0).to(torch.int8)
    qs_dst.copy_(_pack_s4_split_half(q_i8))


def _kronecker_product(w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    m1, n1 = w1.shape
    if w2.ndim == 2:
        return (w1[:, None, :, None] * w2[None, :, None, :]).reshape(m1 * w2.shape[0], n1 * w2.shape[1])
    if w2.ndim == 4:
        return (w1[:, None, :, None, None, None] * w2[None, :, None, :, :, :]).reshape(m1 * w2.shape[0], n1 * w2.shape[1], w2.shape[2], w2.shape[3])
    raise ValueError(f"unsupported LoKR W2 rank {w2.ndim}")


def _compute_delta(op_kind: str, params: tuple[torch.Tensor, ...], target_shape: tuple[int, ...] | None = None) -> torch.Tensor:
    if op_kind == "lora_2d":
        return torch.mm(params[1], params[0])
    if op_kind == "lora_4d":
        assert target_shape is not None
        return torch.mm(params[1].flatten(1), params[0].flatten(1)).reshape(target_shape)
    _, w1_n, w2_mode = op_kind.split("_", 2)
    w1_p, w2_p = params[: int(w1_n)], params[int(w1_n) :]
    w1_mat = w1_p[0] if len(w1_p) == 1 else torch.mm(w1_p[0], w1_p[1])
    w2_mat = w2_p[0] if w2_mode == "full" else (torch.mm(w2_p[0], w2_p[1]) if w2_mode == "factor" else torch.einsum("ijkl,oi,pj->opkl", w2_p[0], w2_p[1], w2_p[2]))
    return _kronecker_product(w1_mat, w2_mat)


def _view_tensor_at_va(matched: MatchedPatch, cuda_device: torch.device) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if matched.q4 is not None:
        q4 = matched.q4
        return (
            tensor_from_pointer(matched.span.base_va, shape=(q4.out_features, q4.in_features // 2), dtype=torch.uint8, device=cuda_device, nbytes=matched.span.byte_length),
            tensor_from_pointer(q4.scales_span.base_va, shape=(q4.out_features, q4.in_features // Q4_G128_GROUP_SIZE), dtype=q4.scales_dtype, device=cuda_device, nbytes=q4.scales_span.byte_length),
        )
    t = tensor_from_pointer(matched.span.base_va, shape=matched.shape, dtype=matched.dtype, device=cuda_device, nbytes=matched.span.byte_length)
    return t if tuple(t.stride()) == matched.stride else t.as_strided(matched.shape, matched.stride)


def compute_max_staging_elems(matched: Sequence[MatchedPatch]) -> int:
    """Return the peak FP32 element count needed in `adapter_staging` across all Q4_G128 targets."""
    return max((m.q4.out_features * m.q4.in_features for m in matched if m.q4 is not None), default=0)


def build_adapter_server_config(
    *,
    adapter_name: str,
    base_model_identity: str,
    base_core_id_hex: str,
    default_scale: float,
    signatures: Mapping[str, GraphSignature],
    patch_targets: Mapping[str, str],
    adapter_base_spans: Sequence[Mapping[str, Any]],
    staging_buffer_name: str = "",
) -> dict[str, Any]:
    """Assemble the Helios `server_config` payload (`model_contract`, `adapter`, `adapter_base_spans`)."""
    graph_contracts = contract_mod.graph_contracts(
        signatures, {"patch_begin": {}, "patch_accumulate": contract_mod.patch_inputs(), "patch_commit": {}},
        continuation=None, patch_targets=patch_targets,
    )
    adapter_meta: dict[str, Any] = {
        "adapter_name": adapter_name, "base_model_identity": base_model_identity,
        "source_base_core_id": base64.b64encode(bytes.fromhex(base_core_id_hex)).decode("ascii"),
        "default_scale": float(default_scale),
    }
    if staging_buffer_name:
        adapter_meta["staging_buffer"] = staging_buffer_name
    return {
        "model_id": adapter_name, "assets": {},
        "model_contract": contract_mod.model_contract(vocabulary=0, input_vocabulary=0, page_tokens=0, graphs=graph_contracts, frontend=None),
        "adapter": adapter_meta, "adapter_base_spans": list(adapter_base_spans),
    }


def _materialize_patch_params(
    patch: AdapterPatch, dtype: torch.dtype, persist: Callable[[torch.Tensor, torch.dtype], torch.Tensor]
) -> tuple[str, tuple[torch.Tensor, ...]]:
    if isinstance(patch, LoraPatch):
        a_gpu, b_gpu = persist(patch.lora_a, dtype), persist(patch.lora_b.to(torch.float32) * patch.alpha_scale, dtype)
        return ("lora_2d" if a_gpu.ndim == 2 else "lora_4d"), (a_gpu, b_gpu)
    w1_t = (persist(patch.w1_factors[0].to(torch.float32) * patch.alpha_scale, dtype), *(persist(t, dtype) for t in patch.w1_factors[1:]))
    if patch.t2 is not None:
        w2_t, w2_mode = (persist(patch.t2, dtype), persist(patch.w2_factors[0], dtype), persist(patch.w2_factors[1], dtype)), "tucker"
    else:
        w2_t, w2_mode = tuple(persist(t, dtype) for t in patch.w2_factors), ("full" if len(patch.w2_factors) == 1 else "factor")
    return f"lokr_{len(w1_t)}_{w2_mode}", w1_t + w2_t


def export_adapter_core(
    *, base_core: str | Path, adapter_source: str | Path, publisher: Any, source_profiles: Sequence[Mapping[str, Any]],
    output_path: Path | None = None, core_cache: Path | None = None, hub_cache: Path | None = None,
    staging: Path | None = None, adapter_name: str | None = None, default_scale: float = 1.0,
    weight_name: str | None = None, deployment: str | None = None, device: int = 0, form: str = "directory",
    progress: Any = None, console: Any = None,
) -> dict[str, Any]:
    """Prepare and export a signed SM87 Q4_G128/dense weight-patching adapter core bound to `base_core`."""
    if not math.isfinite(default_scale):
        raise UsageError("default_scale must be a finite float")
    if form == "packed" and output_path is None:
        raise UsageError("packed adapter export requires --output")
    if output_path is None and core_cache is None:
        raise UsageError("export-adapter requires either --output or a configured core cache")
    safetensors_path, inferred_name = resolve_adapter_checkpoint(adapter_source, hub_cache=hub_cache, filename=weight_name)
    resolved_name = (adapter_name or inferred_name).strip()
    if not resolved_name:
        raise UsageError("adapter name must be nonempty")
    patches = load_adapter_patches(safetensors_path)

    with PreparedWeightImporter.open(
        base_core, profiles=source_profiles, cache=core_cache, deployment=deployment,
        verify_payloads=False, load_payloads=False, load_ranks=True,
    ) as importer:
        if importer.tensor_parallel != 1:
            raise UsageError(f"offline adapter export supports TP=1 base cores (base core has TP={importer.tensor_parallel})")
        base_allocations, base_reservations = importer.rank_allocations(0), importer.rank_reservations(0)
        base_views = tuple(importer.rank_catalog(0).views.values())
        base_model_identity, base_core_id_hex, base_hw = importer.model_identity, importer.core_id, importer.hardware_identity or "adapter"
        if not base_allocations:
            raise PreparationError("base core metadata lacks allocation addresses; rebuild flare_heliopause")
        matched = resolve_base_views(patches, base_views, base_allocations)
        adapter_base_spans = [
            {
                "allocation": s.allocation_name, "fixed_va": s.allocation_fixed_va,
                "byte_offset": s.byte_offset, "byte_length": s.byte_length,
                "base_payload_sha256": base64.b64encode(importer.adapter_span_commitment(0, s.allocation_name, s.byte_offset, s.byte_length)).decode("ascii"),
            }
            for item in matched for s in item.base_spans
        ]

    if output_path is not None:
        destination, update_ref = Path(output_path), None
    else:
        assert core_cache is not None
        akey = _encode_adapter_cache_key(resolved_name)
        entry_id = f"{base_hw}-tp1-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"
        destination, update_ref = Path(core_cache) / "adapters" / akey / entry_id, (Path(core_cache) / "adapters" / "refs" / akey, entry_id)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    patched_weights = len(matched)
    touched_bytes = sum(s.byte_length for m in matched for s in m.base_spans)
    max_staging_elems = compute_max_staging_elems(matched)
    touched_vas = [(s.base_va, s.base_va + s.byte_length) for m in matched for s in m.base_spans]
    adapter_window = _choose_adapter_device_window(base_allocations, base_reservations, device)
    cuda_dev = torch.device("cuda", device)
    alias_guard: AliasedFixedVaGuard | None = None
    storage: CoreStorage | None = None

    with ModuleImages() as images:
        try:
            torch.cuda.set_device(device)
            torch.cuda.init()
            alias_guard = AliasedFixedVaGuard(device, touched_vas)
            try:
                storage = CoreStorage(device=device, device_window=adapter_window)
            except ValueError as exc:
                if adapter_window[0] < CoreStorage.EXTERNAL_FLOOR:
                    raise PreparationError(
                        f"installed ignition CoreStorage rejected SM87 adapter device_window "
                        f"{adapter_window[0]:#x}+{adapter_window[1]:#x} below default floor "
                        f"{CoreStorage.EXTERNAL_FLOOR:#x}; update NVIDIA/hyperflare-inference so "
                        "CoreStorage applies the SM87 EXTERNAL_FLOOR (0x900000000) before validating "
                        "explicit device_window"
                    ) from exc
                raise
            with storage:
                def _persist(src: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
                    contig = src.to(dtype=dt).contiguous()
                    dst = persistent_empty(contig.shape, dt, cuda_dev)
                    dst.copy_(contig)
                    storage.numeric_storage.record(dst)
                    return dst

                adapter_scale = _persist(torch.ones((1,), dtype=torch.float32), torch.float32)
                dense_ops: list[tuple[str, torch.Tensor, tuple[torch.Tensor, ...]]] = []
                staged_ops: list[tuple[str, str, tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]]] = []
                resources: list[Any] = [adapter_scale]
                for item in matched:
                    target_gpu = _view_tensor_at_va(item, cuda_dev)
                    op_kind, params = _materialize_patch_params(item.patch, item.dtype, _persist)
                    resources.extend(params)
                    if item.q4 is not None:
                        assert isinstance(target_gpu, tuple)
                        staged_ops.append((str(item.view["name"]), op_kind, target_gpu, params))
                    else:
                        assert isinstance(target_gpu, torch.Tensor)
                        dense_ops.append((op_kind, target_gpu, params))
                # Release host-side adapter tensors before allocating FP32 staging on unified RAM.
                del patches, matched, item

                def _apply_dense() -> None:
                    scales_by_dt: dict[torch.dtype, torch.Tensor] = {}
                    for op_kind, base_target, params in dense_ops:
                        if base_target.dtype not in scales_by_dt:
                            scales_by_dt[base_target.dtype] = adapter_scale.to(base_target.dtype)
                        base_target.addcmul_(_compute_delta(op_kind, params, base_target.shape), scales_by_dt[base_target.dtype])

                adapter_staging: torch.Tensor | None = None
                export_zero_ranges: tuple[tuple[int, int], ...] = ()
                buffers: dict[str, torch.Tensor] = {"adapter_scale": adapter_scale}
                staging_buffer_name = ""
                if max_staging_elems > 0:
                    adapter_staging, z_range, staging_pool = storage.isolated_zero_buffer((max_staging_elems,), torch.float32)
                    resources.extend((adapter_staging, staging_pool))
                    export_zero_ranges = (z_range,)
                    buffers["adapter_staging"] = adapter_staging
                    staging_buffer_name = "adapter_staging"

                def _stage_view(qs_t: torch.Tensor) -> torch.Tensor:
                    assert adapter_staging is not None
                    out_f, in_f = int(qs_t.shape[0]), int(qs_t.shape[1]) * 2
                    return adapter_staging[: out_f * in_f].view(out_f, in_f)

                capture_stream = torch.cuda.Stream(device=cuda_dev)
                graphs: dict[str, torch.cuda.CUDAGraph] = {}
                signatures: dict[str, GraphSignature] = {}
                patch_targets: dict[str, str] = {}

                def _reset_graphs() -> None:
                    if graphs:
                        reset_captured_graphs(graphs, drain_device=device)
                        graphs.clear()

                def _capture(name: str, kind: str, inputs: tuple[str, ...], fn: Callable[[], None], target: str | None = None) -> None:
                    g = torch.cuda.CUDAGraph(keep_graph=True)
                    with torch.cuda.graph(g, pool=storage.graph_pool.id, stream=capture_stream):
                        fn()
                    g.instantiate()
                    graphs[name] = g
                    signatures[name] = GraphSignature(kind=kind, batch_capacity=1, token_capacity=1, inputs=inputs)
                    if target is not None:
                        patch_targets[name] = target

                try:
                    with torch.no_grad():
                        with torch.cuda.stream(capture_stream):
                            with torch.cuda.use_mem_pool(storage.warmup_pool()):
                                if dense_ops:
                                    _apply_dense()
                                for target_key, op_kind, (qs_t, sc_t), params in staged_ops:
                                    st = _stage_view(qs_t)
                                    _q4_g128_begin_to_staging(qs_t, sc_t, st)
                                    st.addcmul_(_compute_delta(op_kind, params), adapter_scale)
                                    _q4_g128_commit_from_staging(st, qs_t, sc_t, seed=_q4_commit_seed(target_key))
                        capture_stream.synchronize()
                        torch.cuda.synchronize(device)
                        if dense_ops:
                            _capture("patch_accumulate", "patch_accumulate", ("adapter_scale",), _apply_dense)
                        for idx, (target_key, op_kind, (qs_t, sc_t), params) in enumerate(staged_ops):
                            st = _stage_view(qs_t)
                            _capture(f"patch_begin_{idx}", "patch_begin", (), lambda q=qs_t, s=sc_t, b=st: _q4_g128_begin_to_staging(q, s, b), target_key)
                            _capture(f"patch_accumulate_{idx}", "patch_accumulate", ("adapter_scale",), lambda ok=op_kind, pr=params, b=st: b.addcmul_(_compute_delta(ok, pr), adapter_scale), target_key)
                            _capture(f"patch_commit_{idx}", "patch_commit", (), lambda q=qs_t, s=sc_t, b=st, tk=target_key: _q4_g128_commit_from_staging(b, q, s, seed=_q4_commit_seed(tk)), target_key)
                        torch.cuda.synchronize(device)

                    class _AdapterPreparedExecution(PreparedExecution):
                        closed: bool = False

                        def close(self) -> None:
                            if self.closed:
                                return
                            _reset_graphs()
                            self._graphs = MappingProxyType({})
                            self._buffers = MappingProxyType({})
                            self._resources = ()
                            if alias_guard is not None:
                                alias_guard.close()
                            self.closed = True

                    prepared = _AdapterPreparedExecution(
                        device=device, graphs=graphs, buffers=buffers, signatures=signatures, max_active=1,
                        resources=tuple(resources),
                        export_zero_ranges=export_zero_ranges, export_excluded_external_ranges=alias_guard.reservation_ranges,
                    )
                    prepared.server_config = build_adapter_server_config(
                        adapter_name=resolved_name, base_model_identity=base_model_identity, base_core_id_hex=base_core_id_hex,
                        default_scale=default_scale, signatures=signatures, patch_targets=patch_targets,
                        adapter_base_spans=adapter_base_spans, staging_buffer_name=staging_buffer_name,
                    )
                    prepared.core_data = None
                    prepared.rebuild_weights = None
                    with export_options(core_cache):
                        export_result = export_core(
                            prepared, images, storage, destination, options={}, publisher=publisher,
                            progress=progress, console=console, staging=staging, form=form, use_cache=False,
                        )
                except BaseException:
                    _reset_graphs()
                    raise
        finally:
            if alias_guard is not None:
                alias_guard.close()
            if storage is not None:
                storage.close()

    if update_ref is not None:
        ref_path, entry_id = update_ref
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ref_path.parent / f".{ref_path.name}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{entry_id}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, ref_path)
    return {
        "adapter_name": resolved_name, "base_model_identity": base_model_identity, "base_core_id": base_core_id_hex,
        "path": str(destination), "patched_weights": patched_weights,
        "touched_bytes": touched_bytes, "form": export_result.form,
    }


def cli_export_adapter(args) -> int:
    """CLI handler for `ignition-jetson export-adapter`."""
    from ignition.cli.config import Configuration
    from ignition.cli.publishing import public_profiles
    from ignition.cli.serve import signing_publisher

    cfg = Configuration.load(args.config)
    res = export_adapter_core(
        base_core=args.base_core, adapter_source=args.adapter, publisher=signing_publisher(cfg, args),
        source_profiles=public_profiles(args, cfg), output_path=args.output,
        core_cache=cfg.directory("core_cache"), hub_cache=cfg.directory("hub_cache"),
        staging=cfg.directory("export_staging"), adapter_name=args.name, default_scale=args.default_scale,
        weight_name=args.weight_name, deployment=args.deployment, device=args.gpu, form=args.form,
    )
    print(f"Exported adapter '{res['adapter_name']}' -> {res['path']} ({res['patched_weights']} weights, {res['touched_bytes'] / (1024 * 1024):.2f} MiB touched)")
    return 0
