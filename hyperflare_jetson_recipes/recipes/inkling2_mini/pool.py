# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Device-resident continuation state (local K4V8 KV rings + sconv histories) and global K4V8 KV pages."""

from __future__ import annotations

from dataclasses import dataclass
import torch

from ignition.components.state import StateLayout, StateStorage
from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from hyperflare_jetson_recipes.components.fa2_sm87 import k4v8_layer_bytes

from .config import DEFAULT_PREFILL_CHUNK, Inkling2MiniConfig, PAGE_TOKENS

KV_MODES = ("k4v8", "k4v4")
DRAFT_KV_MODES = ("paged", "swa_ring", "ring_all")
DEFAULT_DRAFT_GLOBAL_RING_LEN = 2048


def k4v4_layer_bytes(page_size: int, num_kv_heads: int, head_dim: int) -> int:
    """Byte footprint of one K4V4 layer in a packed uint8 buffer (K4 + K_sf + V4 + V_sf)."""
    q4_plane = page_size * num_kv_heads * (head_dim // 2)
    sf_plane = page_size * num_kv_heads * (head_dim // 16)
    return 2 * (q4_plane + sf_plane)


def trunk_kv_layer_bytes(page_size: int, num_kv_heads: int, head_dim: int, *, kv_mode: str = "k4v8") -> int:
    """Byte footprint of one trunk KV layer under ``kv_mode`` ('k4v8' or 'k4v4')."""
    if kv_mode == "k4v8":
        return k4v8_layer_bytes(page_size, num_kv_heads, head_dim)
    if kv_mode == "k4v4":
        return k4v4_layer_bytes(page_size, num_kv_heads, head_dim)
    raise ValueError(f"Unsupported kv_mode {kv_mode!r}; expected one of {KV_MODES}")


@dataclass(frozen=True)
class DraftKVLayout:
    """Partition of DSpark layers between global KV pages and per-request continuation rings."""

    mode: str
    paged_layers: tuple[int, ...] = ()
    ring_local_layers: tuple[int, ...] = ()
    ring_local_len: int = 0
    ring_global_layers: tuple[int, ...] = ()
    ring_global_len: int = 0

    @property
    def ring_local_pages(self) -> int:
        return self.ring_local_len // PAGE_TOKENS

    @property
    def ring_global_pages(self) -> int:
        return self.ring_global_len // PAGE_TOKENS


def draft_kv_layout(
    config: Inkling2MiniConfig,
    *,
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    dspark: bool = False,
    draft_kv_mode: str = "paged",
    draft_global_ring_len: int = DEFAULT_DRAFT_GLOBAL_RING_LEN,
) -> DraftKVLayout:
    """Resolve DSpark KV placement across global KV pages and continuation ring buffers."""
    if draft_kv_mode not in DRAFT_KV_MODES:
        raise ValueError(f"Unsupported draft_kv_mode {draft_kv_mode!r}; expected one of {DRAFT_KV_MODES}")
    if not dspark:
        return DraftKVLayout(mode=draft_kv_mode)
    if config.draft is None:
        raise ValueError("DSpark KV layout requires loaded DraftConfig")
    dc = config.draft
    all_layers = tuple(range(dc.num_layers))
    if draft_kv_mode == "paged":
        return DraftKVLayout(mode=draft_kv_mode, paged_layers=all_layers)

    local_layers = tuple(i for i in all_layers if i in dc.local_layers)
    global_layers = tuple(i for i in all_layers if i not in dc.local_layers)
    # DSpark reads the local ring only after prefill has committed its final window.
    min_chunk_aligned = ((prefill_chunk + PAGE_TOKENS - 1) // PAGE_TOKENS) * PAGE_TOKENS
    ring_local_len = dc.sliding_window
    if ring_local_len % PAGE_TOKENS != 0:
        ring_local_len = ((ring_local_len + PAGE_TOKENS - 1) // PAGE_TOKENS) * PAGE_TOKENS

    if draft_kv_mode == "swa_ring":
        return DraftKVLayout(
            mode=draft_kv_mode,
            paged_layers=global_layers,
            ring_local_layers=local_layers,
            ring_local_len=ring_local_len,
        )

    if draft_global_ring_len <= 0 or draft_global_ring_len % PAGE_TOKENS != 0:
        raise ValueError(f"draft_global_ring_len must be a positive multiple of {PAGE_TOKENS}, got {draft_global_ring_len}")
    ring_global_len = max(int(draft_global_ring_len), ring_local_len, min_chunk_aligned)
    return DraftKVLayout(
        mode=draft_kv_mode,
        paged_layers=(),
        ring_local_layers=local_layers,
        ring_local_len=ring_local_len,
        ring_global_layers=global_layers,
        ring_global_len=ring_global_len,
    )


def _k4v8_codec_fields(
    buffer: str,
    base_offset: int,
    n_layers: int,
    seq_tokens: int,
    num_kv_heads: int,
    head_dim: int,
) -> list[dict[str, int | str]]:
    """Emit per-plane CodecFields (K4=BYTES, KSF=BYTES, FP8-V=FP8_PAGE_512) for packed K4V8 layers."""
    k_plane = seq_tokens * num_kv_heads * (head_dim // 2)
    ksf_plane = seq_tokens * num_kv_heads * (head_dim // 16)
    v_plane = seq_tokens * num_kv_heads * head_dim
    layer_bytes = k_plane + ksf_plane + v_plane
    fp8 = c.CodecEncoding.FP8_PAGE_512
    v_enc = (
        fp8
        if (v_plane % fp8.block_bytes) == 0
        and ((base_offset + k_plane + ksf_plane) % fp8.offset_alignment) == 0
        and (layer_bytes % fp8.offset_alignment) == 0
        else c.CodecEncoding.BYTES
    )
    fields: list[dict[str, int | str]] = []
    for i in range(n_layers):
        off = base_offset + i * layer_bytes
        fields.append(dict(buffer=buffer, offset=off, length=k_plane, encoding=int(c.CodecEncoding.BYTES)))
        fields.append(dict(buffer=buffer, offset=off + k_plane, length=ksf_plane, encoding=int(c.CodecEncoding.BYTES)))
        fields.append(dict(buffer=buffer, offset=off + k_plane + ksf_plane, length=v_plane, encoding=int(v_enc)))
    return fields


def _k4v4_codec_fields(
    buffer: str,
    base_offset: int,
    n_layers: int,
    seq_tokens: int,
    num_kv_heads: int,
    head_dim: int,
) -> list[dict[str, int | str]]:
    """Emit per-plane CodecFields (K4=BYTES, KSF=BYTES, V4=BYTES, VSF=BYTES) for packed K4V4 layers."""
    k_plane = seq_tokens * num_kv_heads * (head_dim // 2)
    ksf_plane = seq_tokens * num_kv_heads * (head_dim // 16)
    v_plane = seq_tokens * num_kv_heads * (head_dim // 2)
    vsf_plane = seq_tokens * num_kv_heads * (head_dim // 16)
    layer_bytes = k_plane + ksf_plane + v_plane + vsf_plane
    b_enc = int(c.CodecEncoding.BYTES)
    fields: list[dict[str, int | str]] = []
    for i in range(n_layers):
        off = base_offset + i * layer_bytes
        fields.append(dict(buffer=buffer, offset=off, length=k_plane, encoding=b_enc))
        fields.append(dict(buffer=buffer, offset=off + k_plane, length=ksf_plane, encoding=b_enc))
        fields.append(dict(buffer=buffer, offset=off + k_plane + ksf_plane, length=v_plane, encoding=b_enc))
        fields.append(dict(buffer=buffer, offset=off + k_plane + ksf_plane + v_plane, length=vsf_plane, encoding=b_enc))
    return fields


def page_specs(
    config: Inkling2MiniConfig,
    *,
    kv_mode: str = "k4v8",
    dspark: bool = False,
    draft_kv_mode: str = "paged",
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    draft_global_ring_len: int = DEFAULT_DRAFT_GLOBAL_RING_LEN,
):
    """Yield global K4V8/K4V4 KV for all 8 trunk global visits, plus optional paged K4V8 DSpark draft KV."""
    trunk_layer_bytes = trunk_kv_layer_bytes(PAGE_TOKENS, config.num_kv_heads, config.head_dim, kv_mode=kv_mode)
    yield "global_kv", (config.num_global_visits * trunk_layer_bytes,)
    if dspark:
        dl = draft_kv_layout(
            config,
            prefill_chunk=prefill_chunk,
            dspark=True,
            draft_kv_mode=draft_kv_mode,
            draft_global_ring_len=draft_global_ring_len,
        )
        if dl.paged_layers:
            assert config.draft is not None
            dc = config.draft
            draft_layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, dc.num_kv_heads, dc.head_dim)
            yield "draft_kv", (len(dl.paged_layers) * draft_layer_bytes,)


def page_bytes(
    config: Inkling2MiniConfig,
    *,
    kv_mode: str = "k4v8",
    dspark: bool = False,
    draft_kv_mode: str = "paged",
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    draft_global_ring_len: int = DEFAULT_DRAFT_GLOBAL_RING_LEN,
) -> int:
    return sum(
        shape[0]
        for _, shape in page_specs(
            config,
            kv_mode=kv_mode,
            dspark=dspark,
            draft_kv_mode=draft_kv_mode,
            prefill_chunk=prefill_chunk,
            draft_global_ring_len=draft_global_ring_len,
        )
    )


def continuation_layout(
    config: Inkling2MiniConfig,
    *,
    kv_mode: str = "k4v8",
    prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
    dspark: bool = False,
    draft_kv_mode: str = "paged",
    draft_global_ring_len: int = DEFAULT_DRAFT_GLOBAL_RING_LEN,
) -> StateLayout:
    """Per-request continuation state: 40 local K4V8/K4V4 KV rings, 48x4 sconv histories, partial pages, optional DSpark rings & RNN context."""
    ring_len = config.ring_len(prefill_chunk)
    n_visits = len(config.visits)
    n_local = config.num_local_visits
    kv_width = config.num_kv_heads * config.head_dim
    hist_len = config.sconv_kernel_size - 1
    local_layer_bytes = trunk_kv_layer_bytes(ring_len, config.num_kv_heads, config.head_dim, kv_mode=kv_mode)

    regions = [
        ("local_kv", (n_local, local_layer_bytes), torch.uint8),
        ("kv_sconv", (n_visits, 2, hist_len, kv_width), torch.bfloat16),
        ("out_sconv", (n_visits, 2, hist_len, config.hidden), torch.bfloat16),
    ]
    if dspark:
        dl = draft_kv_layout(
            config,
            prefill_chunk=prefill_chunk,
            dspark=True,
            draft_kv_mode=draft_kv_mode,
            draft_global_ring_len=draft_global_ring_len,
        )
        assert config.draft is not None
        dc = config.draft
        draft_page_bytes = k4v8_layer_bytes(PAGE_TOKENS, dc.num_kv_heads, dc.head_dim)
        if dl.ring_local_layers:
            regions.append(("draft_local_kv", (len(dl.ring_local_layers), dl.ring_local_pages, draft_page_bytes), torch.uint8))
        if dl.ring_global_layers:
            regions.append(("draft_global_kv", (len(dl.ring_global_layers), dl.ring_global_pages, draft_page_bytes), torch.uint8))
        regions.append(("draft_rnn_context", (config.hidden,), torch.bfloat16))
    for name, shape in page_specs(
        config,
        kv_mode=kv_mode,
        dspark=dspark,
        draft_kv_mode=draft_kv_mode,
        prefill_chunk=prefill_chunk,
        draft_global_ring_len=draft_global_ring_len,
    ):
        regions.append((name, shape, torch.uint8))
    regions.extend((
        ("last_hidden", (config.hidden,), torch.bfloat16),
        ("consumed_tokens", (1,), torch.int64),
    ))
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    pages: dict[str, torch.Tensor]
    config: Inkling2MiniConfig
    ring_len: int
    visit_to_global: tuple[int, ...]
    visit_to_local: tuple[int, ...]
    kv_mode: str = "k4v8"
    dspark: bool = False
    draft_kv: DraftKVLayout = DraftKVLayout(mode="paged")

    @classmethod
    def for_model(
        cls,
        config: Inkling2MiniConfig,
        slots: int,
        pages: int,
        device: torch.device,
        *,
        kv_mode: str = "k4v8",
        prefill_chunk: int = DEFAULT_PREFILL_CHUNK,
        dspark: bool = False,
        draft_kv_mode: str = "paged",
        draft_global_ring_len: int = DEFAULT_DRAFT_GLOBAL_RING_LEN,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
    ) -> ContinuationPool:
        if kv_mode not in KV_MODES:
            raise ValueError(f"Unsupported kv_mode {kv_mode!r}; expected one of {KV_MODES}")
        dl = draft_kv_layout(
            config,
            prefill_chunk=prefill_chunk,
            dspark=dspark,
            draft_kv_mode=draft_kv_mode,
            draft_global_ring_len=draft_global_ring_len,
        )
        layout = continuation_layout(
            config,
            kv_mode=kv_mode,
            prefill_chunk=prefill_chunk,
            dspark=dspark,
            draft_kv_mode=draft_kv_mode,
            draft_global_ring_len=draft_global_ring_len,
        )
        maximum = pages if storage is None else maximum_pages
        backing = StateStorage.allocate(
            layout, slots, device, storage=storage, maximum_slots=maximum_rows, backed_slots=backed_slots
        )
        regions = {}
        for name, shape in page_specs(
            config,
            kv_mode=kv_mode,
            dspark=dspark,
            draft_kv_mode=draft_kv_mode,
            prefill_chunk=prefill_chunk,
            draft_global_ring_len=draft_global_ring_len,
        ):
            regions[name] = (
                torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
                if storage is None
                else storage.device_allocate(
                    name, (maximum, *shape), torch.uint8, group="KV_PAGES", maximum=maximum, units=pages
                )
            )
        backing.memory_capacity[1] = pages

        v2g, v2l = [], []
        g_idx = l_idx = 0
        for phys, _ in config.visits:
            if config.is_local(phys):
                v2g.append(-1)
                v2l.append(l_idx)
                l_idx += 1
            else:
                v2g.append(g_idx)
                v2l.append(-1)
                g_idx += 1
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            regions,
            config=config,
            ring_len=config.ring_len(prefill_chunk),
            visit_to_global=tuple(v2g),
            visit_to_local=tuple(v2l),
            kv_mode=kv_mode,
            dspark=dspark,
            draft_kv=dl,
        )

    @property
    def last_hidden(self) -> torch.Tensor:
        return self.region("last_hidden")

    @property
    def draft_rnn_context(self) -> torch.Tensor:
        return self.region("draft_rnn_context")

    @property
    def draft_local_kv(self) -> torch.Tensor:
        return self.region("draft_local_kv")

    @property
    def draft_global_kv(self) -> torch.Tensor:
        return self.region("draft_global_kv")

    def partial_pages(self):
        return tuple(self.pages.items())

    def draft_pages(self):
        return ()

    def kv_caches(self, visit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return (k_cache, ksf_cache, v_cache, ring_len) for logical visit in K4V8 mode (ring_len=0 for global paged)."""
        if self.kv_mode != "k4v8":
            raise ValueError(f"kv_caches requires kv_mode='k4v8', got {self.kv_mode!r}; use kv_caches_k4v4")
        Hkv = self.config.num_kv_heads
        D = self.config.head_dim
        g_idx = self.visit_to_global[visit]
        if g_idx >= 0:
            layer_bytes = k4v8_layer_bytes(PAGE_TOKENS, Hkv, D)
            k_plane = PAGE_TOKENS * Hkv * (D // 2)
            ksf_plane = PAGE_TOKENS * Hkv * (D // 16)
            v = self.pages["global_kv"].view(-1, self.config.num_global_visits, layer_bytes)[:, g_idx]
            k = v[:, :k_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 2))
            ksf = v[:, k_plane : k_plane + ksf_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 16))
            vv = v[:, k_plane + ksf_plane :].unflatten(1, (PAGE_TOKENS, Hkv, D))
            return k, ksf, vv, 0
        l_idx = self.visit_to_local[visit]
        k_plane = self.ring_len * Hkv * (D // 2)
        ksf_plane = self.ring_len * Hkv * (D // 16)
        v = self.region("local_kv")[:, l_idx]
        k = v[:, :k_plane].unflatten(1, (self.ring_len, Hkv, D // 2))
        ksf = v[:, k_plane : k_plane + ksf_plane].unflatten(1, (self.ring_len, Hkv, D // 16))
        vv = v[:, k_plane + ksf_plane :].unflatten(1, (self.ring_len, Hkv, D))
        return k, ksf, vv, self.ring_len

    def kv_caches_k4v4(self, visit: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Return (k_cache, ksf_cache, v_cache, vsf_cache, ring_len) for logical visit in K4V4 mode."""
        if self.kv_mode != "k4v4":
            raise ValueError(f"kv_caches_k4v4 requires kv_mode='k4v4', got {self.kv_mode!r}")
        Hkv = self.config.num_kv_heads
        D = self.config.head_dim
        g_idx = self.visit_to_global[visit]
        if g_idx >= 0:
            layer_bytes = k4v4_layer_bytes(PAGE_TOKENS, Hkv, D)
            q4_plane = PAGE_TOKENS * Hkv * (D // 2)
            sf_plane = PAGE_TOKENS * Hkv * (D // 16)
            v = self.pages["global_kv"].view(-1, self.config.num_global_visits, layer_bytes)[:, g_idx]
            k = v[:, :q4_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 2))
            ksf = v[:, q4_plane : q4_plane + sf_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 16))
            v4 = v[:, q4_plane + sf_plane : 2 * q4_plane + sf_plane].unflatten(1, (PAGE_TOKENS, Hkv, D // 2))
            vsf = v[:, 2 * q4_plane + sf_plane :].unflatten(1, (PAGE_TOKENS, Hkv, D // 16))
            return k, ksf, v4, vsf, 0
        l_idx = self.visit_to_local[visit]
        q4_plane = self.ring_len * Hkv * (D // 2)
        sf_plane = self.ring_len * Hkv * (D // 16)
        v = self.region("local_kv")[:, l_idx]
        k = v[:, :q4_plane].unflatten(1, (self.ring_len, Hkv, D // 2))
        ksf = v[:, q4_plane : q4_plane + sf_plane].unflatten(1, (self.ring_len, Hkv, D // 16))
        v4 = v[:, q4_plane + sf_plane : 2 * q4_plane + sf_plane].unflatten(1, (self.ring_len, Hkv, D // 2))
        vsf = v[:, 2 * q4_plane + sf_plane :].unflatten(1, (self.ring_len, Hkv, D // 16))
        return k, ksf, v4, vsf, self.ring_len

    def kv_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self.region("kv_sconv")
        return buf[:, visit, 0], buf[:, visit, 1]

    def out_sconv_histories(self, visit: int) -> tuple[torch.Tensor, torch.Tensor]:
        buf = self.region("out_sconv")
        return buf[:, visit, 0], buf[:, visit, 1]

    def codec_layout(self, regions, buffers) -> dict:
        """Declare lossless ZKV1/GKV1 CodecLayout separating K4, KSF, FP8-V/V4+VSF, and BF16 sconv planes."""
        cfg = self.config
        trunk_mode = getattr(self, "kv_mode", "k4v8")
        trunk_fields_fn = _k4v4_codec_fields if trunk_mode == "k4v4" else _k4v8_codec_fields
        dl = getattr(self, "draft_kv", None)
        if dl is None and cfg.draft is not None:
            dl = DraftKVLayout(mode="paged", paged_layers=tuple(range(cfg.draft.num_layers)))
        fields: list[dict[str, int | str]] = []
        for r in sorted(self.layout.regions, key=lambda item: item.offset):
            if r.name == "local_kv":
                fields.extend(trunk_fields_fn(
                    "state_pool", int(r.offset), cfg.num_local_visits, self.ring_len, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif r.name == "global_kv":
                fields.extend(trunk_fields_fn(
                    "state_pool", int(r.offset), cfg.num_global_visits, PAGE_TOKENS, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif r.name == "draft_kv" and cfg.draft is not None:
                dc = cfg.draft
                n_paged = len(dl.paged_layers) if dl is not None and dl.paged_layers else dc.num_layers
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), n_paged, PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            elif r.name == "draft_local_kv" and cfg.draft is not None and dl is not None:
                dc = cfg.draft
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), len(dl.ring_local_layers) * dl.ring_local_pages,
                    PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            elif r.name == "draft_global_kv" and cfg.draft is not None and dl is not None:
                dc = cfg.draft
                fields.extend(_k4v8_codec_fields(
                    "state_pool", int(r.offset), len(dl.ring_global_layers) * dl.ring_global_pages,
                    PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            else:
                enc = c.default_field_encoding(r.name, r.dtype, r.shape)
                fields.append(dict(buffer="state_pool", offset=int(r.offset), length=int(r.nbytes), encoding=int(enc)))

        for region in regions:
            if region.get("kind") == p.CONTINUATION_STATE:
                continue
            name = region["storage"]["buffer"]
            if name == "cache.global_kv":
                fields.extend(trunk_fields_fn(
                    name, 0, cfg.num_global_visits, PAGE_TOKENS, cfg.num_kv_heads, cfg.head_dim,
                ))
            elif name == "cache.draft_kv" and cfg.draft is not None:
                dc = cfg.draft
                n_paged = len(dl.paged_layers) if dl is not None and dl.paged_layers else dc.num_layers
                fields.extend(_k4v8_codec_fields(
                    name, 0, n_paged, PAGE_TOKENS, dc.num_kv_heads, dc.head_dim,
                ))
            else:
                tensor = buffers[name]
                enc = c.default_field_encoding(name, tensor.dtype, tensor.shape[1:])
                fields.append(dict(buffer=name, offset=0, length=int(tensor[0].numel() * tensor.element_size()), encoding=int(enc)))
        return dict(revision=1, fields=fields)

    def clear_for_preparation(self) -> None:
        self.backing[: int(self.memory_capacity[0].item())].zero_()
        count = int(self.memory_capacity[1].item())
        for value in self.pages.values():
            value[:count].zero_()
