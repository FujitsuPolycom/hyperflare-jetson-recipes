# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Native disk-backed Q4_0 embedding table via Helios IDENTITY + NVFP4_E4M3_GLOBAL EngramTable.

For Inkling-2-Mini (H = 2304, V = 200,058):
  - Q4_0 packed nibbles: 2304 / 2 = 1152 bytes/row (219.79 MiB)
  - Q4_0 FP16 scales:    2304 / 32 * 2 = 144 bytes/row (27.47 MiB)
This matches Helios's unmodified `EngramTable.Encoding.NVFP4_E4M3_GLOBAL` byte geometry
(`row_bytes = H / 2 = 1152`, `scale_bytes = H / 16 = 144`, `scale_block = 16`,
`global_scale = 1.0`, `Method.IDENTITY`, `heads = 1`) as pure opaque byte transport.
Once Helios stages the requested rows into device staging buffers and signals the external
readiness event, the existing SM87 `q4_0_embedding` kernel dequantizes staged rows with
bit-exact (`max_abs_diff = 0.0`) parity to a GPU-resident `Q4Weight` embedding table.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from pathlib import Path
import shutil
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover
    from ignition.components.readiness import PreparedReadinessWait, ReadinessTimings

# Matches flare.runtime.EngramTable.Encoding.NVFP4_E4M3_GLOBAL and EngramHash.Method.IDENTITY.
ENCODING_NVFP4_E4M3_GLOBAL = 2
METHOD_IDENTITY = 3


def q4_0_embed_row_bytes(hidden_size: int) -> tuple[int, int]:
    """Return (qs_row_bytes, scales_row_bytes) for Q4_0 and validate NVFP4_E4M3_GLOBAL transport match."""
    if hidden_size <= 0 or hidden_size % 32 != 0:
        raise ValueError(f"Q4_0 disk embedding requires hidden_size divisible by 32, got {hidden_size}")
    qs_row_bytes = hidden_size // 2
    scales_row_bytes = (hidden_size // 32) * 2
    # Helios NVFP4_E4M3_GLOBAL requires scale_bytes == embedding_width / 16; (H/32)*2 == H/16 identically.
    assert scales_row_bytes == hidden_size // 16
    return qs_row_bytes, scales_row_bytes


@dataclass
class DiskQ4EmbedCoreData:
    """Export-time backing files and Helios EngramTable metadata for disk-backed Q4_0 embed."""

    temp_dir: Path
    qs_path: Path
    scales_path: Path
    vocab_size: int
    hidden_size: int
    qs_nbytes: int
    scales_nbytes: int

    def __post_init__(self) -> None:
        atexit.register(self.close)

    def export_metadata(self, stage_names: tuple[str, ...]) -> dict:
        """Build Helios `ModelIndex.engram` dict compatible with unmodified Core."""
        tables = []
        for layer_idx, prefix in enumerate(stage_names):
            tables.append({
                "layer": int(layer_idx),
                "rows": int(self.vocab_size),
                "embedding_width": int(self.hidden_size),
                "scale_block": 16,
                "weights": [{"path": str(self.qs_path), "offset": 0, "nbytes": int(self.qs_nbytes)}],
                "scales": [{"path": str(self.scales_path), "offset": 0, "nbytes": int(self.scales_nbytes)}],
                "hash": {"method": METHOD_IDENTITY},
                "weight_buffer": f"{prefix}_qs",
                "scale_buffer": f"{prefix}_scales",
                "hash_buffer": f"{prefix}_ids",
                "request_buffer": f"{prefix}_requests",
                "ready_event": f"{prefix}_ready",
                "encoding": ENCODING_NVFP4_E4M3_GLOBAL,
                "global_scale": 1.0,
            })
        return {
            "token_map": [],
            "pad_token_id": 0,
            "compressed_vocabulary": int(self.vocab_size),
            "tables": tables,
        }

    def resident_catalog(self, stage_names: tuple[str, ...]) -> dict:
        """Build preparation-time `PreparedTables` catalog for `ignition debug-serve`."""
        qs_row_bytes, scales_row_bytes = q4_0_embed_row_bytes(self.hidden_size)
        tables = []
        for prefix in stage_names:
            tables.append({
                "heads": 1,
                "weights": f"{prefix}_qs",
                "scales": f"{prefix}_scales",
                "hashes": f"{prefix}_ids",
                "request": f"{prefix}_requests",
                "event": f"{prefix}_ready",
                "planes": [
                    {
                        "row_bytes": qs_row_bytes,
                        "segments": [{"path": str(self.qs_path), "offset": 0, "nbytes": int(self.qs_nbytes)}],
                    },
                    {
                        "row_bytes": scales_row_bytes,
                        "segments": [{"path": str(self.scales_path), "offset": 0, "nbytes": int(self.scales_nbytes)}],
                    },
                ],
            })
        return {
            "vocabulary": int(self.vocab_size),
            "tables": tables,
        }

    def close(self) -> None:
        try:
            shutil.rmtree(self.temp_dir, ignore_errors=True)
        except OSError:
            pass


@dataclass
class DiskQ4EmbedStage:
    """One asynchronous Helios EngramTable staging channel for Q4_0 token embeddings."""

    prefix: str
    vocab_size: int
    hidden_size: int
    max_tokens: int
    staged_qs: torch.Tensor        # uint8 [max_tokens, H // 2]
    staged_scales: torch.Tensor    # uint8 [max_tokens, H // 16]
    hashes: torch.Tensor           # int64 [max_tokens, 1]
    mailbox_owner: object          # MappedHost allocation owner (or Tensor fallback)
    mailbox: torch.Tensor          # int64 [max_tokens + 1] device view
    ready: object                  # torch.cuda.Event(external=True)
    timings: ReadinessTimings
    wait: PreparedReadinessWait
    interval: int

    @classmethod
    def allocate(
        cls,
        prefix: str,
        vocab_size: int,
        hidden_size: int,
        max_tokens: int,
        device: torch.device,
        *,
        timings: ReadinessTimings,
        interval: int,
        host_allocator=None,
    ) -> DiskQ4EmbedStage:
        from ignition.components.readiness import PreparedReadinessWait

        qs_row_bytes, scales_row_bytes = q4_0_embed_row_bytes(hidden_size)
        staged_qs = torch.zeros((max_tokens, qs_row_bytes), dtype=torch.uint8, device=device)
        staged_scales = torch.zeros((max_tokens, scales_row_bytes), dtype=torch.uint8, device=device)
        hashes = torch.full((max_tokens, 1), -1, dtype=torch.int64, device=device)
        if host_allocator is not None:
            mailbox_owner = host_allocator(f"{prefix}_requests", (max_tokens + 1,), torch.int64)
            mailbox_owner.host_view.zero_()
            mailbox = mailbox_owner.device_view
        else:
            mailbox_owner = torch.zeros((max_tokens + 1,), dtype=torch.int64, device=device)
            mailbox = mailbox_owner
        ready = torch.cuda.Event(external=True)
        ready.record(torch.cuda.current_stream(device))
        wait = PreparedReadinessWait(timings, interval)
        return cls(
            prefix=prefix,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_tokens=max_tokens,
            staged_qs=staged_qs,
            staged_scales=staged_scales,
            hashes=hashes,
            mailbox_owner=mailbox_owner,
            mailbox=mailbox,
            ready=ready,
            timings=timings,
            wait=wait,
            interval=interval,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {
            f"{self.prefix}_qs": self.staged_qs,
            f"{self.prefix}_scales": self.staged_scales,
            f"{self.prefix}_ids": self.hashes,
            f"{self.prefix}_requests": self.mailbox,
        }

    def events(self) -> dict[str, int]:
        return {f"{self.prefix}_ready": int(self.ready.cuda_event)}

    def publish(self, token_ids: torch.Tensor, *, sequence: torch.Tensor, total_rows: int) -> None:
        """Sanitize and publish exactly `total_rows` row IDs to this stage's MappedHost mailbox."""
        from ignition.components.ngram_delivery import publish_requests

        flat = token_ids.reshape(-1).to(torch.int64)
        valid = (flat >= 0) & (flat < self.vocab_size)
        safe = torch.where(valid, flat, -1)
        if safe.numel() < total_rows:
            pad = torch.full((total_rows - safe.numel(),), -1, dtype=torch.int64, device=safe.device)
            safe = torch.cat((safe, pad), dim=0)
        elif safe.numel() > total_rows:
            safe = safe[:total_rows]
        publish_requests(safe.contiguous(), self.mailbox, sequence)

    def publish_noop(self, *, sequence: torch.Tensor, total_rows: int) -> None:
        """Publish all `-1` padding rows so Helios performs 0 disk reads and signals readiness immediately."""
        from ignition.components.ngram_delivery import publish_requests

        empty_ids = torch.full((total_rows,), -1, dtype=torch.int64, device=self.staged_qs.device)
        publish_requests(empty_ids, self.mailbox, sequence)

    def wait_ready(self) -> None:
        from ignition.components.readiness import wait_for_readiness

        barrier_in, barrier_out = self.wait.operands(self.staged_qs)
        wait_for_readiness(
            self.staged_qs,
            self.ready.cuda_event,
            self.timings.timestamps,
            self.timings.frame,
            self.interval,
            barrier_in,
            barrier_out,
            self.wait.handle,
        )

    def dequant(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Dequantize staged Q4_0 rows into BF16 using the exact same SM87 kernel as resident embed."""
        from .pq2_q8_linear import q4_0_embedding

        flat = token_ids.reshape(-1).to(torch.int64)
        n = int(flat.numel())
        valid = (flat >= 0) & (flat < self.vocab_size)
        row_idx = torch.where(valid, torch.arange(n, dtype=torch.int32, device=flat.device), -1)
        qs_slice = self.staged_qs[:n].contiguous().view(torch.int32).reshape(-1)
        sc_slice = self.staged_scales[:n].contiguous().view(torch.float16).reshape(-1)
        out = q4_0_embedding(qs_slice, sc_slice, row_idx, vocab_size=n, hidden_size=self.hidden_size)
        return out.view(*token_ids.shape, self.hidden_size)


@dataclass
class DiskQ4EmbedState:
    """Two-stage (or single-stage non-DSpark) disk-backed Q4_0 embedding coordinator."""

    stage0: DiskQ4EmbedStage
    stage1: DiskQ4EmbedStage | None
    timings: ReadinessTimings
    core_data: DiskQ4EmbedCoreData | None = None

    @classmethod
    def allocate(
        cls,
        vocab_size: int,
        hidden_size: int,
        max_tokens: int,
        device: torch.device,
        *,
        frame: torch.Tensor,
        dspark: bool,
        host_allocator=None,
        core_data: DiskQ4EmbedCoreData | None = None,
    ) -> DiskQ4EmbedState:
        from ignition.components.readiness import ReadinessTimings

        n_stages = 2 if dspark else 1
        timings = ReadinessTimings.allocate(frame, n_stages)
        stage0 = DiskQ4EmbedStage.allocate(
            "embed_stage0",
            vocab_size,
            hidden_size,
            max_tokens,
            device,
            timings=timings,
            interval=0,
            host_allocator=host_allocator,
        )
        stage1 = (
            DiskQ4EmbedStage.allocate(
                "embed_stage1",
                vocab_size,
                hidden_size,
                max_tokens,
                device,
                timings=timings,
                interval=1,
                host_allocator=host_allocator,
            )
            if dspark
            else None
        )
        return cls(stage0=stage0, stage1=stage1, timings=timings, core_data=core_data)

    @property
    def stage_names(self) -> tuple[str, ...]:
        return ("embed_stage0", "embed_stage1") if self.stage1 is not None else ("embed_stage0",)

    @property
    def table_indices(self) -> tuple[int, ...]:
        return (0, 1) if self.stage1 is not None else (0,)

    def buffers(self) -> dict[str, torch.Tensor]:
        out = {**self.timings.buffers(), **self.stage0.buffers()}
        if self.stage1 is not None:
            out.update(self.stage1.buffers())
        return out

    def events(self) -> dict[str, int]:
        out = dict(self.stage0.events())
        if self.stage1 is not None:
            out.update(self.stage1.events())
        return out

    def export_metadata(self) -> dict | None:
        if self.core_data is None:
            return None
        return self.core_data.export_metadata(self.stage_names)

    def resident_catalog(self) -> dict | None:
        if self.core_data is None:
            return None
        return self.core_data.resident_catalog(self.stage_names)

    def embed_single_stage(
        self,
        token_ids: torch.Tensor,
        *,
        sequence: torch.Tensor,
        total_rows: int,
    ) -> torch.Tensor:
        """Fetch and dequantize `token_ids` on stage 0 (and publish `-1` noop to stage 1 if active)."""
        self.stage0.publish(token_ids, sequence=sequence, total_rows=total_rows)
        if self.stage1 is not None:
            self.stage1.publish_noop(sequence=sequence, total_rows=total_rows)
        self.stage0.wait_ready()
        if self.stage1 is not None:
            self.stage1.wait_ready()
        return self.stage0.dequant(token_ids)

    def embed_speculative_pending(
        self,
        pending_ids: torch.Tensor,
        *,
        sequence: torch.Tensor,
        total_rows: int,
    ) -> torch.Tensor:
        """Stage 0 of speculative round: fetch and dequantize `[B]` pending tokens before DSpark draft."""
        self.stage0.publish(pending_ids, sequence=sequence, total_rows=total_rows)
        self.stage0.wait_ready()
        return self.stage0.dequant(pending_ids)

    def embed_speculative_drafts(
        self,
        draft_ids: torch.Tensor,
        *,
        sequence: torch.Tensor,
        total_rows: int,
    ) -> torch.Tensor:
        """Stage 1 of speculative round: fetch and dequantize `[B, w-1]` mid-graph draft tokens before verify."""
        assert self.stage1 is not None, "speculative draft embed requires stage1"
        self.stage1.publish(draft_ids, sequence=sequence, total_rows=total_rows)
        self.stage1.wait_ready()
        return self.stage1.dequant(draft_ids)
