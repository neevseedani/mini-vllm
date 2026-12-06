"""Contiguous and paged KV cache storage."""

from __future__ import annotations

import torch


class PagedKVCache:
    """Physical KV pool indexed by block tables.

    Layout per layer:
      k_cache[num_blocks, block_size, num_heads, head_dim]
      v_cache[num_blocks, block_size, num_heads, head_dim]
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype
        self.k_cache = torch.zeros(
            num_layers,
            num_blocks,
            block_size,
            num_heads,
            head_dim,
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros_like(self.k_cache)

    def write(
        self,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write key/value vectors into flat slots.

        key/value: [num_tokens, num_heads, head_dim]
        slot_mapping: [num_tokens] flat indices = block_id * block_size + offset
        """
        assert key.shape == value.shape
        flat_k = self.k_cache[layer].view(-1, self.num_heads, self.head_dim)
        flat_v = self.v_cache[layer].view(-1, self.num_heads, self.head_dim)
        flat_k[slot_mapping] = key.to(dtype=self.dtype)
        flat_v[slot_mapping] = value.to(dtype=self.dtype)

    def gather(
        self,
        layer: int,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        max_ctx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K/V for a batch of sequences.

        block_tables: [batch, max_blocks] physical block ids (-1 pad)
        context_lens: [batch]
        Returns k,v: [batch, max_ctx, num_heads, head_dim]
        """
        batch = block_tables.shape[0]
        k_out = torch.zeros(
            batch,
            max_ctx,
            self.num_heads,
            self.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        v_out = torch.zeros_like(k_out)
        for b in range(batch):
            clen = int(context_lens[b].item())
            if clen == 0:
                continue
            n_blocks = (clen + self.block_size - 1) // self.block_size
            tokens = 0
            for bi in range(n_blocks):
                block_id = int(block_tables[b, bi].item())
                take = min(self.block_size, clen - tokens)
                k_out[b, tokens : tokens + take] = self.k_cache[
                    layer, block_id, :take
                ]
                v_out[b, tokens : tokens + take] = self.v_cache[
                    layer, block_id, :take
                ]
                tokens += take
        return k_out, v_out


class ContiguousKVCache:
    """Per-sequence growing K/V lists (baseline contiguous cache)."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        # seq_id -> list of (k,v) per layer; k: [seq_len, heads, dim]
        self._store: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}

    def init_seq(self, seq_id: str) -> None:
        self._store[seq_id] = []

    def has(self, seq_id: str) -> bool:
        return seq_id in self._store

    def free(self, seq_id: str) -> None:
        self._store.pop(seq_id, None)

    def append(
        self,
        seq_id: str,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Append tokens for one layer. key/value: [n, heads, dim]."""
        entry = self._store[seq_id]
        if len(entry) <= layer:
            # first write for this layer
            while len(entry) < layer:
                raise RuntimeError("layers must be written in order on first pass")
            entry.append((key, value))
        else:
            k0, v0 = entry[layer]
            entry[layer] = (
                torch.cat([k0, key], dim=0),
                torch.cat([v0, value], dim=0),
            )

    def get(
        self, seq_id: str, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self._store.get(seq_id)
        if not entry or layer >= len(entry):
            return None
        return entry[layer]

    def replace_layer(
        self,
        seq_id: str,
        layer: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        entry = self._store[seq_id]
        if len(entry) == layer:
            entry.append((key, value))
        elif len(entry) > layer:
            entry[layer] = (key, value)
        else:
            raise RuntimeError("layers must be written in order")
