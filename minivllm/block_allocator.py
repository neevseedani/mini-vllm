"""Physical block allocator for a paged KV cache."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    # Optional content hash for prefix sharing (tuple of token ids in the block).
    token_ids: tuple[int, ...] | None = None


class BlockAllocator:
    """Fixed pool of KV blocks with reference counts.

    Blocks are logical pages of `block_size` tokens. Sequences hold a block
    table (list of physical block ids). Prefix sharing reuses a block when the
    token contents match and bumps the refcount.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        if block_size <= 0:
            raise ValueError("block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._blocks = [Block(block_id=i) for i in range(num_blocks)]
        self._free: list[int] = list(range(num_blocks))
        # content hash -> physical block id (only fully filled blocks)
        self._hash_to_block: dict[tuple[int, ...], int] = {}

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def allocate(self, n: int) -> list[int]:
        """Allocate `n` fresh blocks (refcount 1 each). Raises if not enough free."""
        if n < 0:
            raise ValueError("n must be non-negative")
        if n > len(self._free):
            raise RuntimeError(
                f"out of KV blocks: need {n}, have {len(self._free)}"
            )
        out: list[int] = []
        for _ in range(n):
            bid = self._free.pop()
            block = self._blocks[bid]
            block.ref_count = 1
            block.token_ids = None
            out.append(bid)
        return out

    def free(self, block_ids: list[int]) -> None:
        """Drop one reference on each block; return to the free list at zero."""
        for bid in block_ids:
            block = self._blocks[bid]
            if block.ref_count <= 0:
                raise RuntimeError(f"double-free of block {bid}")
            block.ref_count -= 1
            if block.ref_count == 0:
                if block.token_ids is not None:
                    self._hash_to_block.pop(block.token_ids, None)
                block.token_ids = None
                self._free.append(bid)

    def retain(self, block_ids: list[int]) -> None:
        """Bump refcount (used when sharing a prefix)."""
        for bid in block_ids:
            block = self._blocks[bid]
            if block.ref_count <= 0:
                raise RuntimeError(f"retain on free block {bid}")
            block.ref_count += 1

    def mark_full(self, block_id: int, token_ids: tuple[int, ...]) -> None:
        """Register a filled block for prefix lookup."""
        if len(token_ids) != self.block_size:
            raise ValueError("mark_full expects a full block of tokens")
        block = self._blocks[block_id]
        block.token_ids = token_ids
        self._hash_to_block[token_ids] = block_id

    def find_full(self, token_ids: tuple[int, ...]) -> int | None:
        """Return a shared physical block id if this full block content exists."""
        if len(token_ids) != self.block_size:
            return None
        bid = self._hash_to_block.get(token_ids)
        if bid is None:
            return None
        if self._blocks[bid].ref_count <= 0:
            return None
        return bid

    def allocate_with_prefix(
        self, token_ids: list[int]
    ) -> tuple[list[int], int]:
        """Allocate a block table for `token_ids`, reusing matching full prefix blocks.

        Returns (block_table, num_computed_tokens) where num_computed_tokens is
        the length of the shared prefix (multiple of block_size). The caller
        must still write KV for the non-shared suffix (and any partial last block
        that was newly allocated).
        """
        table: list[int] = []
        shared = 0
        n = len(token_ids)
        i = 0
        while i + self.block_size <= n:
            chunk = tuple(token_ids[i : i + self.block_size])
            existing = self.find_full(chunk)
            if existing is not None and shared == i:
                self.retain([existing])
                table.append(existing)
                shared += self.block_size
                i += self.block_size
            else:
                break

        remaining = n - shared
        blocks_needed = (remaining + self.block_size - 1) // self.block_size
        table.extend(self.allocate(blocks_needed))
        return table, shared

    def blocks_for_tokens(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size


@dataclass
class SequenceBlocks:
    """Per-sequence block table and how many tokens are stored."""

    block_table: list[int] = field(default_factory=list)
    num_tokens: int = 0
