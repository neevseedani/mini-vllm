"""Tests for the paged KV block allocator and prefix sharing."""

from __future__ import annotations

import pytest

from minivllm.block_allocator import BlockAllocator


def test_allocate_and_free():
    alloc = BlockAllocator(num_blocks=8, block_size=4)
    assert alloc.free_blocks == 8
    ids = alloc.allocate(3)
    assert len(ids) == 3
    assert alloc.free_blocks == 5
    alloc.free(ids)
    assert alloc.free_blocks == 8


def test_out_of_blocks():
    alloc = BlockAllocator(num_blocks=2, block_size=4)
    alloc.allocate(2)
    with pytest.raises(RuntimeError, match="out of KV blocks"):
        alloc.allocate(1)


def test_refcount_and_retain():
    alloc = BlockAllocator(num_blocks=4, block_size=2)
    (b0,) = alloc.allocate(1)
    alloc.retain([b0])
    assert alloc._blocks[b0].ref_count == 2
    alloc.free([b0])
    assert alloc.free_blocks == 3  # still held
    alloc.free([b0])
    assert alloc.free_blocks == 4


def test_prefix_sharing_reuses_full_blocks():
    alloc = BlockAllocator(num_blocks=16, block_size=4)
    tokens = list(range(10))  # 2 full blocks + 2 remainder
    table1, shared1 = alloc.allocate_with_prefix(tokens)
    assert shared1 == 0
    assert len(table1) == 3
    # Simulate filling and marking the first two blocks.
    alloc.mark_full(table1[0], tuple(tokens[0:4]))
    alloc.mark_full(table1[1], tuple(tokens[4:8]))

    # Second sequence with the same prefix should reuse two blocks.
    table2, shared2 = alloc.allocate_with_prefix(tokens)
    assert shared2 == 8
    assert table2[0] == table1[0]
    assert table2[1] == table1[1]
    assert table2[2] != table1[2]  # partial / remainder is private
    assert alloc._blocks[table1[0]].ref_count == 2

    alloc.free(table1)
    assert alloc._blocks[table1[0]].ref_count == 1
    assert alloc.find_full(tuple(tokens[0:4])) == table1[0]
    alloc.free(table2)
    assert alloc.free_blocks == 16


def test_blocks_for_tokens():
    alloc = BlockAllocator(num_blocks=8, block_size=16)
    assert alloc.blocks_for_tokens(0) == 0
    assert alloc.blocks_for_tokens(1) == 1
    assert alloc.blocks_for_tokens(16) == 1
    assert alloc.blocks_for_tokens(17) == 2


def test_double_free_raises():
    alloc = BlockAllocator(num_blocks=2, block_size=4)
    ids = alloc.allocate(1)
    alloc.free(ids)
    with pytest.raises(RuntimeError, match="double-free"):
        alloc.free(ids)
