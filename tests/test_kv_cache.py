"""Fast CPU unit tests for paged / contiguous KV storage (no model)."""

from __future__ import annotations

import torch

from minivllm.kv_cache import ContiguousKVCache, PagedKVCache


def test_paged_write_gather_roundtrip():
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=4,
        block_size=4,
        num_heads=2,
        head_dim=8,
        device=torch.device("cpu"),
    )
    # Sequence uses physical blocks 2 then 0; 6 tokens -> one full + partial.
    key = torch.arange(6 * 2 * 8, dtype=torch.float32).view(6, 2, 8)
    value = key + 1000
    # slots: block2 offsets 0..3, block0 offsets 0..1
    slots = torch.tensor([2 * 4 + 0, 2 * 4 + 1, 2 * 4 + 2, 2 * 4 + 3, 0 * 4 + 0, 0 * 4 + 1])
    cache.write(0, key, value, slots)

    block_tables = torch.tensor([[2, 0]])
    context_lens = torch.tensor([6])
    k_out, v_out = cache.gather(0, block_tables, context_lens, max_ctx=6)
    assert torch.equal(k_out[0], key)
    assert torch.equal(v_out[0], value)


def test_paged_gather_pads_shorter_seq():
    cache = PagedKVCache(
        num_layers=1,
        num_blocks=2,
        block_size=4,
        num_heads=1,
        head_dim=4,
        device=torch.device("cpu"),
    )
    key = torch.ones(3, 1, 4)
    value = torch.ones(3, 1, 4) * 2
    slots = torch.tensor([0, 1, 2])
    cache.write(0, key, value, slots)
    block_tables = torch.tensor([[0, -1], [0, -1]])
    context_lens = torch.tensor([3, 1])
    k_out, v_out = cache.gather(0, block_tables, context_lens, max_ctx=4)
    assert k_out.shape == (2, 4, 1, 4)
    assert torch.equal(k_out[0, :3], key)
    assert torch.equal(k_out[0, 3:], torch.zeros(1, 1, 4))
    assert torch.equal(k_out[1, :1], key[:1])
    assert torch.equal(v_out[1, :1], value[:1])


def test_contiguous_append_and_free():
    cache = ContiguousKVCache(num_layers=2)
    cache.init_seq("s0")
    k0 = torch.randn(2, 1, 4)
    v0 = torch.randn(2, 1, 4)
    cache.replace_layer("s0", 0, k0, v0)
    cache.replace_layer("s0", 1, k0, v0)
    k1 = torch.randn(1, 1, 4)
    v1 = torch.randn(1, 1, 4)
    cache.append("s0", 0, k1, v1)
    got_k, got_v = cache.get("s0", 0)
    assert got_k.shape[0] == 3
    assert torch.equal(got_k[:2], k0)
    assert torch.equal(got_k[2:], k1)
    cache.free("s0")
    assert not cache.has("s0")
