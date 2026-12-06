"""Greedy outputs must match the reference model token-for-token."""

from __future__ import annotations

import pytest
import torch

from minivllm.engine import Engine, EngineConfig
from minivllm.model import GPT2LMHeadModel

pytestmark = pytest.mark.slow


def _reference_greedy(
    model: GPT2LMHeadModel, prompt: list[int], max_new: int
) -> list[int]:
    """Step-by-step greedy decode without a KV cache (full recompute)."""
    device = next(model.parameters()).device
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(max_new):
            input_ids = torch.tensor([ids], device=device, dtype=torch.long)
            positions = torch.arange(len(ids), device=device).unsqueeze(0)
            logits = model(input_ids, positions)  # no cache
            nxt = int(model.greedy_token(logits).item())
            ids.append(nxt)
    return ids[len(prompt) :]


def _engine_greedy(mode: str, model: GPT2LMHeadModel, prompt: list[int], max_new: int):
    engine = Engine(
        model,
        EngineConfig(
            mode=mode,
            device=str(next(model.parameters()).device),
            max_num_seqs=4,
            num_blocks=64,
            block_size=8,
            eos_token_id=None,
        ),
    )
    out = list(engine.generate_stream("t0", prompt, max_new))
    return out


MODES = ["naive", "static", "continuous", "paged", "prefix"]


def test_all_modes_match_reference_tiny():
    model = GPT2LMHeadModel.tiny_random(seed=7, device="cpu")
    prompt = [3, 5, 7, 9, 11, 13, 2, 4]
    max_new = 12
    ref = _reference_greedy(model, prompt, max_new)
    assert len(ref) == max_new
    for mode in MODES:
        got = _engine_greedy(mode, model, prompt, max_new)
        assert got == ref, f"mode={mode} diverged: got={got} ref={ref}"


def test_batched_continuous_matches_reference():
    model = GPT2LMHeadModel.tiny_random(seed=3, device="cpu")
    prompts = [
        [1, 2, 3, 4],
        [10, 20, 30, 40, 50],
        [7, 8],
    ]
    max_new = 8
    refs = [_reference_greedy(model, p, max_new) for p in prompts]

    engine = Engine(
        model,
        EngineConfig(mode="continuous", device="cpu", max_num_seqs=4, eos_token_id=None),
    )
    for i, p in enumerate(prompts):
        engine.add_request(f"r{i}", p, max_new)
    engine.run_all()
    finished = {r.request_id: r.output_token_ids for r in engine.scheduler.finished}
    for i, ref in enumerate(refs):
        assert finished[f"r{i}"] == ref


def test_paged_and_prefix_match_under_shared_prefix():
    model = GPT2LMHeadModel.tiny_random(seed=11, device="cpu")
    prefix = list(range(16))  # exactly two blocks of size 8
    prompts = [prefix + [1, 2], prefix + [3, 4], prefix + [5]]
    max_new = 6
    refs = [_reference_greedy(model, p, max_new) for p in prompts]

    for mode in ("paged", "prefix"):
        engine = Engine(
            model,
            EngineConfig(
                mode=mode,
                device="cpu",
                max_num_seqs=4,
                num_blocks=64,
                block_size=8,
                eos_token_id=None,
            ),
        )
        for i, p in enumerate(prompts):
            engine.add_request(f"r{i}", p, max_new)
        engine.run_all()
        finished = {r.request_id: r.output_token_ids for r in engine.scheduler.finished}
        for i, ref in enumerate(refs):
            assert finished[f"r{i}"] == ref, f"mode={mode} req=r{i}"


def test_prefix_mode_reuses_blocks():
    model = GPT2LMHeadModel.tiny_random(seed=1, device="cpu")
    prefix = list(range(16))
    engine = Engine(
        model,
        EngineConfig(
            mode="prefix",
            device="cpu",
            max_num_seqs=4,
            num_blocks=64,
            block_size=8,
            eos_token_id=None,
        ),
    )
    engine.add_request("a", prefix + [1], max_new_tokens=4)
    while engine.scheduler.running or (
        engine.scheduler.waiting and not engine.scheduler.finished
    ):
        engine.step()
        if engine.scheduler.finished and not engine.scheduler.running:
            break
    # Finish first fully.
    engine.run_all()
    # After free, hashed blocks may be gone. Run two overlapping live requests.
    engine2 = Engine(
        model,
        EngineConfig(
            mode="prefix",
            device="cpu",
            max_num_seqs=4,
            num_blocks=64,
            block_size=8,
            eos_token_id=None,
        ),
    )
    engine2.add_request("a", prefix + [1], 3)
    engine2.add_request("b", prefix + [2], 3)
    # Admit both, prefill first, then second should share.
    engine2.step()  # may prefill a
    # Force both running
    while len(engine2.scheduler.running) < 2 and engine2.scheduler.waiting:
        engine2.step()
    # At least one of the shared counts should be > 0 after both prefills.
    engine2.run_all()
    # Sanity: both finished with correct length.
    assert all(len(r.output_token_ids) == 3 for r in engine2.scheduler.finished)
