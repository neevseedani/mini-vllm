"""Poisson-arrival load generator driving the local engine."""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass

import numpy as np

from minivllm.engine import Engine, EngineConfig
from minivllm.metrics import AggregateMetrics, MetricsCollector
from minivllm.model import GPT2LMHeadModel


@dataclass
class LoadGenConfig:
    mode: str = "continuous"
    num_requests: int = 16
    arrival_rate: float = 4.0  # requests per second (Poisson lambda)
    max_new_tokens: int = 16
    prompt_len: int = 32
    seed: int = 0
    device: str = "cpu"
    model_name: str = "tiny"  # tiny | gpt2
    max_num_seqs: int = 4
    static_batch_size: int = 4
    num_blocks: int = 256
    block_size: int = 16
    # When False (default), advance a virtual clock to the next arrival when
    # the engine is idle so wall time reflects compute, not sleep.
    realtime: bool = False


def _machine_note(device: str) -> str:
    sys = platform.system()
    mach = platform.machine()
    return f"{sys} {mach}, device={device}"


def run_loadgen(
    cfg: LoadGenConfig,
    model: GPT2LMHeadModel | None = None,
) -> AggregateMetrics:
    rng = np.random.default_rng(cfg.seed)
    if model is None:
        if cfg.model_name == "tiny":
            model = GPT2LMHeadModel.tiny_random(seed=cfg.seed, device=cfg.device)
        else:
            model = GPT2LMHeadModel.from_pretrained(cfg.model_name, device=cfg.device)

    vocab = model.config.vocab_size
    engine = Engine(
        model,
        EngineConfig(
            mode=cfg.mode,
            max_num_seqs=cfg.max_num_seqs,
            static_batch_size=cfg.static_batch_size,
            num_blocks=cfg.num_blocks,
            block_size=cfg.block_size,
            device=cfg.device,
            eos_token_id=None,
        ),
    )

    gaps = rng.exponential(1.0 / max(cfg.arrival_rate, 1e-9), size=cfg.num_requests)
    arrival_offsets = np.cumsum(gaps)
    arrival_offsets = arrival_offsets - arrival_offsets[0]

    prompts = [
        rng.integers(0, vocab, size=cfg.prompt_len).tolist()
        for _ in range(cfg.num_requests)
    ]

    metrics = MetricsCollector()
    wall_t0 = time.perf_counter()
    # Virtual clock starts at 0; token event times are remapped relative to
    # wall_t0 for metrics (arrival virtual + wall origin).
    next_i = 0
    submitted = 0
    virtual_now = 0.0

    def submit_due(now_v: float) -> None:
        nonlocal next_i, submitted
        while next_i < cfg.num_requests and arrival_offsets[next_i] <= now_v + 1e-12:
            rid = f"r{next_i}"
            # Latency metrics use wall clock at submit so TTFT/ITL stay
            # meaningful under virtual-time arrival injection.
            arrive_abs = time.perf_counter()
            metrics.on_arrive(rid, arrive_abs)
            engine.add_request(
                rid,
                prompts[next_i],
                cfg.max_new_tokens,
                arrival_time=arrive_abs,
            )
            submitted += 1
            next_i += 1

    while submitted < cfg.num_requests or engine.has_unfinished():
        if cfg.realtime:
            virtual_now = time.perf_counter() - wall_t0
        submit_due(virtual_now)

        events = engine.step()
        if not events:
            if cfg.mode == "static" and submitted >= cfg.num_requests:
                engine.scheduler.flush_static()
                events = engine.step()

        if events:
            for ev in events:
                # Map token time onto the arrival clock: keep measured compute
                # latency by using the real event timestamp.
                metrics.on_token(ev.request_id, ev.time)
                if ev.finished:
                    metrics.on_finish(ev.request_id)
            if not cfg.realtime:
                # Advance virtual time by the wall compute just performed.
                virtual_now = max(virtual_now, time.perf_counter() - wall_t0)
            continue

        # Idle: wait for next arrival or exit.
        if next_i < cfg.num_requests:
            target = float(arrival_offsets[next_i])
            if cfg.realtime:
                sleep_for = target - (time.perf_counter() - wall_t0)
                if sleep_for > 0:
                    time.sleep(sleep_for)
                virtual_now = time.perf_counter() - wall_t0
            else:
                virtual_now = target
            continue

        if cfg.mode == "static" and engine.scheduler.waiting:
            engine.scheduler.flush_static()
            continue

        if not engine.has_unfinished():
            break
        # Should not spin; break on deadlock.
        break

    wall = time.perf_counter() - wall_t0
    return metrics.aggregate(cfg.mode, wall, machine=_machine_note(cfg.device))
