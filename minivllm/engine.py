"""Inference engine: naive / static / continuous / paged / prefix modes."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import torch

from minivllm.block_allocator import BlockAllocator
from minivllm.kv_cache import ContiguousKVCache, PagedKVCache
from minivllm.model import GPT2LMHeadModel
from minivllm.scheduler import Request, ScheduleMode, Scheduler, SchedulerConfig


@dataclass
class EngineConfig:
    mode: str = "continuous"  # naive|static|continuous|paged|prefix
    max_num_seqs: int = 8
    max_batch_tokens: int = 2048
    static_batch_size: int = 4
    num_blocks: int = 256
    block_size: int = 16
    eos_token_id: int | None = None
    device: str = "cpu"
    dtype: str = "float32"


@dataclass
class StepEvent:
    request_id: str
    token_id: int
    finished: bool
    time: float


@dataclass
class EngineStats:
    prompt_tokens: int = 0
    generation_tokens: int = 0
    steps: int = 0


class Engine:
    """Runs scheduled decode steps for one serving mode."""

    def __init__(self, model: GPT2LMHeadModel, config: EngineConfig | None = None):
        self.model = model
        self.config = config or EngineConfig()
        self.device = torch.device(self.config.device)
        self.model.to(self.device)
        self.model.eval()
        self.stats = EngineStats()

        mode = self.config.mode
        if mode in ("naive", "static", "continuous"):
            sched_mode = {
                "naive": ScheduleMode.NAIVE,
                "static": ScheduleMode.STATIC,
                "continuous": ScheduleMode.CONTINUOUS,
            }[mode]
            self.use_paged = False
            self.use_prefix = False
            self.allocator = None
            self.paged_cache = None
            self.contig_cache = ContiguousKVCache(model.config.n_layer)
            self.scheduler = Scheduler(
                sched_mode,
                SchedulerConfig(
                    max_num_seqs=self.config.max_num_seqs,
                    max_batch_tokens=self.config.max_batch_tokens,
                    static_batch_size=self.config.static_batch_size,
                ),
            )
        elif mode in ("paged", "prefix"):
            self.use_paged = True
            self.use_prefix = mode == "prefix"
            self.allocator = BlockAllocator(
                self.config.num_blocks, self.config.block_size
            )
            dtype = getattr(torch, self.config.dtype)
            self.paged_cache = PagedKVCache(
                num_layers=model.config.n_layer,
                num_blocks=self.config.num_blocks,
                block_size=self.config.block_size,
                num_heads=model.config.n_head,
                head_dim=model.config.head_dim,
                device=self.device,
                dtype=dtype,
            )
            self.contig_cache = None
            self.scheduler = Scheduler(
                ScheduleMode.CONTINUOUS,
                SchedulerConfig(
                    max_num_seqs=self.config.max_num_seqs,
                    max_batch_tokens=self.config.max_batch_tokens,
                ),
                blocks_needed=self._blocks_needed,
                free_blocks=lambda: self.allocator.free_blocks,
            )
        else:
            raise ValueError(f"unknown mode: {mode}")

    def _blocks_needed(self, req: Request) -> int:
        assert self.allocator is not None
        return self.allocator.blocks_for_tokens(len(req.prompt_token_ids))

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        max_new_tokens: int,
        arrival_time: float | None = None,
    ) -> Request:
        req = Request(
            request_id=request_id,
            prompt_token_ids=list(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            arrival_time=arrival_time if arrival_time is not None else time.perf_counter(),
        )
        self.scheduler.add_request(req)
        return req

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    @torch.no_grad()
    def step(self) -> list[StepEvent]:
        """Admit work and run one model step; return emitted tokens."""
        running = self.scheduler.schedule()
        if not running and self.config.mode == "static":
            running = self.scheduler.flush_static()
        if not running:
            return []

        self.stats.steps += 1
        if self.use_paged:
            return self._step_paged(running)
        return self._step_contig(running)

    def run_all(self) -> list[Request]:
        """Drain until all requests finish. Returns finished requests."""
        while self.has_unfinished():
            events = self.step()
            if not events and self.config.mode == "static":
                # Waiting for a full static batch; flush remaining.
                if self.scheduler.waiting and not self.scheduler.running:
                    self.scheduler.flush_static()
                    continue
                if not self.scheduler.waiting and not self.scheduler.running:
                    break
            if not events and not self.scheduler.running:
                # Deadlock protection
                if self.scheduler.waiting:
                    # Cannot admit (e.g. OOM blocks); stop.
                    break
                break
        return list(self.scheduler.finished)

    def generate_stream(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        max_new_tokens: int,
    ) -> Iterator[int]:
        """Add one request and yield tokens as they are produced (single-req)."""
        self.add_request(request_id, prompt_token_ids, max_new_tokens)
        yielded = 0
        while True:
            events = self.step()
            for ev in events:
                if ev.request_id != request_id:
                    continue
                yield ev.token_id
                yielded += 1
                if ev.finished:
                    return
            if not self.has_unfinished():
                return
            if yielded >= max_new_tokens:
                return

    def _step_contig(self, running: list[Request]) -> list[StepEvent]:
        events: list[StepEvent] = []
        # Split prefills (no cache yet) vs decodes.
        prefills = [r for r in running if r.num_computed_tokens == 0]
        decodes = [r for r in running if r.num_computed_tokens > 0]

        for req in prefills:
            self.contig_cache.init_seq(req.request_id)
            ids = req.prompt_token_ids
            input_ids = torch.tensor([ids], device=self.device, dtype=torch.long)
            positions = torch.arange(len(ids), device=self.device).unsqueeze(0)
            logits = self.model(
                input_ids,
                positions,
                seq_ids=[req.request_id],
                contig_cache=self.contig_cache,
            )
            token = int(self.model.greedy_token(logits).item())
            req.output_token_ids.append(token)
            req.num_computed_tokens = len(ids)
            self.stats.prompt_tokens += len(ids)
            self.stats.generation_tokens += 1
            finished = req.is_finished(self.config.eos_token_id)
            events.append(
                StepEvent(req.request_id, token, finished, time.perf_counter())
            )
            if finished:
                self.contig_cache.free(req.request_id)
                self.scheduler.finish_request(req)

        if decodes:
            # One token each; batch by padding not needed if we loop
            # (continuous batching with per-seq caches). Process as a batch of 1-token.
            seq_ids = [r.request_id for r in decodes]
            last_tokens = [r.output_token_ids[-1] for r in decodes]
            input_ids = torch.tensor(last_tokens, device=self.device, dtype=torch.long).unsqueeze(-1)
            positions = torch.tensor(
                [[r.num_computed_tokens] for r in decodes],
                device=self.device,
                dtype=torch.long,
            )
            logits = self.model(
                input_ids,
                positions,
                seq_ids=seq_ids,
                contig_cache=self.contig_cache,
            )
            tokens = self.model.greedy_token(logits).tolist()
            for req, token in zip(decodes, tokens):
                token = int(token)
                req.output_token_ids.append(token)
                req.num_computed_tokens += 1
                self.stats.generation_tokens += 1
                finished = req.is_finished(self.config.eos_token_id)
                events.append(
                    StepEvent(req.request_id, token, finished, time.perf_counter())
                )
                if finished:
                    self.contig_cache.free(req.request_id)
                    self.scheduler.finish_request(req)

        return events

    def _allocate_paged(self, req: Request) -> None:
        assert self.allocator is not None
        tokens = req.prompt_token_ids
        if self.use_prefix:
            table, shared = self.allocator.allocate_with_prefix(tokens)
            req.block_table = table
            req.shared_prefix_tokens = shared
            req.num_computed_tokens = shared
        else:
            n_blocks = self.allocator.blocks_for_tokens(len(tokens))
            req.block_table = self.allocator.allocate(n_blocks)
            req.shared_prefix_tokens = 0
            req.num_computed_tokens = 0

    def _free_paged(self, req: Request) -> None:
        assert self.allocator is not None
        if req.block_table:
            self.allocator.free(req.block_table)
            req.block_table = []

    def _ensure_capacity(self, req: Request, total_tokens: int) -> None:
        assert self.allocator is not None
        need = self.allocator.blocks_for_tokens(total_tokens)
        while len(req.block_table) < need:
            req.block_table.extend(self.allocator.allocate(1))

    def _slot_mapping(self, req: Request, start: int, n: int) -> list[int]:
        """Flat slot indices for tokens [start, start+n)."""
        bs = self.config.block_size
        slots = []
        for t in range(start, start + n):
            block = req.block_table[t // bs]
            slots.append(block * bs + (t % bs))
        return slots

    def _step_paged(self, running: list[Request]) -> list[StepEvent]:
        assert self.paged_cache is not None and self.allocator is not None
        events: list[StepEvent] = []

        prefills = [
            r for r in running if r.num_computed_tokens < len(r.prompt_token_ids)
        ]
        prefilled_ids = {r.request_id for r in prefills}

        for req in prefills:
            # Allocate at prefill time so earlier sequences can mark shareable blocks.
            if not req.block_table:
                self._allocate_paged(req)
            start = req.num_computed_tokens
            ids = req.prompt_token_ids[start:]
            n = len(ids)
            # Shared prefix already has KV; only write the suffix.
            if start == 0 and req.shared_prefix_tokens:
                start = req.shared_prefix_tokens
                ids = req.prompt_token_ids[start:]
                n = len(ids)
                req.num_computed_tokens = start
            if n == 0:
                # Fully shared prompt: still need a decode-style first token from
                # the last prompt position. Run a 1-token forward on the last id.
                last_idx = len(req.prompt_token_ids) - 1
                self._ensure_capacity(req, len(req.prompt_token_ids))
                slots = torch.tensor(
                    self._slot_mapping(req, last_idx, 1),
                    device=self.device,
                    dtype=torch.long,
                )
                # Re-write last prompt token into its slot (already filled by share)
                # and compute logits. Simpler path: gather-only forward by feeding
                # the last token with slot write (idempotent overwrite).
                input_ids = torch.tensor(
                    [[req.prompt_token_ids[last_idx]]],
                    device=self.device,
                    dtype=torch.long,
                )
                positions = torch.tensor([[last_idx]], device=self.device, dtype=torch.long)
                ctx_len = len(req.prompt_token_ids)
                max_blocks = len(req.block_table)
                block_tables = torch.full(
                    (1, max_blocks), -1, device=self.device, dtype=torch.long
                )
                block_tables[0, :max_blocks] = torch.tensor(
                    req.block_table, device=self.device, dtype=torch.long
                )
                context_lens = torch.tensor(
                    [ctx_len], device=self.device, dtype=torch.long
                )
                logits = self.model(
                    input_ids,
                    positions,
                    paged_cache=self.paged_cache,
                    block_tables=block_tables,
                    context_lens=context_lens,
                    slot_mapping=slots,
                )
                token = int(self.model.greedy_token(logits).item())
                req.output_token_ids.append(token)
                req.num_computed_tokens = ctx_len
                self.stats.generation_tokens += 1
                finished = req.is_finished(self.config.eos_token_id)
                events.append(
                    StepEvent(req.request_id, token, finished, time.perf_counter())
                )
                if finished:
                    self._free_paged(req)
                    self.scheduler.finish_request(req)
                continue

            self._ensure_capacity(req, len(req.prompt_token_ids))
            slots = torch.tensor(
                self._slot_mapping(req, start, n),
                device=self.device,
                dtype=torch.long,
            )
            input_ids = torch.tensor([ids], device=self.device, dtype=torch.long)
            positions = torch.arange(
                start, start + n, device=self.device
            ).unsqueeze(0)
            ctx_len = start + n
            max_blocks = len(req.block_table)
            block_tables = torch.full(
                (1, max_blocks), -1, device=self.device, dtype=torch.long
            )
            block_tables[0, :max_blocks] = torch.tensor(
                req.block_table, device=self.device, dtype=torch.long
            )
            context_lens = torch.tensor(
                [ctx_len], device=self.device, dtype=torch.long
            )
            logits = self.model(
                input_ids,
                positions,
                paged_cache=self.paged_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                slot_mapping=slots,
            )
            if self.use_prefix:
                self._mark_prefix_blocks(req, ctx_len)

            token = int(self.model.greedy_token(logits).item())
            req.output_token_ids.append(token)
            req.num_computed_tokens = ctx_len
            self.stats.prompt_tokens += n
            self.stats.generation_tokens += 1
            finished = req.is_finished(self.config.eos_token_id)
            events.append(
                StepEvent(req.request_id, token, finished, time.perf_counter())
            )
            if finished:
                self._free_paged(req)
                self.scheduler.finish_request(req)

        # Decode only sequences that already had prompt KV before this step.
        # After prefill, KV holds the prompt; the sampled token is not written yet.
        decodes = [
            r
            for r in self.scheduler.running
            if r.request_id not in prefilled_ids
            and r.num_computed_tokens < r.num_tokens
        ]
        if not decodes:
            return events

        batch = len(decodes)
        last_tokens = [r.all_token_ids[r.num_computed_tokens] for r in decodes]
        for req in decodes:
            self._ensure_capacity(req, req.num_computed_tokens + 1)

        slot_list: list[int] = []
        for req in decodes:
            slot_list.extend(self._slot_mapping(req, req.num_computed_tokens, 1))
        slots = torch.tensor(slot_list, device=self.device, dtype=torch.long)

        max_blocks = max(len(r.block_table) for r in decodes)
        block_tables = torch.full(
            (batch, max_blocks), -1, device=self.device, dtype=torch.long
        )
        context_lens_list = []
        for i, req in enumerate(decodes):
            block_tables[i, : len(req.block_table)] = torch.tensor(
                req.block_table, device=self.device, dtype=torch.long
            )
            context_lens_list.append(req.num_computed_tokens + 1)
        context_lens = torch.tensor(
            context_lens_list, device=self.device, dtype=torch.long
        )

        input_ids = torch.tensor(
            last_tokens, device=self.device, dtype=torch.long
        ).unsqueeze(-1)
        positions = torch.tensor(
            [[r.num_computed_tokens] for r in decodes],
            device=self.device,
            dtype=torch.long,
        )
        logits = self.model(
            input_ids,
            positions,
            paged_cache=self.paged_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            slot_mapping=slots,
        )
        tokens = self.model.greedy_token(logits).tolist()
        for req, token in zip(decodes, tokens):
            token = int(token)
            req.num_computed_tokens += 1
            if self.use_prefix:
                self._mark_prefix_blocks(req, req.num_computed_tokens)
            req.output_token_ids.append(token)
            self.stats.generation_tokens += 1
            finished = req.is_finished(self.config.eos_token_id)
            events.append(
                StepEvent(req.request_id, token, finished, time.perf_counter())
            )
            if finished:
                self._free_paged(req)
                self.scheduler.finish_request(req)
        return events

    def _mark_prefix_blocks(self, req: Request, ctx_len: int) -> None:
        assert self.allocator is not None
        bs = self.config.block_size
        full_blocks = ctx_len // bs
        tokens = req.all_token_ids[: full_blocks * bs]
        for bi in range(full_blocks):
            chunk = tuple(tokens[bi * bs : (bi + 1) * bs])
            block_id = req.block_table[bi]
            # Only mark if not already hashed (shared blocks already marked).
            if self.allocator._blocks[block_id].token_ids is None:
                self.allocator.mark_full(block_id, chunk)
