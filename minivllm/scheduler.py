"""Request scheduling: naive, static batch, and continuous batching."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable


class ScheduleMode(str, Enum):
    NAIVE = "naive"  # one request at a time
    STATIC = "static"  # form fixed-size batches (flush partial at end of stream)
    CONTINUOUS = "continuous"  # requests join/leave each step


class RequestState(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Request:
    request_id: str
    prompt_token_ids: list[int]
    max_new_tokens: int
    arrival_time: float = 0.0
    output_token_ids: list[int] = field(default_factory=list)
    state: RequestState = RequestState.WAITING
    # Paged KV fields (unused in contiguous modes).
    block_table: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0  # tokens with KV written
    shared_prefix_tokens: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def is_finished(self, eos_token_id: int | None) -> bool:
        if len(self.output_token_ids) >= self.max_new_tokens:
            return True
        if (
            eos_token_id is not None
            and self.output_token_ids
            and self.output_token_ids[-1] == eos_token_id
        ):
            return True
        return False


@dataclass
class SchedulerConfig:
    max_num_seqs: int = 8
    max_batch_tokens: int = 2048
    static_batch_size: int = 4


class Scheduler:
    """Owns waiting/running queues and admits work under capacity limits."""

    def __init__(
        self,
        mode: ScheduleMode,
        config: SchedulerConfig | None = None,
        blocks_needed: Callable[[Request], int] | None = None,
        free_blocks: Callable[[], int] | None = None,
    ) -> None:
        self.mode = mode
        self.config = config or SchedulerConfig()
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self._blocks_needed = blocks_needed
        self._free_blocks = free_blocks

    def add_request(self, request: Request) -> None:
        request.state = RequestState.WAITING
        self.waiting.append(request)

    def _can_admit(self, req: Request, reserved_blocks: int = 0) -> bool:
        if len(self.running) >= self.config.max_num_seqs:
            return False
        running_tokens = sum(r.num_tokens for r in self.running)
        if running_tokens + len(req.prompt_token_ids) > self.config.max_batch_tokens:
            return False
        if self._blocks_needed is not None and self._free_blocks is not None:
            need = self._blocks_needed(req)
            if need > self._free_blocks() - reserved_blocks:
                return False
        return True

    def schedule(self) -> list[Request]:
        """Admit waiting requests according to mode; return the running set."""
        if self.mode == ScheduleMode.NAIVE:
            return self._schedule_naive()
        if self.mode == ScheduleMode.STATIC:
            return self._schedule_static(force_partial=False)
        return self._schedule_continuous()

    def _admit(self, req: Request) -> int:
        """Move req to running; return blocks reserved for this admit."""
        self.waiting.pop(0)
        req.state = RequestState.RUNNING
        self.running.append(req)
        if self._blocks_needed is not None:
            return self._blocks_needed(req)
        return 0

    def _schedule_naive(self) -> list[Request]:
        if self.running:
            return list(self.running)
        if self.waiting and self._can_admit(self.waiting[0]):
            self._admit(self.waiting[0])
        return list(self.running)

    def _schedule_static(self, force_partial: bool) -> list[Request]:
        if self.running:
            return list(self.running)
        if not self.waiting:
            return []
        batch_size = self.config.static_batch_size
        if not force_partial and len(self.waiting) < batch_size:
            return []
        target = min(batch_size, len(self.waiting))
        admitted = 0
        reserved = 0
        while self.waiting and admitted < target:
            req = self.waiting[0]
            if not self._can_admit(req, reserved_blocks=reserved):
                break
            reserved += self._admit(req)
            admitted += 1
        return list(self.running)

    def flush_static(self) -> list[Request]:
        """Admit a partial static batch (end of arrival stream)."""
        if self.mode != ScheduleMode.STATIC:
            return list(self.running)
        return self._schedule_static(force_partial=True)

    def _schedule_continuous(self) -> list[Request]:
        reserved = 0
        while self.waiting:
            req = self.waiting[0]
            if not self._can_admit(req, reserved_blocks=reserved):
                break
            reserved += self._admit(req)
        return list(self.running)

    def finish_request(self, request: Request) -> None:
        if request in self.running:
            self.running.remove(request)
        request.state = RequestState.FINISHED
        self.finished.append(request)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)
