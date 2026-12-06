"""Tests for naive / static / continuous schedulers."""

from __future__ import annotations

from minivllm.scheduler import Request, ScheduleMode, Scheduler, SchedulerConfig


def _req(i: int, prompt_len: int = 4, max_new: int = 8) -> Request:
    return Request(
        request_id=f"r{i}",
        prompt_token_ids=list(range(prompt_len)),
        max_new_tokens=max_new,
    )


def test_naive_one_at_a_time():
    s = Scheduler(ScheduleMode.NAIVE, SchedulerConfig(max_num_seqs=4))
    for i in range(3):
        s.add_request(_req(i))
    running = s.schedule()
    assert len(running) == 1
    assert running[0].request_id == "r0"
    # Still only one while first is running.
    assert len(s.schedule()) == 1
    s.finish_request(running[0])
    running = s.schedule()
    assert len(running) == 1
    assert running[0].request_id == "r1"


def test_static_waits_for_full_batch():
    s = Scheduler(
        ScheduleMode.STATIC, SchedulerConfig(static_batch_size=3, max_num_seqs=8)
    )
    s.add_request(_req(0))
    s.add_request(_req(1))
    assert s.schedule() == []
    s.add_request(_req(2))
    running = s.schedule()
    assert len(running) == 3
    assert [r.request_id for r in running] == ["r0", "r1", "r2"]


def test_static_flush_partial():
    s = Scheduler(
        ScheduleMode.STATIC, SchedulerConfig(static_batch_size=4, max_num_seqs=8)
    )
    s.add_request(_req(0))
    s.add_request(_req(1))
    assert s.schedule() == []
    running = s.flush_static()
    assert len(running) == 2


def test_continuous_admits_up_to_max_seqs():
    s = Scheduler(
        ScheduleMode.CONTINUOUS, SchedulerConfig(max_num_seqs=2, max_batch_tokens=10_000)
    )
    for i in range(5):
        s.add_request(_req(i))
    running = s.schedule()
    assert len(running) == 2
    s.finish_request(running[0])
    running = s.schedule()
    assert len(running) == 2
    ids = {r.request_id for r in running}
    assert "r1" in ids
    assert "r2" in ids


def test_continuous_respects_block_budget():
    free = {"n": 2}

    def blocks_needed(req: Request) -> int:
        return 2

    s = Scheduler(
        ScheduleMode.CONTINUOUS,
        SchedulerConfig(max_num_seqs=8),
        blocks_needed=blocks_needed,
        free_blocks=lambda: free["n"],
    )
    s.add_request(_req(0))
    s.add_request(_req(1))
    running = s.schedule()
    assert len(running) == 1
    # Simulate consuming blocks.
    free["n"] = 0
    assert len(s.schedule()) == 1
    s.finish_request(running[0])
    free["n"] = 2
    running = s.schedule()
    assert len(running) == 1
    assert running[0].request_id == "r1"


def test_request_finished_by_max_tokens():
    r = _req(0, max_new=2)
    r.output_token_ids = [1, 2]
    assert r.is_finished(eos_token_id=None)


def test_request_finished_by_eos():
    r = _req(0, max_new=10)
    r.output_token_ids = [5, 9]
    assert r.is_finished(eos_token_id=9)


def test_continuous_respects_token_budget():
    s = Scheduler(
        ScheduleMode.CONTINUOUS,
        SchedulerConfig(max_num_seqs=8, max_batch_tokens=10),
    )
    s.add_request(_req(0, prompt_len=6))
    s.add_request(_req(1, prompt_len=6))
    running = s.schedule()
    assert len(running) == 1
    s.finish_request(running[0])
    running = s.schedule()
    assert len(running) == 1


def test_naive_ignores_waiting_while_busy():
    s = Scheduler(ScheduleMode.NAIVE, SchedulerConfig(max_num_seqs=8))
    s.add_request(_req(0))
    s.add_request(_req(1))
    first = s.schedule()
    assert [r.request_id for r in first] == ["r0"]
    assert len(s.waiting) == 1
    again = s.schedule()
    assert [r.request_id for r in again] == ["r0"]
    assert len(s.waiting) == 1
