"""Latency and throughput metrics for load tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


@dataclass
class RequestMetrics:
    request_id: str
    arrival: float
    first_token: float | None = None
    token_times: list[float] = field(default_factory=list)
    num_output_tokens: int = 0
    finished: bool = False

    @property
    def ttft(self) -> float | None:
        if self.first_token is None:
            return None
        return self.first_token - self.arrival

    @property
    def inter_token(self) -> list[float]:
        if len(self.token_times) < 2:
            return []
        return [
            self.token_times[i] - self.token_times[i - 1]
            for i in range(1, len(self.token_times))
        ]


@dataclass
class AggregateMetrics:
    mode: str
    num_requests: int
    throughput_tokens_s: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_p50_ms: float
    itl_p99_ms: float
    total_output_tokens: int
    wall_s: float
    machine: str = ""

    def as_row(self) -> dict:
        return {
            "mode": self.mode,
            "throughput_tok_s": round(self.throughput_tokens_s, 2),
            "ttft_p50_ms": round(self.ttft_p50_ms, 2),
            "ttft_p99_ms": round(self.ttft_p99_ms, 2),
            "itl_p50_ms": round(self.itl_p50_ms, 2),
            "itl_p99_ms": round(self.itl_p99_ms, 2),
            "requests": self.num_requests,
            "output_tokens": self.total_output_tokens,
            "wall_s": round(self.wall_s, 3),
            "machine": self.machine,
        }


class MetricsCollector:
    def __init__(self) -> None:
        self.requests: dict[str, RequestMetrics] = {}

    def on_arrive(self, request_id: str, t: float) -> None:
        self.requests[request_id] = RequestMetrics(request_id, arrival=t)

    def on_token(self, request_id: str, t: float) -> None:
        m = self.requests[request_id]
        if m.first_token is None:
            m.first_token = t
        m.token_times.append(t)
        m.num_output_tokens += 1

    def on_finish(self, request_id: str) -> None:
        self.requests[request_id].finished = True

    def aggregate(
        self, mode: str, wall_s: float, machine: str = ""
    ) -> AggregateMetrics:
        ttfts = []
        itls: list[float] = []
        total_out = 0
        for m in self.requests.values():
            if m.ttft is not None:
                ttfts.append(m.ttft)
            itls.extend(m.inter_token)
            total_out += m.num_output_tokens
        ttfts.sort()
        itls.sort()
        return AggregateMetrics(
            mode=mode,
            num_requests=len(self.requests),
            throughput_tokens_s=(total_out / wall_s) if wall_s > 0 else 0.0,
            ttft_p50_ms=_percentile(ttfts, 50) * 1000,
            ttft_p99_ms=_percentile(ttfts, 99) * 1000,
            itl_p50_ms=_percentile(itls, 50) * 1000,
            itl_p99_ms=_percentile(itls, 99) * 1000,
            total_output_tokens=total_out,
            wall_s=wall_s,
            machine=machine,
        )
