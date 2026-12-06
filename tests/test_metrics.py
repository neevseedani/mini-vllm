from minivllm.metrics import MetricsCollector


def test_aggregate_percentiles():
    c = MetricsCollector()
    c.on_arrive("a", 0.0)
    c.on_token("a", 0.10)
    c.on_token("a", 0.20)
    c.on_token("a", 0.30)
    c.on_finish("a")
    c.on_arrive("b", 0.05)
    c.on_token("b", 0.25)
    c.on_token("b", 0.35)
    c.on_finish("b")
    agg = c.aggregate("continuous", wall_s=1.0, machine="test")
    assert agg.total_output_tokens == 5
    assert agg.throughput_tokens_s == 5.0
    # TTFTs are 100ms and 200ms; linear p50 interpolates to 150ms.
    assert abs(agg.ttft_p50_ms - 150.0) < 1e-6
    assert abs(agg.itl_p50_ms - 100.0) < 1e-6
