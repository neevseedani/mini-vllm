# mini-vllm

A small GPT-2 inference server that shows continuous batching and a paged KV cache.

## Results

CPU tiny random model (2 layers, d=64), 16 requests, arrival-rate 50, prompt_len 32, max_new_tokens 16, virtual-time arrivals. GPT-2 small on MPS is optional and still pending a quiet GPU slot (see `PROGRESS.md`).

| Mode | tok/s | TTFT p50 ms | TTFT p99 ms | ITL p50 ms | ITL p99 ms |
|---|---|---|---|---|---|
| naive | 3197.91 | 0.54 | 5.22 | 0.23 | 1.69 |
| static | 4040.07 | 0.50 | 0.88 | 0.22 | 0.36 |
| continuous | 3904.87 | 0.52 | 0.73 | 0.23 | 0.45 |
| paged | 3090.40 | 0.58 | 0.70 | 0.29 | 0.51 |
| prefix | 2894.73 | 0.60 | 0.92 | 0.31 | 0.63 |

Machine: Apple M4, macOS 26.6.2, Darwin arm64, device=cpu. Source: `results/tiny_cpu.json`.

## What each step does

1. **naive** - one request at a time with a contiguous per-sequence KV cache.
2. **static** - wait until a fixed batch fills, then run that batch to completion.
3. **continuous** - requests join and leave every decode step (vLLM-style scheduling) still with contiguous KV.
4. **paged** - continuous batching plus a block table into a shared physical KV pool.
5. **prefix** - paged KV with reference-counted block reuse when prompts share full blocks.

Greedy outputs match a no-cache reference forward pass token for token (see tests).

## Run

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q -m "not slow"   # allocator, scheduler, KV (fast)
pytest -q                 # full suite including tiny-model correctness

# Poisson loadgen across modes (CPU tiny model; wait for quiet machine)
mini-vllm bench --model tiny --device cpu --num-requests 16 --arrival-rate 50

# Serve OpenAI-compatible streaming completions
mini-vllm serve --model tiny --device cpu --mode continuous
curl -s http://127.0.0.1:8000/v1/completions \
  -H 'content-type: application/json' \
  -d '{"model":"tiny","prompt":"hello","max_tokens":8,"stream":false,"temperature":0}'
```

For GPT-2 small (downloads weights once):

```
mini-vllm bench --model gpt2 --device cpu --num-requests 8 --max-new-tokens 16
# or --device mps when the orchestrator clears a quiet GPU slot
```

On macOS, if linking fails with `tapi error: malformed file`:

```
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk pip install -e ".[dev]"
```

## Layout

```
minivllm/
  block_allocator.py  # physical blocks + prefix refcounts
  kv_cache.py         # contiguous and paged KV storage
  scheduler.py        # naive / static / continuous admission
  model.py            # GPT-2 with pluggable KV attention
  engine.py           # mode orchestration
  loadgen.py          # Poisson arrivals + metrics
  server.py           # /v1/completions (SSE)
  cli.py              # mini-vllm serve | bench
tests/                # allocator, scheduler, correctness, API
results/              # bench JSON from real runs
```
