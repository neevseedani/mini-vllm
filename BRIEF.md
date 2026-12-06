# mini-vllm brief

A small LLM inference server that shows the two ideas behind vLLM: continuous batching and a paged KV cache.

## Scope
- Model: a small open model (GPT-2 small or a ~100M-1B Llama-style model) in PyTorch; runs on MPS locally, CUDA optional.
- Baselines: one request at a time, static batching. Then continuous batching (requests join and leave each step), then a paged KV cache with a block table, then prefix sharing.
- OpenAI-compatible streaming endpoint.
- Load generator with Poisson arrivals; report throughput (tokens/s), time to first token and inter-token latency p50/p99 for each stage.
- Correctness: greedy outputs match the reference model token for token.

## Done when
Results table from real runs with the machine noted; tests for scheduler and block allocator; README explains each step plainly.
