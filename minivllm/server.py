"""OpenAI-compatible streaming completions endpoint."""

from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any, AsyncIterator, Iterator

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from minivllm.engine import Engine, EngineConfig
from minivllm.model import GPT2LMHeadModel


class CompletionRequest(BaseModel):
    model: str = "gpt2"
    prompt: str | list[int]
    max_tokens: int = Field(default=32, ge=1, le=512)
    stream: bool = True
    temperature: float = 0.0  # greedy only for now


def create_app(
    engine: Engine | None = None,
    tokenizer=None,
    model_name: str = "tiny",
    device: str = "cpu",
    mode: str = "continuous",
) -> FastAPI:
    app = FastAPI(title="mini-vllm", version="0.1.0")
    lock = threading.Lock()
    state: dict[str, Any] = {
        "engine": engine,
        "tokenizer": tokenizer,
        "model_name": model_name,
        "device": device,
        "mode": mode,
    }

    def _ensure() -> tuple[Engine, Any]:
        if state["engine"] is None:
            if model_name == "tiny":
                model = GPT2LMHeadModel.tiny_random(device=device)
                tok = _TinyTokenizer(model.config.vocab_size)
            else:
                from transformers import AutoTokenizer

                model = GPT2LMHeadModel.from_pretrained(model_name, device=device)
                tok = AutoTokenizer.from_pretrained(model_name)
            state["engine"] = Engine(
                model,
                EngineConfig(mode=mode, device=device, eos_token_id=tok.eos_token_id),
            )
            state["tokenizer"] = tok
        return state["engine"], state["tokenizer"]

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "mode": state["mode"]}

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest):
        if body.temperature != 0.0:
            raise HTTPException(
                400, "only greedy decoding (temperature=0) is supported"
            )
        eng, tok = _ensure()
        if isinstance(body.prompt, str):
            prompt_ids = tok.encode(body.prompt)
        else:
            prompt_ids = list(body.prompt)

        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        def _generate() -> list[int]:
            with lock:
                return list(
                    eng.generate_stream(request_id, prompt_ids, body.max_tokens)
                )

        if not body.stream:
            tokens = _generate()
            text = tok.decode(tokens)
            return {
                "id": request_id,
                "object": "text_completion",
                "created": created,
                "model": body.model,
                "choices": [
                    {"text": text, "index": 0, "finish_reason": "stop"}
                ],
            }

        def token_iter() -> Iterator[int]:
            with lock:
                yield from eng.generate_stream(
                    request_id, prompt_ids, body.max_tokens
                )

        async def event_gen() -> AsyncIterator[dict]:
            for token_id in token_iter():
                piece = tok.decode([token_id])
                chunk = {
                    "id": request_id,
                    "object": "text_completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [
                        {"text": piece, "index": 0, "finish_reason": None}
                    ],
                }
                yield {"event": "message", "data": json.dumps(chunk)}
            final = {
                "id": request_id,
                "object": "text_completion.chunk",
                "created": created,
                "model": body.model,
                "choices": [{"text": "", "index": 0, "finish_reason": "stop"}],
            }
            yield {"event": "message", "data": json.dumps(final)}
            yield {"event": "message", "data": "[DONE]"}

        return EventSourceResponse(event_gen())

    return app


class _TinyTokenizer:
    """Stand-in so the server works without HF downloads in tests."""

    eos_token_id = 0

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        return [min(ord(c), self.vocab_size - 1) for c in text] or [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) if 32 <= i < 127 else "?" for i in ids)
