"""GPT-2 with pluggable contiguous / paged KV attention."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from minivllm.kv_cache import ContiguousKVCache, PagedKVCache


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    n_positions: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    layer_norm_epsilon: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def tiny(cls) -> ModelConfig:
        """Small random config for CPU unit tests (no download)."""
        return cls(
            vocab_size=128,
            n_positions=128,
            n_embd=64,
            n_layer=2,
            n_head=2,
        )

    @classmethod
    def gpt2(cls) -> ModelConfig:
        return cls()


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_embd = config.n_embd
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(
        self,
        x: torch.Tensor,
        layer_idx: int,
        *,
        seq_ids: list[str] | None = None,
        contig_cache: ContiguousKVCache | None = None,
        paged_cache: PagedKVCache | None = None,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        slot_mapping: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [batch, seq, embd]. For decode, seq is usually 1."""
        bsz, seqlen, _ = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = q.view(bsz, seqlen, self.n_head, self.head_dim)
        k = k.view(bsz, seqlen, self.n_head, self.head_dim)
        v = v.view(bsz, seqlen, self.n_head, self.head_dim)

        if paged_cache is not None:
            assert slot_mapping is not None
            assert block_tables is not None
            assert context_lens is not None
            # Flatten tokens across batch for write.
            k_flat = k.reshape(bsz * seqlen, self.n_head, self.head_dim)
            v_flat = v.reshape(bsz * seqlen, self.n_head, self.head_dim)
            paged_cache.write(layer_idx, k_flat, v_flat, slot_mapping)
            max_ctx = int(context_lens.max().item()) if bsz else 0
            k_full, v_full = paged_cache.gather(
                layer_idx, block_tables, context_lens, max_ctx
            )
            # Queries attend over full context. For prefill, q has seqlen>1;
            # for decode, q has seqlen=1 at the end.
            y = _attention(q, k_full, v_full, causal=(seqlen > 1))
        elif contig_cache is not None:
            assert seq_ids is not None
            ys = []
            for i, sid in enumerate(seq_ids):
                ki = k[i]  # [seqlen, heads, dim]
                vi = v[i]
                prev = contig_cache.get(sid, layer_idx)
                if prev is None:
                    k_full, v_full = ki, vi
                    contig_cache.replace_layer(sid, layer_idx, k_full, v_full)
                else:
                    k_full = torch.cat([prev[0], ki], dim=0)
                    v_full = torch.cat([prev[1], vi], dim=0)
                    contig_cache.replace_layer(sid, layer_idx, k_full, v_full)
                qi = q[i : i + 1]  # [1, seqlen, heads, dim]
                # Build mask if needed for padded prefill batches.
                yi = _attention(
                    qi,
                    k_full.unsqueeze(0),
                    v_full.unsqueeze(0),
                    causal=(seqlen > 1),
                )
                ys.append(yi)
            y = torch.cat(ys, dim=0)
        else:
            # No cache: full causal attention within x.
            y = _attention(q, k, v, causal=True)

        y = y.contiguous().view(bsz, seqlen, self.n_embd)
        return self.c_proj(y)


def _attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    """q: [B, Tq, H, D], k/v: [B, Tk, H, D] -> [B, Tq, H, D]."""
    # [B, H, Tq, D] x [B, H, D, Tk]
    q_ = q.transpose(1, 2)
    k_ = k.transpose(1, 2)
    v_ = v.transpose(1, 2)
    scale = 1.0 / math.sqrt(q.shape[-1])
    att = torch.matmul(q_, k_.transpose(-2, -1)) * scale
    if causal:
        tq, tk = q.shape[1], k.shape[1]
        # Align causal mask to the end of k (for decode with cache, Tq=1, Tk=ctx).
        mask = torch.ones(tq, tk, device=q.device, dtype=torch.bool)
        if tq == tk:
            mask = torch.tril(mask)
        else:
            # Prefill into existing cache, or single-token decode: allow all keys
            # up to current position. For decode Tq=1, all keys are valid.
            # For chunked prefill where queries are the new suffix:
            offset = tk - tq
            for i in range(tq):
                mask[i, offset + i + 1 :] = False
        att = att.masked_fill(~mask.view(1, 1, tq, tk), float("-inf"))
    att = F.softmax(att, dim=-1)
    out = torch.matmul(att, v_)
    return out.transpose(1, 2)


class MLP(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.act = nn.GELU(approximate="tanh")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(self.act(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor, layer_idx: int, **attn_kwargs) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), layer_idx, **attn_kwargs)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2LMHeadModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.h = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying
        self.lm_head.weight = self.wte.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **attn_kwargs,
    ) -> torch.Tensor:
        """Return logits [batch, seq, vocab]."""
        x = self.wte(input_ids) + self.wpe(positions)
        for i, block in enumerate(self.h):
            x = block(x, i, **attn_kwargs)
        x = self.ln_f(x)
        return self.lm_head(x)

    @torch.no_grad()
    def greedy_token(self, logits: torch.Tensor) -> torch.Tensor:
        """logits [batch, seq, vocab] or [batch, vocab] -> next token ids [batch]."""
        if logits.dim() == 3:
            logits = logits[:, -1]
        return torch.argmax(logits, dim=-1)

    @classmethod
    def from_pretrained(cls, name: str = "gpt2", device: str | torch.device = "cpu"):
        from transformers import GPT2LMHeadModel as HFModel

        hf = HFModel.from_pretrained(name)
        cfg = hf.config
        config = ModelConfig(
            vocab_size=cfg.vocab_size,
            n_positions=cfg.n_positions,
            n_embd=cfg.n_embd,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            layer_norm_epsilon=cfg.layer_norm_epsilon,
        )
        model = cls(config)
        _load_hf_weights(model, hf)
        model.to(device)
        model.eval()
        return model

    @classmethod
    def tiny_random(cls, seed: int = 0, device: str | torch.device = "cpu"):
        torch.manual_seed(seed)
        model = cls(ModelConfig.tiny())
        model.to(device)
        model.eval()
        return model


def _load_hf_weights(model: GPT2LMHeadModel, hf) -> None:
    sd = hf.state_dict()
    mapped = {}
    mapped["wte.weight"] = sd["transformer.wte.weight"]
    mapped["wpe.weight"] = sd["transformer.wpe.weight"]
    mapped["ln_f.weight"] = sd["transformer.ln_f.weight"]
    mapped["ln_f.bias"] = sd["transformer.ln_f.bias"]

    for i in range(model.config.n_layer):
        p = f"transformer.h.{i}"
        q = f"h.{i}"
        # HF uses Conv1D (transposed vs Linear).
        mapped[f"{q}.ln_1.weight"] = sd[f"{p}.ln_1.weight"]
        mapped[f"{q}.ln_1.bias"] = sd[f"{p}.ln_1.bias"]
        mapped[f"{q}.attn.c_attn.weight"] = sd[f"{p}.attn.c_attn.weight"].t()
        mapped[f"{q}.attn.c_attn.bias"] = sd[f"{p}.attn.c_attn.bias"]
        mapped[f"{q}.attn.c_proj.weight"] = sd[f"{p}.attn.c_proj.weight"].t()
        mapped[f"{q}.attn.c_proj.bias"] = sd[f"{p}.attn.c_proj.bias"]
        mapped[f"{q}.ln_2.weight"] = sd[f"{p}.ln_2.weight"]
        mapped[f"{q}.ln_2.bias"] = sd[f"{p}.ln_2.bias"]
        mapped[f"{q}.mlp.c_fc.weight"] = sd[f"{p}.mlp.c_fc.weight"].t()
        mapped[f"{q}.mlp.c_fc.bias"] = sd[f"{p}.mlp.c_fc.bias"]
        mapped[f"{q}.mlp.c_proj.weight"] = sd[f"{p}.mlp.c_proj.weight"].t()
        mapped[f"{q}.mlp.c_proj.bias"] = sd[f"{p}.mlp.c_proj.bias"]

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    # lm_head tied to wte; ignore missing lm_head.weight if reported.
    missing = [m for m in missing if m != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"weight load issue missing={missing} unexpected={unexpected}")
