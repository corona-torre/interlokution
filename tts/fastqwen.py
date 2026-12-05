"""Speed-up for Qwen3-TTS (official qwen-tts package), written for Interlokution.

The talker predicts one audio frame per step (12.5 frames/s); for each frame a small "code
predictor" (5 layers) fills 15 more codebooks. The package runs that inner loop through
transformers' generate() with a DynamicCache: ~100 ms of Python/launch overhead per frame.
Here the inner loop runs on a fixed-size StaticCache and the one-token decode step is compiled
with torch.compile(mode="reduce-overhead") (CUDA graphs). Same weights, same sampling.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
from transformers import StaticCache


def _sample(logits, do_sample, top_k, top_p, temperature):
    logits = logits[:, -1, :].float()
    if not do_sample:
        return logits.argmax(-1, keepdim=True)
    logits = logits / max(float(temperature or 1.0), 1e-5)
    if top_k:
        kth = torch.topk(logits, int(top_k), dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and float(top_p) < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True, dim=-1)
        probs = sorted_logits.softmax(-1)
        remove = probs.cumsum(-1) - probs > float(top_p)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1)


class FastCodePredictor:
    def __init__(self, cp, compile_step: bool = True):
        self.cp = cp
        self.groups = len(cp.lm_head)  # 15 codebooks after the first
        dev = next(cp.parameters()).device
        self.cache = StaticCache(config=cp.config, max_cache_len=self.groups + 1)
        self.pos = [torch.tensor([i], device=dev) for i in range(self.groups + 1)]
        self.prefill_pos = torch.arange(2, device=dev)
        self._step = torch.compile(self._decode, mode="reduce-overhead", fullgraph=False) if compile_step else self._decode

    def _decode(self, emb, pos):
        out = self.cp.model(inputs_embeds=emb, past_key_values=self.cache, cache_position=pos,
                            position_ids=pos.unsqueeze(0), use_cache=True)
        return out.last_hidden_state

    @torch.inference_mode()
    def generate(self, inputs_embeds, max_new_tokens=None, do_sample=True, top_p=None, top_k=None,
                 temperature=None, **_):
        cp = self.cp
        self.cache.reset()
        x = cp.small_to_mtp_projection(inputs_embeds)
        h = cp.model(inputs_embeds=x, past_key_values=self.cache, cache_position=self.prefill_pos,
                     position_ids=self.prefill_pos.unsqueeze(0), use_cache=True).last_hidden_state
        tok = _sample(cp.lm_head[0](h[:, -1:]), do_sample, top_k, top_p, temperature)
        toks = [tok]
        n = max_new_tokens or self.groups
        for i in range(1, n):
            emb = cp.small_to_mtp_projection(cp.model.codec_embedding[i - 1](tok))
            h = self._step(emb, self.pos[i + 1]).clone()
            tok = _sample(cp.lm_head[i](h), do_sample, top_k, top_p, temperature)
            toks.append(tok)
        return SimpleNamespace(sequences=torch.cat(toks, dim=-1))


def accelerate(tts_model, compile_step: bool = True) -> FastCodePredictor:
    """Patch a loaded Qwen3TTSModel in place. Returns the fast predictor."""
    cp = tts_model.model.talker.code_predictor
    fast = FastCodePredictor(cp, compile_step)
    cp.generate = fast.generate
    return fast


class FastTalker:
    """Replaces talker.generate(): same per-frame logic as the package's forward(), but the
    28-layer decode step runs on a StaticCache and is compiled with CUDA graphs."""

    def __init__(self, talker, fast_cp: FastCodePredictor, max_len: int = 1536, compile_step: bool = True):
        self.t = talker
        self.cp = talker.code_predictor
        self.fast_cp = fast_cp
        self.max_len = max_len
        self.dev = next(talker.parameters()).device
        self.cache = StaticCache(config=talker.config, max_cache_len=max_len)
        self._step = torch.compile(self._decode, mode="reduce-overhead", fullgraph=False) if compile_step else self._decode

    def _decode(self, emb, position_ids, cache_position):
        out = self.t.model(inputs_embeds=emb, position_ids=position_ids, past_key_values=self.cache,
                           cache_position=cache_position, use_cache=True)
        return out.last_hidden_state

    @torch.inference_mode()
    def generate(self, inputs_embeds, attention_mask=None, trailing_text_hidden=None, tts_pad_embed=None,
                 max_new_tokens=None, min_new_tokens=2, do_sample=True, top_k=50, top_p=1.0, temperature=0.9,
                 subtalker_dosample=True, subtalker_top_k=50, subtalker_top_p=1.0, subtalker_temperature=0.9,
                 eos_token_id=None, repetition_penalty=1.05, suppress_tokens=None, **_):
        t = self.t
        assert inputs_embeds.shape[0] == 1, "batch 1 only"
        L = inputs_embeds.shape[1]
        steps = min(max_new_tokens or 10**9, self.max_len - L - 1)
        self.cache.reset()
        t.rope_deltas = None
        out = t(inputs_embeds=inputs_embeds, attention_mask=attention_mask, past_key_values=self.cache,
                cache_position=torch.arange(L, device=self.dev), use_cache=True, generation_step=-1)
        rope_deltas = t.rope_deltas
        past_hidden = out.past_hidden
        logits = out.logits[:, -1, :]
        suppress = torch.tensor(suppress_tokens or [], device=self.dev, dtype=torch.long)
        generated: list[torch.Tensor] = []
        hidden_states = [((past_hidden,), None)]
        T = trailing_text_hidden.shape[1]
        emb_tab = t.get_input_embeddings()
        cp_emb = self.cp.get_input_embeddings()
        for step in range(steps):
            logits = logits.float()
            if generated and repetition_penalty and repetition_penalty != 1.0:
                prev = torch.cat(generated, dim=-1)
                score = logits.gather(-1, prev)
                score = torch.where(score < 0, score * repetition_penalty, score / repetition_penalty)
                logits = logits.scatter(-1, prev, score)
            if suppress.numel():
                logits[:, suppress] = float("-inf")
            if step < min_new_tokens and eos_token_id is not None:
                logits[:, eos_token_id] = float("-inf")
            tok = _sample(logits.unsqueeze(1), do_sample, top_k, top_p, temperature)
            generated.append(tok)
            if eos_token_id is not None and int(tok) == eos_token_id:
                hidden_states.append(((past_hidden,), torch.full((1, 16), eos_token_id, device=self.dev)))
                break
            last_id_hidden = emb_tab(tok)
            pred = self.fast_cp.generate(torch.cat((past_hidden, last_id_hidden), dim=1),
                                         do_sample=subtalker_dosample, top_p=subtalker_top_p,
                                         top_k=subtalker_top_k, temperature=subtalker_temperature)
            seq = pred.sequences
            codec_ids = torch.cat((tok, seq), dim=-1)
            codec_hiddens = torch.cat([last_id_hidden] + [cp_emb[i](seq[..., i:i + 1]) for i in range(seq.shape[-1])], dim=1)
            emb = codec_hiddens.sum(1, keepdim=True)
            emb = emb + (trailing_text_hidden[:, step].unsqueeze(1) if step < T else tts_pad_embed)
            cache_position = torch.tensor([L + step], device=self.dev)
            position_ids = (cache_position + rope_deltas).view(1, 1, 1).expand(3, 1, 1)
            h = self._step(emb, position_ids, cache_position).clone()
            past_hidden = h[:, -1:, :]
            hidden_states.append(((past_hidden,), codec_ids))
            logits = t.codec_head(h)[:, -1, :]
        return SimpleNamespace(hidden_states=hidden_states, sequences=torch.cat(generated, dim=-1))


def accelerate_all(tts_model, compile_step: bool = True):
    fast_cp = accelerate(tts_model, compile_step)
    talker = tts_model.model.talker
    ft = FastTalker(talker, fast_cp, compile_step=compile_step)
    talker.generate = ft.generate
    return ft


class CPUEmbedding(torch.nn.Module):
    """An embedding table kept in system RAM. The talker's text table (151936 x 2048, ~600 MB in
    bf16) is only read a few rows per sentence, so it does not need to occupy GPU memory."""

    def __init__(self, emb: torch.nn.Embedding, device):
        super().__init__()
        self.emb = emb.to("cpu")
        self.device = device

    def forward(self, ids):
        return self.emb(ids.to("cpu")).to(self.device, non_blocking=True)


def offload_text_embedding(tts_model) -> None:
    talker_model = tts_model.model.talker.model
    dev = next(talker_model.layers.parameters()).device
    talker_model.text_embedding = CPUEmbedding(talker_model.text_embedding, dev)
    torch.cuda.empty_cache()
