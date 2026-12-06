"""Inspection through MLX: the same Qwen3-VL 8B (4-bit) as Ollama, with three settings Ollama does not allow.

- Photo size: Ollama scales each photo to about 1,050 tokens; here the cover and one other
  photo are 336 px (about 110 tokens each) and the label cropped by OCR is 448 px, to read the brand.
- The instructions (about 980 tokens, the same for every listing) are read once and kept in cache:
  mlx-vlm reuses a prompt prefix only if what follows is text alone, so it is handed the cache and the
  M-RoPE positions computed on the full prompt (photos have 2D positions there).
- The answer is guided by the JSON schema (llguidance) with "jump-forward": the tokens the grammar
  imposes (key names, quotes, punctuation) are appended without making the model write them, several per step; the
  answer is always valid JSON.

macOS (Apple Silicon) only.
"""

import json
import time
from typing import Any

from PIL import Image

MODEL = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
PHOTO_SIDE = 336
LABEL_SIDE = 448
MAX_TOKENS = 700  # a sheet takes ~40 tokens guided (153 at most in free JSON)
_USER_TURN = "<|im_start|>user"


def sized(im: Image.Image, side: int) -> Image.Image:
    im = im.convert("RGB")
    im.thumbnail((side, side))
    return im


_loaded: dict[str, Any] = {}


def loaded(model: str = MODEL) -> tuple[Any, Any]:
    """The model and its processor, loaded once for all calls (inspection, avowed defects, price)."""
    if model not in _loaded:
        from mlx_vlm import load

        _loaded[model] = load(model)
    return _loaded[model]


def _llg_tokenizer(tok: Any) -> Any:
    """The vocabulary seen by llguidance (about 1.5 s to build): once per process."""
    if "llg" not in _loaded:
        import llguidance.hf

        _loaded["llg"] = llguidance.hf.from_tokenizer(tok)
    return _loaded["llg"]


MAX_STRING = 600  # characters: no answer text should exceed it, a price explanation takes ~350


def capped(schema: Any) -> Any:
    """The schema with a maximum length on every text that has none: guided, the model can no longer fill
    a field up to the token limit."""
    if isinstance(schema, dict):
        out = {k: capped(v) for k, v in schema.items()}
        if out.get("type") == "string" and "enum" not in out and "maxLength" not in out:
            out["maxLength"] = MAX_STRING
        return out
    if isinstance(schema, list):
        return [capped(v) for v in schema]
    return schema


class Inspector:
    """The `system` instructions are read once and kept in cache; `__call__` reads one listing (text, photos if there
    are any) and returns the answer. With `schema`, the answer follows that JSON schema (guided decoding, jump-forward). One
    instance per call type, the model is shared."""

    def __init__(self, system: str, schema: dict[str, Any] | None = None, model: str = MODEL):
        import mlx.core as mx
        from mlx_vlm.models.cache import make_prompt_cache

        self.mx = mx
        self.model, self.processor = loaded(model)
        self.lm, self.tok = self.model.language_model, self.processor.tokenizer
        self.system = system
        self.stop = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}
        self.grammar = None
        if schema is not None:
            import llguidance as llg

            self.llg_tok = _llg_tokenizer(self.tok)
            # Free whitespace: the model keeps its usual layout (indented JSON), the grammar enforces the
            # structure. Forced to compact JSON, it would close the defects list as soon as it opened it (no avowed defect
            # found, where the free layout finds them). But bounded: when it wants to close an object
            # before a required key, it would write endless whitespace (700 tokens, 35 s); after 20, only the
            # comma remains allowed and the missing key is imposed.
            self.grammar = llg.JsonCompiler(whitespace_pattern=r"[\x20\x0A]{0,20}").compile(json.dumps(capped(schema)))
        self.prefix = self._prompt(".", 0).split(_USER_TURN)[0]
        self.prefix_ids = self.tok.encode(self.prefix, add_special_tokens=False)
        self.cache = make_prompt_cache(self.lm)
        self.lm(mx.array([self.prefix_ids]), cache=self.cache)
        mx.eval([c.state for c in self.cache])

    def _prompt(self, user: str, n_images: int) -> str:
        from mlx_vlm.prompt_utils import apply_chat_template

        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
        return apply_chat_template(self.processor, self.model.config, messages, num_images=n_images)

    def _masked(self, logits: Any, matcher: Any) -> Any:
        import numpy as np

        bias = np.frombuffer(matcher.compute_logit_bias(), dtype=np.uint8)
        allowed = np.zeros(logits.shape[-1], dtype=bool)
        allowed[: len(bias)] = bias > 0
        return self.mx.where(self.mx.array(allowed), logits, -self.mx.inf)

    def __call__(self, user: str, images: list[Image.Image]) -> tuple[str, dict[str, Any]]:
        """Greedy answer to one prompt with its photos; returns the text and its timing. The instructions stay in
        the KV cache from one call to the next; with a grammar the answer follows the JSON schema, and the tokens it
        imposes are fed in one pass."""
        from mlx_vlm.utils import prepare_inputs

        mx, n = self.mx, len(self.prefix_ids)
        for c in self.cache:  # restart from the instructions alone
            if c.offset > n:
                c.trim(c.offset - n)
        self.lm._rope_deltas = self.lm._position_ids = None
        prompt = self._prompt(user, len(images))
        assert prompt.startswith(self.prefix)
        t0 = time.monotonic()
        inputs = prepare_inputs(
            self.processor,
            images=images or None,
            prompts=prompt[len(self.prefix) :],
            image_token_index=getattr(self.model.config, "image_token_index", None),
        )
        suffix = inputs["input_ids"]
        position_ids, rope_deltas = self.lm.get_rope_index(
            mx.concatenate([mx.array([self.prefix_ids]), suffix], axis=1), inputs.get("image_grid_thw"), None, None
        )
        extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        emb = self.model.get_input_embeddings(suffix, inputs.get("pixel_values"), **extra)
        kw = {k: v for k, v in emb.to_dict().items() if k != "inputs_embeds" and v is not None}
        kw |= {"position_ids": position_ids, "rope_deltas": rope_deltas}  # positions of the full prompt
        logits = self.lm(suffix, inputs_embeds=emb.inputs_embeds, cache=self.cache, **kw).logits[:, -1, :]
        matcher = None
        if self.grammar is not None:
            import llguidance as llg

            matcher = llg.LLMatcher(self.llg_tok, self.grammar)
        tokens: list[int] = []
        passes = 0
        while len(tokens) < MAX_TOKENS:
            if matcher is not None:
                logits = self._masked(logits, matcher)
            t = int(mx.argmax(logits, axis=-1).item())
            if t in self.stop:
                break
            feed = [t]
            if matcher is not None:
                matcher.consume_token(t)
                ff = matcher.compute_ff_tokens()  # imposed by the grammar: read in one go, not written one by one
                matcher.consume_tokens(ff)
                feed += ff
            tokens += feed
            if matcher is not None and matcher.is_stopped():
                break
            logits = self.lm(mx.array([feed]), cache=self.cache).logits[:, -1, :]
            passes += 1
        return self.tok.decode(tokens), {
            "prompt_tokens": int(suffix.shape[1]),
            "output_tokens": len(tokens),
            "passes": passes,
            "seconds": round(time.monotonic() - t0, 1),
        }
