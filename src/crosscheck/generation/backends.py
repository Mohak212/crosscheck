"""Generation backends sharing one interface (SPEC §4.2).

Demo version: only the OpenAI-compatible API backend (via LiteLLM → Groq / OpenRouter).
VLLMBackend / HFBackend for the GPU experiments plug in here later with the same `generate`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import asdict, dataclass

from ..cache import DiskCache

log = logging.getLogger(__name__)


@dataclass
class Generation:
    text: str
    token_logprobs: list[float] | None
    n_tokens: int
    latency_s: float
    cached: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class RateLimiter:
    """Spaces out requests so each key stays under `rpm` requests per minute."""

    def __init__(self):
        self._next_time: dict[str, float] = {}
        self._lock = threading.Lock()

    def wait(self, key: str, rpm: float) -> None:
        interval = 60.0 / rpm
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_time.get(key, now))
            self._next_time[key] = slot + interval
        delay = slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)


RATE_LIMITER = RateLimiter()

_RETRYABLE = ("ratelimit", "rate limit", "429", "timeout", "timed out", "503", "502", "500", "overloaded",
              "serviceunavailable", "internalserver", "apiconnection", "connection")


def _is_retryable(err: Exception) -> bool:
    text = f"{type(err).__name__} {err}".lower()
    return any(tok in text for tok in _RETRYABLE)


def call_chat(litellm_model: str, messages: list[dict], *, temperature: float, max_tokens: int,
              top_p: float = 1.0, rpm: float = 30, timeout_s: float = 60, max_retries: int = 6,
              logprobs: bool = False, extra: dict | None = None):
    """One chat completion with client-side rate limiting and exponential backoff on retryable errors."""
    import litellm

    litellm.suppress_debug_info = True
    kwargs = dict(model=litellm_model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                  timeout=timeout_s, num_retries=0)
    if temperature > 0:
        kwargs["top_p"] = top_p
    if logprobs:
        kwargs["logprobs"] = True
    if extra:
        kwargs.update(extra)

    for attempt in range(max_retries + 1):
        RATE_LIMITER.wait(litellm_model, rpm)
        start = time.monotonic()
        try:
            resp = litellm.completion(**kwargs)
            return resp, time.monotonic() - start
        except Exception as err:
            if attempt == max_retries or not _is_retryable(err):
                raise
            backoff = min(60.0, 2.0 * 2**attempt)
            log.warning("%s: %s (retry %d in %.0fs)", litellm_model, type(err).__name__, attempt + 1, backoff)
            time.sleep(backoff)
    raise RuntimeError("unreachable")


def _extract_logprobs(choice) -> list[float] | None:
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp is not None else None
    if not content:
        return None
    values = [getattr(t, "logprob", None) for t in content]
    values = [v for v in values if v is not None and not math.isinf(v)]
    return values or None


class APIBackend:
    """OpenAI-compatible hosted model (Groq, OpenRouter, Together, ...) through LiteLLM."""

    def __init__(self, key: str, model_cfg: dict, gen_cfg: dict, cache: DiskCache):
        self.key = key
        self.litellm_model = model_cfg["litellm"]
        self.label = model_cfg.get("label", key)
        self.no_system = bool(model_cfg.get("no_system", False))
        self.rpm = float(model_cfg.get("rpm", 30))
        self.extra = dict(model_cfg.get("extra") or {})
        self.max_tokens_extra = int(model_cfg.get("max_tokens_extra", 0))  # headroom for hidden reasoning tokens
        self.gen_cfg = gen_cfg
        self.cache = cache

    def generate_one(self, messages: list[dict], *, temperature: float, max_tokens: int, sample_idx: int = 0) -> Generation:
        top_p = self.gen_cfg.get("top_p", 0.95) if temperature > 0 else 1.0
        want_lp = bool(self.gen_cfg.get("request_logprobs", False))
        payload = {"model": self.litellm_model, "messages": messages, "temperature": temperature, "top_p": top_p,
                   "max_tokens": max_tokens, "sample_idx": sample_idx, "logprobs": want_lp,
                   "extra": self.extra, "max_tokens_extra": self.max_tokens_extra}
        hit = self.cache.get("gen", payload)
        if hit is not None:
            return Generation(**{**hit, "cached": True})

        resp, latency = call_chat(self.litellm_model, messages, temperature=temperature,
                                  max_tokens=max_tokens + self.max_tokens_extra, extra=self.extra,
                                  top_p=top_p, rpm=self.rpm, timeout_s=self.gen_cfg.get("timeout_s", 60),
                                  max_retries=self.gen_cfg.get("max_retries", 6), logprobs=want_lp)
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        usage = getattr(resp, "usage", None)
        n_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        gen = Generation(text=text, token_logprobs=_extract_logprobs(choice), n_tokens=n_tokens, latency_s=round(latency, 3))
        self.cache.set("gen", payload, {k: v for k, v in gen.to_dict().items() if k != "cached"})
        return gen

    def generate(self, prompts: list[list[dict]], n: int, temperature: float, max_tokens: int,
                 logprobs: bool = True) -> list[list[Generation]]:
        """Common interface: n outputs per prompt. `logprobs` is controlled by the config for API models."""
        return [[self.generate_one(p, temperature=temperature, max_tokens=max_tokens, sample_idx=i) for i in range(n)]
                for p in prompts]
