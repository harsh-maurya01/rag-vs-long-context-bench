"""One function every system and grader uses to call a language model.

generate(prompt, model, system=None, ...) -> record dict with text, token counts, cost, latency.

Providers
  claude-*          Anthropic API (official SDK). Needs ANTHROPIC_API_KEY (or `ant auth login`).
  openai:<model>    Any OpenAI-compatible server, e.g. vLLM serving Qwen3 or an OpenAI model
                    for the judge. Reads OPENAI_BASE_URL and OPENAI_API_KEY.

Every response is cached on disk (cache/llm/), keyed by everything that can change the
output, so a rerun costs nothing and returns the same text. Sampling parameters are not
sent to Claude (the API no longer accepts them); reproducibility comes from the cache.

Prompt structure for caching: pass the shared, long part (the corpus) as `context` and the
per-question part as `prompt`. The context goes first with a cache breakpoint, so questions
that share a corpus re-read it from the provider's cache.
"""
import hashlib
import json
import os
import time
from pathlib import Path

CACHE_DIR = Path("cache") / "llm"

# USD per million tokens: input, output, cache read. Check current prices before big runs.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
CONTEXT_LIMIT = {"claude-opus-5-5": 1_000_000, "claude-sonnet-5-5": 1_000_000,
                 "claude-haiku-5-5": 1_000_000}
# Haiku 5.5 charges more per token when the prompt is over 100K tokens
LONG_PROMPT = {"claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05))}
BATCH_DISCOUNT = 0.5


def _key(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _cache_get(key):
    p = CACHE_DIR / key[:2] / f"{key}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _cache_put(key, record):
    p = CACHE_DIR / key[:2] / f"{key}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def cost_of(model, tokens_in, tokens_out, cache_read=0, cache_write=0, batch=False):
    if model not in PRICES:
        return 0.0
    p_in, p_out, p_read = PRICES[model]
    if model in LONG_PROMPT and tokens_in + cache_read + cache_write > LONG_PROMPT[model][0]:
        p_in, p_out, p_read = LONG_PROMPT[model][1]
    usd = ((tokens_in * p_in + cache_write * p_in * 1.25 + cache_read * p_read
            + tokens_out * p_out) / 1e6)
    return usd * (BATCH_DISCOUNT if batch else 1.0)


def estimate_tokens(text):
    """Rough count for planning only (about 3.5 characters per token for English papers).
    Use count_tokens() for anything that decides whether a prompt fits."""
    return int(len(text) / 3.5) + 1


def build_request(prompt, model, system=None, context=None, max_tokens=4000, effort="medium",
                  cache_context=True):
    """The exact Messages API parameters. Also used to build Batch API requests."""
    content = []
    if context:
        block = {"type": "text", "text": context}
        if cache_context:   # only worth it when other requests share this exact context
            block["cache_control"] = {"type": "ephemeral"}
        content.append(block)
    content.append({"type": "text", "text": prompt})
    params = {"model": model, "max_tokens": max_tokens,
              "messages": [{"role": "user", "content": content}],
              "output_config": {"effort": effort}}
    if system:
        params["system"] = system
    return params


def cache_key(params):
    return _key({"v": 1, **params})


def _text_of(message):
    return "".join(b.text for b in message.content if b.type == "text")


def record_from_message(message, model, latency, batch=False):
    u = message.usage
    cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
    cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
    return {"text": _text_of(message), "model": model, "stop_reason": message.stop_reason,
            "tokens_in": u.input_tokens + cache_read + cache_write,
            "tokens_in_uncached": u.input_tokens, "cache_read_tokens": cache_read,
            "cache_write_tokens": cache_write, "tokens_out": u.output_tokens,
            "cost": cost_of(model, u.input_tokens, u.output_tokens, cache_read, cache_write, batch),
            "latency": latency, "batch": batch, "request_id": getattr(message, "_request_id", None)}


_clients = {}


def _anthropic():
    if "anthropic" not in _clients:
        import anthropic
        _clients["anthropic"] = anthropic.Anthropic(max_retries=5, timeout=900)
    return _clients["anthropic"]


def _openai():
    if "openai" not in _clients:
        from openai import OpenAI
        _clients["openai"] = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"),
                                    api_key=os.environ.get("OPENAI_API_KEY", "none"))
    return _clients["openai"]


def _openai_call(**kwargs):
    """One chat completion with the pacing and retries a free tier needs.

    OPENAI_MIN_INTERVAL   seconds between requests (e.g. 6 for a 10-requests-per-minute limit)
    OPENAI_REASONING_EFFORT  passed as reasoning_effort when set (Gemini: none|low|medium|high)
    Rate-limit and server errors are retried with backoff up to ~20 minutes, then raised; the run
    can simply be restarted later (finished answers come from the disk cache for free).
    """
    import openai
    if os.environ.get("OPENAI_REASONING_EFFORT"):
        kwargs["reasoning_effort"] = os.environ["OPENAI_REASONING_EFFORT"]
    gap = float(os.environ.get("OPENAI_MIN_INTERVAL", "0"))
    wait = 10.0
    for attempt in range(8):
        since = time.time() - _last_call[0]
        if since < gap:
            time.sleep(gap - since)
        _last_call[0] = time.time()
        try:
            return _openai().chat.completions.create(**kwargs)
        except (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError) as e:
            if attempt == 7:
                raise
            print(f"{type(e).__name__}; retrying in {wait:.0f}s")
            time.sleep(wait)
            wait = min(wait * 2, 300)


_last_call = [0.0]


def generate(prompt, model, system=None, context=None, max_tokens=4000, effort="medium",
             cache_context=True, use_cache=True, dry_run=False):
    params = build_request(prompt, model, system, context, max_tokens, effort, cache_context)
    key = cache_key(params)
    if use_cache and (hit := _cache_get(key)):
        return {**hit, "cached": True}
    if _collect is not None and model.startswith("claude-"):
        _collect[key] = params
        raise Collected()
    if dry_run:
        n = estimate_tokens((system or "") + (context or "") + prompt)
        return {"text": "", "model": model, "tokens_in": n, "tokens_out": 0,
                "cost": cost_of(model, n, 0), "latency": 0.0, "cached": False, "dry_run": True}

    t = time.perf_counter()
    if model.startswith("claude-"):
        # Streaming avoids HTTP timeouts on very long inputs; we only need the final message.
        with _anthropic().messages.stream(**params) as stream:
            message = stream.get_final_message()
        if message.stop_reason == "refusal":
            record = {"text": "", "model": model, "stop_reason": "refusal",
                      "tokens_in": message.usage.input_tokens, "tokens_out": message.usage.output_tokens,
                      "cost": cost_of(model, message.usage.input_tokens, message.usage.output_tokens),
                      "latency": time.perf_counter() - t}
        else:
            record = record_from_message(message, model, time.perf_counter() - t)
    elif model.startswith("openai:"):
        name = model.split(":", 1)[1]
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": (context + "\n\n" if context else "") + prompt}]
        r = _openai_call(model=name, messages=messages, max_tokens=max_tokens, temperature=0)
        text = r.choices[0].message.content or ""
        if "</think>" in text:          # Qwen3-style thinking models put their reasoning first
            text = text.split("</think>", 1)[1].strip()
        record = {"text": text, "model": model,
                  "stop_reason": r.choices[0].finish_reason,
                  "tokens_in": r.usage.prompt_tokens, "tokens_out": r.usage.completion_tokens,
                  "cost": 0.0, "latency": time.perf_counter() - t}
        # Local servers (Ollama) silently cut prompts longer than their context setting.
        sent = estimate_tokens((system or "") + (context or "") + prompt)
        if r.usage.prompt_tokens < 0.8 * sent:
            record["input_truncated"] = True
            print(f"WARNING: {model} read {r.usage.prompt_tokens} of ~{sent} prompt tokens; "
                  "raise the server's context length (OLLAMA_CONTEXT_LENGTH)")
    else:
        raise ValueError(f"unknown model provider: {model}")
    record["cached"] = False
    if use_cache:
        _cache_put(key, record)
    return record


def count_tokens(params):
    """Exact input token count from the API (Claude models only)."""
    p = {k: v for k, v in params.items() if k in ("model", "messages", "system")}
    return _anthropic().messages.count_tokens(**p).input_tokens


def store_batch_result(params, record):
    _cache_put(cache_key(params), record)


# ---- Message Batches API (50% cheaper, results within 24h) --------------------------------
# `ra-bench run --batch` first runs every config in "collect" mode: generate() records the
# request instead of calling the API. All collected requests are sent as batches, results
# are written into the same disk cache, and a normal re-run then reads everything from cache.

class Collected(Exception):
    pass


_collect = None


def start_collecting():
    global _collect
    _collect = {}


def submit_collected_and_wait(poll_seconds=60, chunk=10_000):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    global _collect
    pending, _collect = _collect or {}, None
    claude = {k: p for k, p in pending.items() if p["model"].startswith("claude-")}
    items = list(claude.items())
    for start in range(0, len(items), chunk):
        part = items[start:start + chunk]
        batch = _anthropic().messages.batches.create(requests=[
            Request(custom_id=k[:64], params=MessageCreateParamsNonStreaming(**p)) for k, p in part])
        print(f"submitted batch {batch.id} with {len(part)} requests", flush=True)
        while (b := _anthropic().messages.batches.retrieve(batch.id)).processing_status != "ended":
            time.sleep(poll_seconds)
        lookup = {k[:64]: (k, p) for k, p in part}
        for res in _anthropic().messages.batches.results(batch.id):
            if res.result.type != "succeeded":
                print("not succeeded:", res.custom_id, res.result.type)
                continue
            key, params = lookup[res.custom_id]
            rec = record_from_message(res.result.message, params["model"], 0.0, batch=True)
            rec["cached"] = False
            _cache_put(key, rec)
    return len(items)
