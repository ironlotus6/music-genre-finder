"""
llm_providers.py  -  OpenAI-compatible provider support for genre_finder

Lets the genre synthesis run against ANY endpoint that speaks the OpenAI
chat-completions protocol, which covers all the no-cost options:

  Ollama (fully offline)   --base-url http://localhost:11434/v1
  Groq (free tier)         --base-url https://api.groq.com/openai/v1
  Google Gemini (free)     --base-url https://generativelanguage.googleapis.com/v1beta/openai
  OpenRouter (free models) --base-url https://openrouter.ai/api/v1

API key is read from the OPENAI_API_KEY environment variable (any of the
above except Ollama needs one — for Ollama it can stay unset).

Uses only the standard library (urllib) — no extra pip installs.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request


def _strip_code_fences(text: str) -> str:
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
        text = text.strip()
    return text


class QuotaError(RuntimeError):
    """Raised when a provider says the quota/rate limit is exhausted."""


def _post_chat(base_url: str, model: str, system: str, messages: list[dict],
               tries: int = 3, timeout: int | None = None,
               api_key: str | None = None) -> str:
    if timeout is None:
        # Local reasoning models with big contexts can legitimately take
        # many minutes per reply. Override with $env:LLM_TIMEOUT (seconds).
        timeout = int(os.getenv("LLM_TIMEOUT", "900"))
    """POST /chat/completions with retry on transient failures. Returns text."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}] + messages,
        # Reasoning models (Qwen3, DeepSeek R1, ...) burn output tokens on
        # thinking before the JSON, so leave generous headroom.
        "max_tokens": int(os.getenv("LLM_MAX_TOKENS", "6144")),
        "temperature": 0.3,
    }
    headers = {"Content-Type": "application/json"}
    key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"

    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"),
                headers=headers, method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = body["choices"][0]["message"]
            content = (msg.get("content") or "").strip()
            if not content:
                # Reasoning models can exhaust max_tokens inside the think
                # block; the draft answer sometimes lives in reasoning_content.
                content = (msg.get("reasoning_content") or "").strip()
            # Strip inline reasoning blocks if the server didn't separate them
            # (Qwen uses <think>, Gemma uses <thought>, others vary).
            if "<think" in content or "<thought" in content:
                import re
                content = re.sub(r"<(think|thinking|thought)>.*?</\1>", "", content,
                                 flags=re.DOTALL).strip()
                # Unclosed block (cut off by max_tokens): drop from the tag on.
                content = re.sub(r"<(think|thinking|thought)>.*$", "", content,
                                 flags=re.DOTALL).strip()
            return content
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            # Daily-quota exhaustion won't recover by waiting — fail fast so
            # a failover chain can move to the next provider.
            if e.code == 429 and ("quota" in detail.lower() or "daily" in detail.lower() or "exceeded" in detail.lower()):
                raise QuotaError(f"quota exhausted at {base_url}: {detail[:150]}") from e
            if e.code in (429, 500, 502, 503, 529) and attempt < tries - 1:
                wait = 2 ** attempt * 10  # free tiers rate-limit hard; be patient
                print(f"      HTTP {e.code} from {url}, retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
                last = e
                continue
            if e.code == 429:
                raise QuotaError(f"rate limit at {base_url} persisted through retries: {detail[:150]}") from e
            raise RuntimeError(f"LLM endpoint error HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < tries - 1:
                wait = 2 ** attempt * 5
                print(f"      connection problem ({e}), retrying in {wait}s...", file=sys.stderr)
                time.sleep(wait)
                last = e
                continue
            raise RuntimeError(
                f"Could not reach {url} — if using Ollama, is `ollama serve` running "
                f"and the model pulled (`ollama pull <model>`)?") from e
    raise last  # type: ignore[misc]


def call_with_failover(system: str, user_prompt: str, providers: list[dict],
                       validate=None, no_think: bool = False) -> dict:
    """Try each provider in order; move to the next on quota exhaustion or
    persistent errors. Each provider dict:
        {"base_url": "...", "model": "...", "api_key_env": "GROQ_API_KEY"}
    api_key_env names the environment variable holding that provider's key
    (omit or leave empty for keyless endpoints like LM Studio/Ollama).
    """
    errors = []
    for p in providers:
        base_url, model = p["base_url"], p["model"]
        key = os.getenv(p.get("api_key_env", "") or "", "") if p.get("api_key_env") else None
        try:
            result = call_openai_compat(system, user_prompt, model, base_url,
                                        validate=validate, no_think=no_think,
                                        api_key=key)
            result.setdefault("_provider_used", f"{model} @ {base_url}")
            return result
        except QuotaError as e:
            print(f"      {model}: {e} -> failing over to next provider", file=sys.stderr)
            errors.append(str(e))
        except Exception as e:
            print(f"      {model} failed ({e}) -> failing over to next provider", file=sys.stderr)
            errors.append(str(e))
    raise RuntimeError("All providers failed:\n  " + "\n  ".join(errors))


def call_openai_compat(system: str, user_prompt: str, model: str, base_url: str,
                       validate=None, no_think: bool = False,
                       api_key: str | None = None) -> dict:
    if no_think:
        # Qwen3-family soft switch: skips the reasoning block (~5-10x faster).
        # Harmless no-op text for models that don't recognize it.
        user_prompt = user_prompt + "\n/no_think"
    """Full synthesis round: send prompt, parse JSON, one corrective retry
    for invalid JSON or a failed `validate(result)` check (validate returns
    a correction message or None). Mirrors genre_finder.call_llm behavior."""
    messages = [{"role": "user", "content": user_prompt}]

    for round_ in range(2):
        text = _strip_code_fences(_post_chat(base_url, model, system, messages,
                                             api_key=api_key).strip())
        try:
            result = json.loads(text)
        except json.JSONDecodeError:
            # Salvage: models often wrap the JSON in prose. Take the outermost
            # {...} span and try that before burning a retry round.
            first, last = text.find("{"), text.rfind("}")
            if first != -1 and last > first:
                try:
                    result = json.loads(text[first:last + 1])
                except json.JSONDecodeError:
                    result = None
            else:
                result = None
        if result is None:
            e = f"no parseable JSON object in a {len(text)}-char reply"
            if round_ == 0:
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That was not valid JSON ({e}). Return ONLY the corrected JSON object."},
                ]
                continue
            raise RuntimeError(f"LLM returned invalid JSON twice (model {model}; {e}). Last output began: {text[:200]!r}")

        correction = validate(result) if validate else None
        if correction is None:
            return result
        if round_ == 0:
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": correction},
            ]
        else:
            result.setdefault("_warnings", []).append(correction)
            print(f"      WARN: {correction}", file=sys.stderr)
            return result
    return result
