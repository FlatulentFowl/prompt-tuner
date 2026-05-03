"""
runner.py — Sends query + system prompt to the configured provider and returns the response text.

Provider auto-detected from RUNNER_MODEL name (gemini-* → google, else → anthropic).
Supported providers: anthropic, google
"""

import os
import time

from rate_limiter import throttle

_MAX_RETRIES = 5
_BACKOFF_BASE = 60



def _run_anthropic(system_prompt: str, messages: list[dict], model: str, api_key: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    delay = _BACKOFF_BASE
    for attempt in range(_MAX_RETRIES):
        try:
            throttle("anthropic")
            response = client.messages.create(
                model=model,
                system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
                max_tokens=4096,
            )
            return response.content[0].text
        except anthropic.RateLimitError:
            if attempt == _MAX_RETRIES - 1:
                raise
            print(f"    [rate limit] waiting {delay}s before retry {attempt + 2}/{_MAX_RETRIES}...")
            time.sleep(delay)
            delay = min(delay * 2, 300)


def _run_google(system_prompt: str, contents: list, model: str, api_key: str) -> str:
    from google import genai
    from google.genai import types
    from google.genai.errors import ClientError
    client = genai.Client(api_key=api_key)
    delay = _BACKOFF_BASE
    for attempt in range(_MAX_RETRIES):
        try:
            throttle("google")
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(system_instruction=system_prompt),
            )
            return response.text
        except ClientError as e:
            if "429" not in str(e):
                raise
            if attempt == _MAX_RETRIES - 1:
                raise
            print(f"    [rate limit] waiting {delay}s before retry {attempt + 2}/{_MAX_RETRIES}...")
            time.sleep(delay)
            delay = min(delay * 2, 300)


def run_test_case(
    system_prompt: str,
    query: str,
    model: str | None = None,
    source_context: str | None = None,
    history: list[dict] | None = None,
) -> str:
    """
    Run a single test case against the configured provider.

    Provider auto-detected from model name (gemini-* → google, else → anthropic).
    Model is read from RUNNER_MODEL env var, overridden by the model arg.

    Args:
        system_prompt:  The system prompt under evaluation.
        query:          The user query from the test case.
        model:          Model override. Falls back to RUNNER_MODEL env var, then DEFAULT_RUNNER_MODEL.
        source_context: Optional transcript or document prepended to the user message.
        history:        Optional prior conversation turns. Each dict needs "role" and "content".

    Returns:
        The assistant response text.
    """
    resolved_model = model or os.environ.get("RUNNER_MODEL")
    if not resolved_model:
        raise RuntimeError("RUNNER_MODEL is not set. Configure it in .env or pass --runner-model.")
    provider = "google" if resolved_model.lower().startswith("gemini") else "anthropic"

    plain_message = f"[Source Context]\n{source_context}\n\n[Query]\n{query}" if source_context else query

    if provider == "google":
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY environment variable is not set.")
        from google.genai import types
        contents = []
        if history:
            for turn in history:
                role = "model" if turn["role"] == "assistant" else "user"
                contents.append(types.Content(role=role, parts=[types.Part(text=turn["content"])]))
        contents.append(types.Content(role="user", parts=[types.Part(text=plain_message)]))
        return _run_google(system_prompt, contents, resolved_model, api_key)

    else:  # anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        messages: list[dict] = []
        if history:
            for turn in history:
                messages.append({"role": turn["role"], "content": turn["content"]})
        if source_context:
            # Cache source context separately — same transcripts reused across test cases
            final_content = [
                {"type": "text", "text": f"[Source Context]\n{source_context}", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": f"\n\n[Query]\n{query}"},
            ]
        else:
            final_content = query
        messages.append({"role": "user", "content": final_content})
        return _run_anthropic(system_prompt, messages, resolved_model, api_key)
