"""
optimizer.py — Rewrites the system prompt based on test failures.
Provider auto-detected from OPTIMIZER_MODEL name (gemini-* → google, else → anthropic).
"""

import os
import time

from rate_limiter import throttle

OPTIMIZER_MODEL = os.environ.get("OPTIMIZER_MODEL")
_MAX_RETRIES = 5
_BACKOFF_BASE = 60

_PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_optimizer_prompts() -> tuple[str, str]:
    system_path = os.path.join(_PROMPTS_DIR, "optimizer_system.md")
    template_path = os.path.join(_PROMPTS_DIR, "optimizer_template.md")
    with open(system_path, "r", encoding="utf-8") as f:
        system = f.read().strip()
    with open(template_path, "r", encoding="utf-8") as f:
        template = f.read()
    return system, template


def _call_llm(model: str, system_text: str, user_message: str, max_tokens: int = 2048) -> str:
    """Call model and return text. Provider auto-detected: gemini-* → google, else → anthropic."""
    provider = "google" if model.lower().startswith("gemini") else "anthropic"
    delay = _BACKOFF_BASE

    if provider == "google":
        from google import genai
        from google.genai import types
        from google.genai.errors import ClientError
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY environment variable is not set.")
        client = genai.Client(api_key=api_key)
        for attempt in range(_MAX_RETRIES):
            try:
                throttle("google")
                response = client.models.generate_content(
                    model=model,
                    contents=[types.Content(role="user", parts=[types.Part(text=user_message)])],
                    config=types.GenerateContentConfig(system_instruction=system_text),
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

    else:  # anthropic
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        client = anthropic.Anthropic(api_key=api_key)
        for attempt in range(_MAX_RETRIES):
            try:
                throttle("anthropic")
                response = client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=[{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": user_message}],
                )
                return response.content[0].text
            except anthropic.RateLimitError:
                if attempt == _MAX_RETRIES - 1:
                    raise
                print(f"    [rate limit] waiting {delay}s before retry {attempt + 2}/{_MAX_RETRIES}...")
                time.sleep(delay)
                delay = min(delay * 2, 300)


def _format_failures(failures: list[dict]) -> str:
    blocks = []
    for i, f in enumerate(failures, 1):
        expected = f.get("expected_output") or f.get("expected", "")
        structure = f.get("expected_structure") or f.get("response_structure")
        criteria = f.get("judge_criteria")
        criteria_scores = f.get("criteria_scores")

        structure_line = ""
        if structure:
            structure_line = f"\n**Required Response Structure:**\n{structure}\n"

        criteria_line = ""
        if criteria and criteria_scores:
            criteria_line = "\n**Criteria scores:**\n"
            for name, spec in criteria.items():
                sc = criteria_scores.get(name, "n/a")
                sc_str = f"{sc:.2f}" if isinstance(sc, float) else str(sc)
                criteria_line += f"  - {name} (weight {spec.get('weight', 1.0)}): {sc_str} — {spec.get('requirement', '')}\n"

        block = (
            f"### Failure {i} — {f.get('id', 'unknown')}\n"
            f"**Query:** {f['query']}\n"
            f"{structure_line}"
            f"{criteria_line}\n"
            f"**Expected:**\n{expected}\n\n"
            f"**Actual:**\n{f['actual']}\n\n"
            f"**Score:** {f['score']:.2f}\n"
            f"**Judge reasoning:** {f['reasoning']}"
        )
        blocks.append(block)
    return "\n\n---\n\n".join(blocks)


def optimize_prompt(
    current_prompt: str,
    failures: list[dict],
    model: str,
) -> str:
    optimizer_system, optimizer_template = _load_optimizer_prompts()
    failures_formatted = _format_failures(failures)
    optimizer_prompt = optimizer_template.format(
        current_prompt=current_prompt.strip(),
        failures_formatted=failures_formatted,
    )
    return _call_llm(model=model, system_text=optimizer_system, user_message=optimizer_prompt, max_tokens=2048).strip()
