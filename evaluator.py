"""
evaluator.py — LLM-as-judge evaluation. Provider auto-detected from JUDGE_MODEL name.

Supports two scoring modes:

1. criteria_based (default when judge_criteria present):
   Each test case defines named criteria with individual weights and requirements.
   The judge scores each criterion independently; the overall score is a
   normalised weighted average.

2. holistic (fallback when no judge_criteria):
   Judge scores the response 0.0–1.0 across three implicit dimensions:
   factual accuracy, completeness, and format match.

Supports:
  - global_eval_context  (from CLI --eval-context)
  - case eval_context    (per-case string in test_cases.json)
  - expected_structure   (per-case required response structure template)
  - source_context       (the grounding document shown to the LLM)
  - judge_criteria       (per-case weighted scoring criteria dict)
"""

import json
import os
import re
import time

from rate_limiter import throttle

PASS_THRESHOLD = 0.75
JUDGE_MODEL = os.environ.get("JUDGE_MODEL")
_MAX_RETRIES = 5
_BACKOFF_BASE = 60

_JUDGE_SYSTEM = (
    "You are an expert LLM evaluator. "
    "Return only valid JSON — no markdown, no explanation outside the JSON object."
)


# ---------------------------------------------------------------------------
# Provider-agnostic LLM call
# ---------------------------------------------------------------------------

def _call_llm(model: str, system_text: str, user_message: str, max_tokens: int = 1024) -> str:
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


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

CRITERIA_JUDGE_TEMPLATE = """\
You are an expert evaluator scoring an LLM response against specific, weighted criteria.

## Query
{query}
{source_context_section}
## Expected Output
{expected_output}

## Actual Response
{actual}
{structure_section}
## Scoring Criteria
Score each criterion independently from 0.0 to 1.0 based on its requirement.

{criteria_block}

## Instructions
- Score each criterion solely on whether the actual response meets its requirement.
- Do not let one criterion's score influence another.
- Return ONLY valid JSON — no markdown, no preamble.

## Required JSON Output
{{
  "criteria_scores": {{
{criteria_keys}
  }},
  "overall_reasoning": "<2-3 sentence summary of key strengths and failures>"
}}
"""

HOLISTIC_JUDGE_TEMPLATE = """\
You are an expert evaluator assessing the quality of an LLM response.

## Query
{query}
{source_context_section}
## Expected Response
{expected_output}

## Actual Response
{actual}
{structure_section}
## Evaluation Criteria
Score the actual response from 0.0 to 1.0 based on:
1. **Factual accuracy** — Is the content correct and truthful?
2. **Completeness** — Does it cover all key points in the expected response?
3. **Format match** — Does the structure, style, and format match the expected response?
{eval_context_section}
## Instructions
- A score of 1.0 means the actual response is equivalent to the expected response.
- A score of 0.0 means the actual response is completely wrong or irrelevant.
- Minor wording differences are acceptable; focus on substance and structure.
- If a Required Response Structure is specified above, penalise heavily for missing or reordered sections.
- Return ONLY valid JSON — no markdown, no preamble.

## Required JSON Output
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<one or two sentences explaining the score>",
  "passed": <true if score >= {threshold}, otherwise false>
}}
"""


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _source_context_section(source_context: str | None) -> str:
    if not source_context:
        return ""
    return f"\n## Source Context (what the LLM had access to)\n{source_context.strip()}\n"


def _structure_section(expected_structure: str | None) -> str:
    if not expected_structure:
        return ""
    return (
        f"\n## Required Response Structure\n"
        f"The response MUST follow this structure:\n{expected_structure.strip()}\n"
        f"Deduct significantly if sections are missing, merged, or reordered.\n"
    )


def _eval_context_section(global_context: str | None, case_context: str | None) -> str:
    parts = []
    if global_context:
        parts.append(global_context.strip())
    if case_context:
        parts.append(case_context.strip())
    if not parts:
        return ""
    return f"\n## Evaluation Context\n{' '.join(parts)}\nUse this to weight your scoring criteria appropriately.\n"


def _build_criteria_block(judge_criteria: dict) -> tuple[str, str]:
    lines = []
    key_lines = []
    for name, spec in judge_criteria.items():
        weight = spec.get("weight", 1.0)
        requirement = spec.get("requirement", "")
        lines.append(f"### {name} (weight: {weight})\n{requirement}")
        key_lines.append(f'    "{name}": <float 0.0-1.0>')
    return "\n\n".join(lines), ",\n".join(key_lines)


# ---------------------------------------------------------------------------
# Score computation
# ---------------------------------------------------------------------------

def _weighted_score(criteria_scores: dict, judge_criteria: dict) -> float:
    total_weight = 0.0
    weighted_sum = 0.0
    for name, spec in judge_criteria.items():
        weight = float(spec.get("weight", 1.0))
        score = float(criteria_scores.get(name, 0.0))
        weighted_sum += score * weight
        total_weight += weight
    return weighted_sum / total_weight if total_weight > 0 else 0.0


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _parse_json(raw: str) -> dict:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            score_match = re.search(r'"score"\s*:\s*([0-9.]+)', raw)
            score = float(score_match.group(1)) if score_match else 0.0
            return {
                "score": score,
                "reasoning": f"JSON parse failed. Raw: {raw[:200]}",
            }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate(
    query: str,
    expected_output: str,
    actual: str,
    model: str,
    global_eval_context: str | None = None,
    case_eval_context: str | None = None,
    expected_structure: str | None = None,
    source_context: str | None = None,
    judge_criteria: dict | None = None,
) -> dict:
    src_section = _source_context_section(source_context)
    struct_section = _structure_section(expected_structure)

    if judge_criteria:
        criteria_block, criteria_keys = _build_criteria_block(judge_criteria)
        judge_prompt = CRITERIA_JUDGE_TEMPLATE.format(
            query=query,
            source_context_section=src_section,
            expected_output=expected_output,
            actual=actual,
            structure_section=struct_section,
            criteria_block=criteria_block,
            criteria_keys=criteria_keys,
        )
    else:
        eval_ctx_section = _eval_context_section(global_eval_context, case_eval_context)
        judge_prompt = HOLISTIC_JUDGE_TEMPLATE.format(
            query=query,
            source_context_section=src_section,
            expected_output=expected_output,
            actual=actual,
            structure_section=struct_section,
            eval_context_section=eval_ctx_section,
            threshold=PASS_THRESHOLD,
        )

    raw = _call_llm(model=model, system_text=_JUDGE_SYSTEM, user_message=judge_prompt, max_tokens=1024).strip()
    result = _parse_json(raw)

    if judge_criteria:
        criteria_scores = result.get("criteria_scores", {})
        score = _weighted_score(criteria_scores, judge_criteria)
        return {
            "score": score,
            "reasoning": result.get("overall_reasoning", "No reasoning provided."),
            "passed": score >= PASS_THRESHOLD,
            "criteria_scores": criteria_scores,
        }
    else:
        score = float(result.get("score", 0.0))
        return {
            "score": score,
            "reasoning": str(result.get("reasoning", "No reasoning provided.")),
            "passed": score >= PASS_THRESHOLD,
        }
