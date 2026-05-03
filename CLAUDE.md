# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the tuner

```bash
cp .env.example .env          # fill in API keys and models
pip install -r requirements.txt
python main.py
```

Key CLI overrides:

```bash
python main.py \
  --prompt prompt.txt \
  --test-cases test_cases.json \
  --max-iters 10 \
  --target 0.8 \
  --runner-model claude-haiku-4-5-20251001 \
  --judge-model claude-sonnet-4-6 \
  --optimizer-model claude-sonnet-4-6 \
  --eval-context "optional global scoring context"
```

All three models **must** be configured — either in `.env` or via CLI args. No hardcoded defaults exist. The tuner fails fast with a clear message listing which are missing.

## Architecture

The system has three distinct LLM roles, each independently configurable:

| Role | Module | Config |
|---|---|---|
| **Runner** | `runner.py` | `RUNNER_MODEL` |
| **Judge** | `evaluator.py` | `JUDGE_MODEL` |
| **Optimizer** | `optimizer.py` | `OPTIMIZER_MODEL` |

Provider is auto-detected from model name: `gemini-*` → Google, anything else → Anthropic.

**Loop flow** (`main.py`):
1. Run all test cases through the runner with the current `prompt.txt`
2. Judge scores each response (criteria-based or holistic — see below)
3. If pass rate improved → commit `prompt.txt` to local git; otherwise revert to last commit
4. Feed failures to the optimizer → get a new candidate prompt
5. Repeat until target pass rate or max iterations

**Git is used as version control for best-only prompt snapshots.** Non-improving candidates are never committed. `runs/YYYYMMDD_HHMMSS.json` logs every attempted prompt (including reverted ones) for review.

**`git_manager.py`** handles all git operations (init, baseline commit, improvement commit, revert, log). Uses subprocess — no extra dependencies.

## Rate limiting

`rate_limiter.py` enforces a minimum interval between API calls per provider. Shared across all three modules so limits apply globally within a single run.

Configure via `.env`:
```
ANTHROPIC_RPM=50   # requests per minute
GOOGLE_RPM=60
```

`throttle(provider)` is called before every API request in `runner.py`, `evaluator.py`, and `optimizer.py`.

## Prompt caching (Anthropic)

When using Anthropic models, `cache_control: {"type": "ephemeral"}` is applied to:
- System prompts in all three modules
- Source context (split into a separate content block in `runner.py`) — useful when the same transcript is reused across many test cases

## Evaluation modes

The judge supports two scoring modes, selected automatically per test case:

- **Criteria-based** (when `judge_criteria` present in test case): each criterion scored 0–1 independently, weighted average computed. Pass threshold: 0.75.
- **Holistic** (no `judge_criteria`): judge scores on factual accuracy, completeness, format match.

## Prompt files

The system prompt under optimization lives in `prompt.txt`. The optimizer's own instructions live in two editable markdown files (intentionally separated so non-developers can tune them):

- `optimizer_system.md` — system prompt for the optimizer LLM
- `optimizer_template.md` — user message template; uses `{current_prompt}` and `{failures_formatted}` placeholders

## Test case format (`test_cases.json`)

```jsonc
{
  "global_config": { "judge_model": "..." },   // optional model override
  "cases": [{
    "id": "...",
    "query": "...",
    "expected_output": "...",
    "expected_structure": "...",        // optional — penalises wrong format heavily
    "source_context_files": ["..."],   // transcript files loaded and prepended to query
    "history": [{"role":"user","content":"..."}],  // optional multi-turn history
    "weight": 1.0,                     // optional — affects weighted pass rate
    "eval_context": "...",             // optional — per-case scoring context for judge
    "judge_criteria": {                // optional — triggers criteria-based scoring
      "criterion_name": { "weight": 0.5, "requirement": "..." }
    }
  }]
}
```

`source_context_files` paths are relative to the test suite file location.
