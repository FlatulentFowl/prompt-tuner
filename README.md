# Prompt Tuner

Iterative LLM prompt optimizer. Runs test cases against a system prompt, judges each response, and rewrites the prompt to fix failures — looping until a target pass rate is reached or iterations are exhausted.

Git tracks only the best-performing prompt versions. Every attempted prompt (including non-improving candidates) is logged to `runs/` for review.

## How it works

```
prompt.txt ──► Runner (LLM) ──► responses
                                    │
                                    ▼
                              Judge (LLM) ──► scores + reasoning
                                    │
                              pass rate improved?
                               yes ──► git commit prompt.txt
                                no ──► git revert prompt.txt
                                    │
                                    ▼
                           Optimizer (LLM) ──► new candidate prompt
                                    │
                              loop until target or max iters
```

Three independently-configurable LLM roles:

| Role | Purpose | Recommended tier |
|---|---|---|
| **Runner** | Executes test cases against the prompt | Fast/cheap — runs once per test case per iteration |
| **Judge** | Scores responses against expected outputs | Mid-tier |
| **Optimizer** | Analyzes failures and rewrites the prompt | Most capable — runs once per iteration |

## Setup

```bash
git clone <repo>
cd prompt-tuner
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in API keys and models
```

## Configuration

Edit `.env`:

```env
ANTHROPIC_API_KEY=...
GOOGLE_API_KEY=...        # only needed if using Gemini models

RUNNER_MODEL=claude-haiku-4-5-20251001
JUDGE_MODEL=claude-haiku-4-5-20251001
OPTIMIZER_MODEL=claude-sonnet-4-6

ANTHROPIC_RPM=50          # requests per minute — match your API tier
GOOGLE_RPM=60
```

Provider is auto-detected from model name: `gemini-*` → Google, anything else → Anthropic. All three models are required — the tuner exits with a clear error if any are missing.

## Running

```bash
python main.py
```

Key options:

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

CLI args override `.env` values.

## Test case format

`test_cases.json`:

```jsonc
{
  "global_config": {
    "judge_model": "claude-sonnet-4-6"   // optional model override
  },
  "cases": [
    {
      "id": "my-test-001",
      "query": "What is the capital of France?",
      "expected_output": "Paris",

      // optional fields:
      "expected_structure": "One word answer.",
      "source_context_files": ["transcripts/context.txt"],
      "history": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}],
      "weight": 1.0,
      "eval_context": "Penalise verbose answers.",
      "judge_criteria": {
        "accuracy":   {"weight": 0.7, "requirement": "Must name the correct city."},
        "brevity":    {"weight": 0.3, "requirement": "Must be one word or short phrase."}
      }
    }
  ]
}
```

`source_context_files` paths are relative to `test_cases.json`. When present, files are loaded and prepended to the query as source context.

## Evaluation modes

Selected automatically per test case:

- **Criteria-based** — when `judge_criteria` is present. Each criterion scored 0–1 independently; overall score is a normalised weighted average.
- **Holistic** — no `judge_criteria`. Judge scores on factual accuracy, completeness, and format match.

Pass threshold: **0.75** per test case.

## Optimizer prompts

The optimizer's behaviour is controlled by two editable markdown files:

- `optimizer_system.md` — system prompt for the optimizer LLM
- `optimizer_template.md` — user message template (uses `{current_prompt}` and `{failures_formatted}` placeholders)

Edit these to change how the optimizer reasons about failures and rewrites prompts.

## Output

- **`prompt.txt`** — always contains the best-committed prompt after a run
- **`runs/YYYYMMDD_HHMMSS.json`** — full log of every iteration including tested prompt text, pass rate, and whether it was committed
- **git log** — best-only snapshots with pass rate progression in commit messages

## Acknowledgements

Inspired by [Andrej Karpathy's autoresearch project](https://github.com/karpathy/autoresearch).

## Dependencies

- `anthropic` — Anthropic API client
- `google-genai` — Google Generative AI client
- `python-dotenv` — `.env` loading
- `rich` — pretty terminal output (optional; falls back to plain print)
