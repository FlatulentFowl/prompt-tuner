## Current System Prompt

{current_prompt}

## Failing Test Cases

The following test cases scored below the pass threshold. Each entry shows the query, the expected response, what the LLM actually returned, the score, and the judge's reasoning.

{failures_formatted}

## Task

Analyse why the current system prompt causes these failures.
Rewrite the system prompt to fix all failures listed above, but do not sacrifice the correct.
Ensure that the prompts are generic and not too specific to the test cases, while still being able to pass them.
Where a failure includes a Required Response Structure, ensure the new prompt explicitly
instructs the LLM to use that structure for those types of queries.
Do NOT break test cases that are already passing — make targeted, surgical improvements.
Return ONLY the new system prompt. No explanation. No markdown. Just the prompt text.
