"""
main.py — Prompt tuning orchestration loop.

Runs test cases against Claude, evaluates with Claude, optimizes the prompt,
and loops until the target pass rate is reached or max iterations are exhausted.

Prompt history is tracked via local git. A prompt is only committed when it
produces a strictly better pass rate than the previous best. If an optimised
prompt performs the same or worse, prompt.txt is reverted to the last commit.

Usage:
    python main.py [OPTIONS]

Options:
    --test-cases    Path to test_cases.json     (default: test_cases.json)
    --prompt        Path to prompt.txt           (default: prompt.txt)
    --max-iters     Max optimization iterations  (default: 10)
    --target        Target pass rate 0.0–1.0     (default: 0.8)
    --runner-model  Claude model for runner      (default: claude-haiku-4-5-20251001)
    --eval-context  Global evaluation context string (optional)
"""

import argparse
import datetime
import json
import os
import sys

from dotenv import load_dotenv

# Must load before project imports so module-level env reads (JUDGE_MODEL etc.) see .env values
load_dotenv()

import git_manager
from evaluator import evaluate
from optimizer import optimize_prompt
from runner import run_test_case

# Try to import rich for pretty output; fall back to plain print
try:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    RICH = True
except ImportError:
    RICH = False
    console = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_run_log(path: str, run_id: str, runner_model: str, judge_model: str, history: list[dict]) -> None:
    data = {
        "run_id": run_id,
        "runner_model": runner_model,
        "judge_model": judge_model,
        "iterations": history,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_test_suite(path: str) -> tuple[list[dict], dict]:
    """
    Load test cases and global config from the test suite file.

    If a case has a "source_context_file" field, its content is loaded from
    that path (relative to the test suite file) and used as source_context.

    Returns:
        cases       — list of test case dicts
        global_cfg  — global_config dict (empty if not present)
    """
    suite_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        cases, global_cfg = data, {}
    else:
        cases, global_cfg = data.get("cases", []), data.get("global_config", {})

    for case in cases:
        # Support single file (string) or multiple files (list)
        file_ref = case.pop("source_context_file", None)
        file_refs = case.pop("source_context_files", None)

        if file_ref:
            file_refs = [file_ref] if not file_refs else [file_ref] + file_refs

        if file_refs and not case.get("source_context"):
            parts = []
            for ref in file_refs:
                transcript_path = os.path.join(suite_dir, ref)
                with open(transcript_path, "r", encoding="utf-8") as f:
                    parts.append(f.read())
            case["source_context"] = "\n\n---\n\n".join(parts)

    return cases, global_cfg


def load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_prompt(path: str, prompt: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(prompt)


def extract_case_eval_context(case: dict) -> str | None:
    """Extract eval_context from a test case — handles string or object form."""
    ctx = case.get("eval_context")
    if ctx is None:
        return None
    if isinstance(ctx, str):
        return ctx
    if isinstance(ctx, dict):
        return ctx.get("context")
    return str(ctx)


def extract_expected_output(case: dict) -> str:
    """Return expected output — supports both 'expected_output' and legacy 'expected' key."""
    return case.get("expected_output") or case.get("expected", "")


def extract_expected_structure(case: dict) -> str | None:
    """Return expected structure — supports both 'expected_structure' and legacy 'response_structure' key."""
    return case.get("expected_structure") or case.get("response_structure")


def print_header(text: str) -> None:
    if RICH:
        console.rule(f"[bold cyan]{text}[/bold cyan]")
    else:
        print(f"\n{'=' * 60}")
        print(f"  {text}")
        print('=' * 60)


def print_info(text: str) -> None:
    if RICH:
        console.print(f"[dim]{text}[/dim]")
    else:
        print(text)


def print_success(text: str) -> None:
    if RICH:
        console.print(f"[bold green]{text}[/bold green]")
    else:
        print(f"✓ {text}")


def print_warning(text: str) -> None:
    if RICH:
        console.print(f"[bold yellow]{text}[/bold yellow]")
    else:
        print(f"⚠ {text}")


def print_error(text: str) -> None:
    if RICH:
        console.print(f"[bold red]{text}[/bold red]")
    else:
        print(f"✗ {text}")


# ---------------------------------------------------------------------------
# Core loop
# ---------------------------------------------------------------------------

def run_iteration(
    test_cases: list[dict],
    prompt: str,
    runner_model: str,
    global_eval_context: str | None,
    judge_model: str,
) -> tuple[list[dict], float]:
    """
    Run all test cases through runner + evaluator.

    Returns:
        results    — list of result dicts (one per test case)
        pass_rate  — weighted pass rate (0.0–1.0)
    """
    results = []
    total_weight = sum(c.get("weight", 1.0) for c in test_cases)
    weighted_passes = 0.0

    for case in test_cases:
        case_id = case["id"]
        query = case["query"]
        expected_output = extract_expected_output(case)
        expected_structure = extract_expected_structure(case)
        weight = float(case.get("weight", 1.0))
        case_eval_context = extract_case_eval_context(case)
        source_context = case.get("source_context")
        history = case.get("history")
        judge_criteria = case.get("judge_criteria")

        print_info(f"  Running {case_id}...")

        try:
            actual = run_test_case(
                prompt,
                query,
                model=runner_model,
                source_context=source_context,
                history=history,
            )
        except Exception as e:  # pylint: disable=broad-except
            print_error(f"  Runner error for {case_id}: {e}")
            results.append({
                "id": case_id,
                "query": query,
                "expected_output": expected_output,
                "actual": "",
                "score": 0.0,
                "reasoning": f"Runner error: {e}",
                "passed": False,
                "weight": weight,
                "expected_structure": expected_structure,
                "judge_criteria": judge_criteria,
                "error": True,
            })
            continue

        # Evaluate
        try:
            eval_result = evaluate(
                query=query,
                expected_output=expected_output,
                actual=actual,
                global_eval_context=global_eval_context,
                case_eval_context=case_eval_context,
                expected_structure=expected_structure,
                source_context=source_context,
                judge_criteria=judge_criteria,
                model=judge_model,
            )
        except Exception as e:  # pylint: disable=broad-except
            print_error(f"  Evaluator error for {case_id}: {e}")
            eval_result = {
                "score": 0.0,
                "reasoning": f"Evaluator error: {e}",
                "passed": False,
            }

        if eval_result["passed"]:
            weighted_passes += weight

        results.append({
            "id": case_id,
            "query": query,
            "expected_output": expected_output,
            "actual": actual,
            "score": eval_result["score"],
            "reasoning": eval_result["reasoning"],
            "passed": eval_result["passed"],
            "weight": weight,
            "expected_structure": expected_structure,
            "judge_criteria": judge_criteria,
            "criteria_scores": eval_result.get("criteria_scores"),
            "error": False,
        })

    pass_rate = weighted_passes / total_weight if total_weight > 0 else 0.0
    return results, pass_rate


def print_iteration_summary(iteration: int, results: list[dict], pass_rate: float) -> None:
    print_header(f"Iteration {iteration} Results")

    if RICH:
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("ID", style="cyan", no_wrap=True)
        table.add_column("Score", justify="right")
        table.add_column("Pass", justify="center")
        table.add_column("Reasoning")

        for r in results:
            score_str = f"{r['score']:.2f}"
            passed_str = "[green]✓[/green]" if r["passed"] else "[red]✗[/red]"
            reasoning = r["reasoning"][:80] + "..." if len(r["reasoning"]) > 80 else r["reasoning"]
            table.add_row(r["id"], score_str, passed_str, reasoning)

        console.print(table)
        pass_color = "green" if pass_rate >= 0.8 else "yellow" if pass_rate >= 0.5 else "red"
        console.print(f"\n[bold]Pass rate: [{pass_color}]{pass_rate:.1%}[/{pass_color}][/bold]")
    else:
        for r in results:
            status = "PASS" if r["passed"] else "FAIL"
            print(f"  [{status}] {r['id']:20s}  score={r['score']:.2f}  {r['reasoning'][:60]}")
        print(f"\n  Pass rate: {pass_rate:.1%}")


def print_final_report(
    history: list[dict],
    final_prompt: str,
    final_results: list[dict],
    project_dir: str,
    prompt_path: str,
) -> None:
    print_header("FINAL REPORT")

    # Pass rate progression
    if RICH:
        table = Table(title="Pass Rate Progression", show_header=True, header_style="bold magenta")
        table.add_column("Iteration", justify="center")
        table.add_column("Pass Rate", justify="right")
        table.add_column("Committed", justify="center")
        table.add_column("Status", justify="center")

        for entry in history:
            rate = entry["pass_rate"]
            rate_color = "green" if rate >= 0.8 else "yellow" if rate >= 0.5 else "red"
            committed = "[green]✓[/green]" if entry.get("committed") else "[dim]–[/dim]"
            status = "[green]TARGET MET[/green]" if entry.get("target_met") else ""
            table.add_row(
                str(entry["iteration"]),
                f"[{rate_color}]{rate:.1%}[/{rate_color}]",
                committed,
                status,
            )

        console.print(table)
    else:
        print("\nPass rate progression:")
        for entry in history:
            committed = " [committed]" if entry.get("committed") else ""
            marker = " ← TARGET MET" if entry.get("target_met") else ""
            print(f"  Iter {entry['iteration']:2d}: {entry['pass_rate']:.1%}{committed}{marker}")

    # Git log
    print_header("Git History (prompt.txt)")
    log = git_manager.git_log(project_dir, prompt_path)
    if RICH:
        console.print(f"[dim]{log}[/dim]")
    else:
        print(log)

    # Still-failing cases
    still_failing = [r for r in final_results if not r["passed"]]
    if still_failing:
        print_warning(f"\nStill failing ({len(still_failing)} case(s)):")
        for r in still_failing:
            print_info(f"  • {r['id']} — score {r['score']:.2f}: {r['reasoning']}")
    else:
        print_success("\nAll test cases passing!")

    # Final prompt
    print_header("Final Prompt")
    if RICH:
        from rich.panel import Panel
        console.print(Panel(final_prompt, title="prompt.txt", border_style="cyan"))
    else:
        print(final_prompt)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated prompt tuning loop using Claude for runner, judge, and optimizer."
    )
    parser.add_argument("--test-cases", default="test_cases.json", help="Path to test_cases.json")
    parser.add_argument("--prompt", default="prompt.txt", help="Path to prompt.txt")
    parser.add_argument("--max-iters", type=int, default=10, help="Max optimization iterations")
    parser.add_argument("--target", type=float, default=0.85, help="Target pass rate (0.0–1.0)")
    parser.add_argument("--runner-model", default=None, help="Runner model (overrides RUNNER_MODEL env var)")
    parser.add_argument("--judge-model", default=None, help="Model for evaluator/judge (overrides global_config in test_cases.json)")
    parser.add_argument("--optimizer-model", default=None, help="Model for prompt optimizer (overrides OPTIMIZER_MODEL env var)")
    parser.add_argument("--eval-context", default=None, help="Global evaluation context string")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Resolve absolute paths for git operations
    prompt_path = os.path.abspath(args.prompt)
    project_dir = os.path.dirname(prompt_path)

    runs_dir = os.path.join(project_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_log_path = os.path.join(runs_dir, f"{run_id}.json")

    # Resolve test cases path relative to project dir if not absolute
    test_cases_path = (
        args.test_cases if os.path.isabs(args.test_cases)
        else os.path.join(project_dir, args.test_cases)
    )

    # Load inputs
    if not os.path.exists(test_cases_path):
        print_error(f"Test cases file not found: {test_cases_path}")
        sys.exit(1)
    try:
        test_cases, global_config = load_test_suite(test_cases_path)
    except FileNotFoundError as e:
        print_error(f"Source context file not found: {e}")
        sys.exit(1)

    # Model resolution: CLI arg > env var (no hardcoded defaults — must be configured)
    runner_model = args.runner_model or os.environ.get("RUNNER_MODEL")
    judge_model = args.judge_model or global_config.get("judge_model") or os.environ.get("JUDGE_MODEL")
    optimizer_model = args.optimizer_model or os.environ.get("OPTIMIZER_MODEL")

    missing = [name for name, val in [
        ("RUNNER_MODEL", runner_model),
        ("JUDGE_MODEL", judge_model),
        ("OPTIMIZER_MODEL", optimizer_model),
    ] if not val]
    if missing:
        print_error(f"Missing required model config: {', '.join(missing)}. Set in .env or pass as CLI args.")
        sys.exit(1)

    def _provider(model: str) -> str:
        return "google" if model.lower().startswith("gemini") else "anthropic"

    try:
        prompt = load_prompt(prompt_path)
    except FileNotFoundError:
        print_error(f"Prompt file not found: {prompt_path}")
        sys.exit(1)

    # Initialise git repo and commit baseline prompt
    print_header("Prompt Tuner Starting")
    git_manager.init_repo(project_dir)
    committed = git_manager.initial_commit(project_dir, prompt_path)
    if committed:
        print_info("  Git repo initialised — baseline prompt committed.")
    else:
        print_info("  Git repo ready — resuming from existing history.")

    print_info(f"  Test cases : {len(test_cases)}")
    print_info(f"  Target     : {args.target:.1%}")
    print_info(f"  Max iters  : {args.max_iters}")
    print_info(f"  Runner     : {_provider(runner_model)}/{runner_model}")
    print_info(f"  Judge      : {_provider(judge_model)}/{judge_model}")
    print_info(f"  Optimizer  : {_provider(optimizer_model)}/{optimizer_model}")
    if args.eval_context:
        print_info(f"  Eval ctx   : {args.eval_context[:60]}...")

    history = []
    final_results = []
    best_pass_rate = 0.0

    for iteration in range(1, args.max_iters + 1):
        print_header(f"Iteration {iteration} / {args.max_iters}")

        # Run and evaluate current prompt
        results, pass_rate = run_iteration(
            test_cases=test_cases,
            prompt=prompt,
            runner_model=args.runner_model,
            global_eval_context=args.eval_context,
            judge_model=judge_model,
        )
        final_results = results

        print_iteration_summary(iteration, results, pass_rate)

        tested_prompt = prompt  # capture before any revert

        # Commit if improved; revert if not
        if pass_rate > best_pass_rate:
            commit_hash = git_manager.commit_prompt(
                project_dir, prompt_path, iteration, best_pass_rate, pass_rate
            )
            best_pass_rate = pass_rate
            committed = True
            print_success(f"  Improvement committed ({commit_hash}) — best pass rate now {best_pass_rate:.1%}")
        else:
            git_manager.revert_prompt(project_dir, prompt_path)
            prompt = load_prompt(prompt_path)  # reload reverted version
            committed = False
            print_warning(f"  No improvement ({pass_rate:.1%} ≤ {best_pass_rate:.1%}) — prompt reverted to last commit.")

        target_met = pass_rate >= args.target
        history.append({
            "iteration": iteration,
            "prompt": tested_prompt,
            "pass_rate": pass_rate,
            "committed": committed,
            "target_met": target_met,
        })
        _write_run_log(run_log_path, run_id, runner_model, judge_model, history)

        # Check exit conditions
        if target_met:
            print_success(f"\nTarget pass rate {args.target:.1%} reached!")
            break

        if iteration == args.max_iters:
            print_warning(f"\nMax iterations ({args.max_iters}) reached.")
            break

        # Collect failures and optimize from best-known prompt
        failures = [r for r in results if not r["passed"]]
        if not failures:
            print_success("No failures — but pass rate below target due to weights. Done.")
            break

        print_info(f"\nOptimizing prompt ({len(failures)} failure(s))...")
        try:
            new_prompt = optimize_prompt(current_prompt=prompt, failures=failures, model=optimizer_model)
        except Exception as e:  # pylint: disable=broad-except
            print_error(f"Optimizer error: {e}. Stopping.")
            break

        # Write candidate prompt to disk for testing next iteration (not committed yet)
        prompt = new_prompt
        save_prompt(prompt_path, prompt)
        preview = new_prompt[:200].replace("\n", " ")
        print_info(f"  New prompt preview: {preview}{'...' if len(new_prompt) > 200 else ''}")
        print_info("Candidate prompt written. Testing next iteration...\n")

    print_final_report(history, prompt, final_results, project_dir, prompt_path)
    print_info(f"  Run log    : {run_log_path}")


if __name__ == "__main__":
    main()
