"""
git_manager.py — Local git version control for prompt.txt.

Commits prompt.txt only when an optimisation iteration produces a better pass rate.
Reverts prompt.txt to the last committed (best-known) version when results do not improve.

All git operations use subprocess (stdlib) — no additional dependencies.
"""

import os
import subprocess


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    """Run a git command in the given directory. Returns CompletedProcess."""
    return subprocess.run(
        ["git"] + args,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _has_commits(project_dir: str) -> bool:
    """Return True if the repo has at least one commit."""
    result = _git(["rev-parse", "HEAD"], project_dir)
    return result.returncode == 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def init_repo(project_dir: str) -> None:
    """
    Initialise a git repo in project_dir if one does not already exist.
    Also sets a local user.name and user.email so commits work even if
    the user has no global git config.
    """
    result = _git(["rev-parse", "--git-dir"], project_dir)
    if result.returncode != 0:
        _git(["init"], project_dir)

    # Set local identity (only if not already configured globally)
    if not _git(["config", "user.email"], project_dir).stdout.strip():
        _git(["config", "user.email", "prompt-tuner@local"], project_dir)
    if not _git(["config", "user.name"], project_dir).stdout.strip():
        _git(["config", "user.name", "Prompt Tuner"], project_dir)


def initial_commit(project_dir: str, prompt_path: str) -> bool:
    """
    Commit the starting prompt.txt as a baseline.
    Commits if: no prior commits exist, OR prompt.txt has uncommitted changes vs HEAD.

    Returns True if a commit was made, False if skipped.
    """
    rel_path = os.path.relpath(prompt_path, project_dir)

    if not _has_commits(project_dir):
        _git(["add", rel_path], project_dir)
        _git(["commit", "-m", "chore: prompt-tuner baseline"], project_dir)
        return True

    # Check if prompt.txt differs from HEAD
    diff = _git(["diff", "HEAD", "--", rel_path], project_dir)
    if diff.stdout.strip():
        _git(["add", rel_path], project_dir)
        _git(["commit", "-m", "chore: prompt-tuner baseline (updated)"], project_dir)
        return True

    return False


def commit_prompt(
    project_dir: str,
    prompt_path: str,
    iteration: int,
    old_rate: float,
    new_rate: float,
) -> str:
    """
    Stage and commit prompt.txt after a pass-rate improvement.

    Args:
        project_dir: Root directory of the git repo.
        prompt_path: Absolute path to prompt.txt.
        iteration:   Current iteration number.
        old_rate:    Previous best pass rate (0.0–1.0).
        new_rate:    New (improved) pass rate (0.0–1.0).

    Returns:
        The short commit hash, or empty string on failure.
    """
    rel_path = os.path.relpath(prompt_path, project_dir)
    message = f"feat: iter {iteration} — {old_rate:.1%} → {new_rate:.1%}"

    _git(["add", rel_path], project_dir)
    result = _git(["commit", "-m", message], project_dir)

    if result.returncode != 0:
        return ""

    # Return short hash for display
    hash_result = _git(["rev-parse", "--short", "HEAD"], project_dir)
    return hash_result.stdout.strip()


def revert_prompt(project_dir: str, prompt_path: str) -> None:
    """
    Restore prompt.txt to the last committed version.
    Discards any uncommitted changes to prompt.txt.
    """
    rel_path = os.path.relpath(prompt_path, project_dir)
    _git(["checkout", "HEAD", "--", rel_path], project_dir)


def git_log(project_dir: str, prompt_path: str, max_entries: int = 20) -> str:
    """
    Return a formatted git log for prompt.txt (one line per commit).
    Used in the final report.
    """
    rel_path = os.path.relpath(prompt_path, project_dir)
    result = _git(
        ["log", f"--max-count={max_entries}", "--oneline", "--", rel_path],
        project_dir,
    )
    return result.stdout.strip() or "(no commits)"
