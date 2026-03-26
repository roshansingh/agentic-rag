---
name: run-and-fix
description: Execute a script, analyze any errors, and fix them automatically. Use when a script fails and needs debugging.
argument-hint: <script-command>
allowed-tools: Bash, Read, Edit, Write, Grep, Glob, Agent
---

# Run and Fix

Execute the given command and iteratively fix any errors until it succeeds.

## Command

Run: `$ARGUMENTS`

## Process

1. **Execute** the command using Bash.
2. **If it succeeds** (exit code 0): report success and show key output. Done.
3. **If it fails**: analyze the error output:
   - Identify the root cause (import error, syntax error, runtime exception, missing dependency, etc.)
   - Read the relevant source files to understand context.
   - Apply the fix using Edit (prefer minimal, targeted fixes).
   - If the fix requires installing a dependency, update pyproject.toml and run `uv sync`.
4. **Re-run** the original command.
5. **Repeat** steps 2-4 up to 5 iterations. If still failing after 5 attempts, stop and report what was tried and what remains broken.

## Rules

- Never suppress or silence errors -- fix the root cause.
- Prefer editing existing code over creating new files.
- If the error is in a dependency (not our code), check if we're using the API correctly rather than patching the dependency.
- Show the user a brief summary of each fix applied before re-running.
- If a fix requires a judgment call (multiple valid approaches), ask the user before proceeding.
