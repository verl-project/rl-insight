# Agent Coding Guide

RL-Insight is developed by humans and AI coding agents together. This page
defines how agents should work in the repository so that their changes stay
small, decoupled, compatible and reviewable.

The canonical, agent-readable source lives in
[`developer_guides/agent_skills/rl-insight-agent-coding/SKILL.md`](agent_skills/rl-insight-agent-coding/SKILL.md)
and can be installed as a skill or referenced from `AGENTS.md` / `CLAUDE.md`.
This page summarizes the contract; the skill file is the detailed version.

## Core Rules

- **Correctness before elegance.** Land a small correct change, not a large
  refactor.
- **Minimal diff.** Touch only files required by the task; no drive-by
  cleanups, reformatting or dependency bumps.
- **Low coupling.** Reuse existing extension points (registries,
  `DataEnum`/`ValidationRule`, config dataclasses, `Base*` classes). Keep layer
  direction `config -> data -> parser -> pipeline -> visualizer/entry`.
- **Backward compatible by default.** CLI keys, config keys, env vars, metric
  names, `EventRow` fields and time units, and output layouts are contracts.
  Additive changes first; breaking changes require sign-off, a `[BREAKING]`
  title and a migration note.
- **Verify before hand-off.** Run `pre-commit` on changed files, the closest
  tests, then broader tests when feasible, and report anything skipped.

## Workflow

1. Restate the task and the expected observable behavior.
2. Find the owning module and all callers with `rg`.
3. Check for an existing extension point before writing new code.
4. Implement the smallest additive change; add tests next to the code.
5. Review `git diff` line by line; remove accidental changes.
6. Fill the PR template with problem, approach, compatibility and test
   evidence.

## Why This Matters

RL-Insight integrates with several RL frameworks and monitoring stacks. Hidden
coupling or silent behavior changes break downstream recipes and dashboards
far away from the edited file. An agent that keeps the diff small and the
contracts stable is usually faster to review than one that ships a large
refactor.

## For Humans

To use this guide with an agent, point it to the skill directory or copy
`SKILL.md` into the agent's skill/instruction location. When reviewing agent
PRs, the "Review Self-Check" section in
[`references/checklists.md`](agent_skills/rl-insight-agent-coding/references/checklists.md)
is a good review checklist.
