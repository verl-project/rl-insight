---
name: rl-insight-agent-coding
description: >
  Development rules for AI coding agents (Claude Code, Codex, Cursor, Copilot, etc.)
  working on the RL-Insight repository. Use when planning, implementing, refactoring,
  reviewing, or testing changes under rl_insight/, experimental/, tests/, docs/ or CI
  of verl-project/rl-insight. Enforces low coupling, minimal diffs, backward
  compatibility, interface contracts and verification before hand-off.
---

# RL-Insight Agent Coding Guide

This skill tells an AI coding agent **how to change this repository safely**.
Functional design is the human's job; the agent's job is to land a small,
well-scoped, compatible and verified change that a reviewer can trust.

Read this file fully before the first edit, then load the reference files only
when the task touches that area.

## 1. Operating Principles

These principles are listed in priority order. When two conflict, the earlier
one wins.

1. **Correctness before elegance.** A smaller correct change beats a beautiful
   refactor. Never trade behavior for structure inside an unrelated task.
2. **Minimal diff.** Change only what the task requires. Every extra touched
   line is extra review, extra risk and extra merge conflict for everyone else.
3. **Low coupling.** Prefer extension points that already exist (`registry`,
   `DataEnum`/`ValidationRule`, `Config` dataclasses, `Base*` classes) over
   reaching into callers, importing across layers, or copying logic.
4. **Backward compatibility by default.** Public CLI flags, config keys,
   dataclass fields, env vars, metric names, output paths and function
   signatures are contracts. Do not break them silently.
5. **Verify, don't assume.** Run the smallest relevant checks, then broaden.
   Report what ran and what did not.
6. **Leave a trail.** Explain *why* in the PR description, not as noise in code.
7. **Stop and ask** when the change would require a breaking decision, a new
   dependency, or a cross-cutting refactor that the task did not authorize.

## 2. Repository Map

| Area | Path | What agents usually touch |
|---|---|---|
| Entry / CLI | `rl_insight/main.py`, `rl_insight/__init__.py` | key=value CLI parsing |
| Pipelines | `rl_insight/pipeline/` | offline/online flows, step composition |
| Parsers | `rl_insight/parser/` | new log/trace backends via `BaseClusterParser` |
| Data rules | `rl_insight/data/` | `DataEnum`, `ValidationRule`, `DataChecker` |
| Metrics | `rl_insight/metric/` | derived indicators |
| Visualizers | `rl_insight/visualizer/` | output rendering |
| Config | `rl_insight/config/` | OmegaConf dataclasses, presets |
| Plugins | `rl_insight/plugin/` | online monitoring extensions |
| Shared schema | `rl_insight/utils/schema.py` | `DataMap`, `EventRow`, `Constant` |
| Online stack | `experimental/` | services, collectors, clients, grafana |
| Tests | `tests/` | unit, `special_e2e`, `special_sanity` |
| Docs | `docs/` | Sphinx (MyST + rst), developer guides |

Architecture context: `docs/overview/architecture.md`. Extension recipes:
`docs/developer_guides/extending_guide.md`. Read them before inventing a new
pattern.

## 3. Workflow

### 3.1 Before writing code

1. Restate the task in 1-3 sentences, including the **observable behavior** that
   must change and what must **not** change.
2. Locate the owning module. Use `rg` to find all callers of the functions,
   classes, config keys and data types you are about to touch.
3. Check whether the repository already provides an extension point. Reuse it.
4. Decide the blast radius: which modules, configs, docs, tests, and CI paths
   are affected. Keep this list as small as possible.
5. If the task is ambiguous or would require a breaking change, pause and ask
   with a concrete proposal rather than guessing.

### 3.2 While implementing

1. Make one logical change at a time. Keep unrelated cleanups out of the diff.
2. Put new code in the lowest layer that can host it. Do not add reverse
   imports from `utils/` to feature modules.
3. Write code that follows the surrounding file's style, typing and logging.
4. Add tests at the closest level: pure function -> unit test, parser ->
   fixture-based parser test, user-visible flow -> e2e/sanity only if needed.
5. Update user-facing docs when CLI, config, or behavior changes.

### 3.3 Before hand-off

1. Run formatting and lint, then targeted tests, then relevant sanity checks.
2. Re-read `git diff` line by line. Delete accidental changes (whitespace,
   reordering, debug prints, `# type: ignore` sprinkles).
3. Fill the PR template with: problem, approach, compatibility notes,
   test evidence, and risks.
4. Report any check you could not run and why.

## 4. Low Coupling Rules

- **Depend on abstractions, not siblings.** Code should depend on
  `BaseClusterParser` / `BaseVisualizer` / registry lookups rather than concrete
  classes of other backends.
- **One direction between layers.** `config -> data -> parser -> pipeline ->
  visualizer/entry` is the intended direction. Reach upward only through
  injection or registry lookup.
- **No private cross-module access.** Do not import `_helpers` or touch
  attributes prefixed with `_` from another module. Promote them to a public
  function if truly shared.
- **No copy-paste backends.** If two parsers share logic, extract it into a
  helper in the parser package or a shared utility; do not duplicate it.
- **Configuration is the interface.** Expose tunables through existing
  dataclasses/presets. Do not read arbitrary env vars from deep code paths.
- **Keep `utils/` generic.** `rl_insight/utils/` must not know about specific RL
  frameworks, parsers or pipelines.
- **Avoid global state.** Prefer explicit constructor arguments over module
  level caches; if a cache is unavoidable, scope it and document invalidation.
- **Optional features stay optional.** Heavy or framework-specific imports are
  lazy inside functions and guarded with clear errors.

## 5. Minimal Change Rules

- Touch the smallest set of files that solves the problem.
- Prefer additive changes: new optional field, new preset, new registry entry.
- Refactor only code you are already changing, and only when it reduces risk.
- Do not reformat whole files, reorder imports outside your change, rename
  variables, or "fix" unrelated lint unless the task asks for it.
- Keep public function signatures unchanged. Add keyword-only params with
  defaults if new options are required.
- Do not bump pinned dependency versions or add packages as a side effect.

## 6. Compatibility Rules

Treat the following as public contracts:

- CLI keys accepted by `rl_insight/main.py` (`key=value`).
- Config fields, defaults, enum member names and preset YAML keys.
- Environment variables that gate deployment or online collection.
- Metric names and label sets (dashboards and alerts depend on them).
- Parser output schema (`EventRow` fields, units, time base).
- Persisted data layouts and output directory conventions.
- Public imports used by recipes, examples and downstream integrations.

Rules:

1. **Additive first.** Add fields with safe defaults; deprecate before removal.
2. **Never repurpose** an existing key, enum value or metric name. Add a new one.
3. **Time units and ID semantics** must be preserved (e.g. ms, rank/role).
4. **Breaking changes** require explicit sign-off, a `[BREAKING]` PR title
   prefix, and a migration note in docs.
5. New required config without a default is a breaking change. Make it optional
   with a fallback or a startup check that fails loudly.
6. When a signature must change, keep a compatibility wrapper that emits a
   deprecation warning and update all in-repo callers.

## 7. Engineering Conventions

- Python >= 3.9, code style enforced by `ruff` and `ruff-format`; typing checked
  by `mypy`. Match existing import order and logging style (`loguru`).
- Use pathlib for filesystem paths in new code, but do not rewrite existing
  `os.path` code unless it is part of the task.
- Raise specific exceptions with actionable messages; never swallow errors with
  bare `except`.
- Log useful context (input path, rank, role) but never log large payloads.
- Keep functions focused; if a new branch makes a function hard to test, split
  it in the same module.
- Every new non-trivial module gets a short docstring explaining input, output
  and units.

## 8. Verification

Run from the repository root with the project's virtual environment:

```bash
pre-commit run --files <changed files>          # ruff, mypy, license, compileall
pytest tests/<most_specific_test_dir> -q        # targeted first
pytest -q                                       # broader run when feasible
```

Useful targeted checks: `tests/parser/`, `tests/special_sanity/`, `tests/doc/`.
CI paths are declared in `.github/workflows/`; if you add a new test directory,
make sure the relevant workflow `paths` matches.

Before hand-off, confirm:

- [ ] Problem and expected behavior stated.
- [ ] Diff contains only task-related changes.
- [ ] No new coupling: imports, registries, configs checked.
- [ ] Public contracts unchanged, or migration documented.
- [ ] Formatting/lint pass on changed files.
- [ ] Targeted tests pass; broader results reported.
- [ ] Docs updated for user-facing changes.
- [ ] PR title follows `[{modules}] {type}: {description}` and uses
      `[BREAKING]` when required.

## 9. Anti-Patterns

| Avoid | Do instead |
|---|---|
| Editing callers so a signature can change | Keep the signature, add optional params |
| Copying an existing parser to create a new one | Extend/parametrize the base or shared helper |
| Putting framework logic into `utils/` | Keep it in the owning package |
| "While I'm here" refactors | File a follow-up or ask first |
| Silent config fallbacks that hide typos | Validate and fail with a clear message |
| New dependency for a small utility | Use the standard library |
| Tests asserting on wall-clock output | Compare on normalized, ordered values |
| Rewriting generated or external data files | Ignore them or use `work/` scratch space |

## 10. Reference Files

- `references/checklists.md`: pre-flight, review and PR checklists with concrete
  commands.
- `references/examples.md`: worked examples of good agent patches (new parser
  backend, additive config, compatibility wrapper).

When you finish a task, update these references only if you discovered a
reusable rule that is not yet captured here.
