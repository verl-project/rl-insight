# Agent Checklists

Concrete checklists for each phase. Copy the relevant one into your working
notes and tick items off as you go.

## Pre-flight

- [ ] Task restated: observable behavior before vs. after.
- [ ] Owning module identified (see repo map in `SKILL.md`).
- [ ] All callers found: `rg "<symbol>" rl_insight experimental tests docs`.
- [ ] Existing extension point checked: registry, `DataEnum`, config dataclass.
- [ ] Blast radius listed: files to change, docs, tests, CI paths.
- [ ] Public contract impact assessed (CLI, config, metrics, output schema).
- [ ] Open questions raised *before* editing, with a proposed default.

Useful discovery commands:

```bash
rg --files rl_insight/parser rl_insight/pipeline
rg "register_(cluster_)?(parser|visualizer)" rl_insight
rg "class .*Config" rl_insight/config
rg "DataEnum\.\w+" rl_insight tests
```

## Implementation

- [ ] Change is confined to the owning layer; no reverse imports added.
- [ ] No private symbols imported across modules.
- [ ] New config fields are optional with safe defaults, or validated loudly.
- [ ] New optional dependencies imported lazily with a clear error.
- [ ] Logging includes context (path, rank, role) but no payload dumps.
- [ ] Errors are specific; no bare `except`.
- [ ] Shared logic extracted instead of copied.
- [ ] New modules have docstrings with input, output and units.

## Compatibility

- [ ] Existing CLI keys, config keys, env vars unchanged.
- [ ] Dataclass fields only added, never renamed or repurposed.
- [ ] Enum members only added; existing names keep their semantics.
- [ ] Metric names and labels unchanged (or new metrics added).
- [ ] Parser output `EventRow` fields and time units unchanged.
- [ ] Persisted data layout and output paths unchanged.
- [ ] Function signatures unchanged; compatibility wrapper added if not.
- [ ] Breaking change (if any) has sign-off, `[BREAKING]` title, migration doc.

## Verification

```bash
pre-commit run --files $(git diff --name-only)
pytest tests/parser -q            # or the closest test package
pytest tests/special_sanity -q
pytest -q                         # full run when feasible
```

- [ ] Ruff and ruff-format clean on changed files.
- [ ] mypy clean on changed files.
- [ ] License headers present in new Python files.
- [ ] `python -m compileall` passes on changed packages.
- [ ] Targeted tests pass; failures are new, not pre-existing.
- [ ] Broader tests run or explicitly deferred with a reason.
- [ ] Test fixtures are small, deterministic and committed only if needed.

## Review Self-Check

Read `git diff` as a reviewer:

- [ ] Every hunk is explained by the task.
- [ ] No whitespace-only, import-order or reordering noise.
- [ ] No debug prints, commented-out code, TODO stubs left behind.
- [ ] Names follow local conventions; no unnecessary abbreviations.
- [ ] Docstrings and comments add information, not restatement.
- [ ] Docs build inputs updated if new pages were added (`docs/index.rst`).

## Hand-off

- [ ] PR title: `[{modules}] {type}: {description}` (modules/types from
      `tests/special_sanity/check_pr_title.py`).
- [ ] PR body: problem, approach, compatibility, test evidence, risks.
- [ ] Linked issue or RFC.
- [ ] Screenshots/plots for visualization changes.
- [ ] Follow-ups listed separately instead of bundled into this change.
