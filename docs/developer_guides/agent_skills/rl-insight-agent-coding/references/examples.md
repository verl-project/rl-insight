# Worked Examples

Illustrative patterns, not copy-paste code. Adapt to the actual interfaces in
the branch you are working on.

## Example 1: New parser backend (extension, not modification)

**Task:** add parsing for a new profiler export format.

Good agent patch:

1. New module `rl_insight/parser/<name>_parser.py`.
2. Subclass `BaseClusterParser`, implement `allocate_prof_data` and
   `parse_analysis_data`, return `list[EventRow]` with times in ms.
3. Register with `@register_cluster_parser("<name>")`.
4. Add an optional `ParserConfig` field (default empty) and a preset YAML.
5. Add `tests/parser/test_<name>_parser.py` using a tiny committed fixture.
6. Document the input layout in `docs/data/data_specification.md`.

Bad agent patch:

- Copy `mstx_parser.py` and rename strings (duplicated logic, drift risk).
- Edit `pipeline/` branching with `if name == "<name>"` (couples pipeline to
  a backend).
- Change `EventRow` fields to fit the new format (breaks all consumers).

## Example 2: Additive configuration

**Task:** make a timeout configurable.

Good agent patch:

```python
@dataclass
class OnlineConfig:
    # existing fields...
    flush_timeout_s: float = 5.0  # new, optional, preserves old behavior
```

- Read it where the timeout is currently hard-coded.
- Document the key and its default in the configuration guide.
- Add a test that omitting the key keeps the previous behavior.

Bad agent patch:

- Rename `flush_timeout` to `flush_timeout_s` (breaks preset YAML).
- Make the field required without a default (breaks existing configs).
- Read `os.environ["FLUSH_TIMEOUT"]` directly in the flushing loop.

## Example 3: Compatibility wrapper for a signature change

**Task:** a function needs an extra rank-set argument, but recipes call it
positionally.

Good agent patch:

```python
def build_events(profiles, rank_list=None, *, strict=False):
    ...
```

- The new argument is keyword-only with a default.
- All in-repo callers updated, but the old call shape still works.
- Changelog/docs note the new option.

Bad agent patch:

- Inserting `strict` as the second positional parameter, silently re-binding
  callers' `rank_list` argument.

## Example 4: Scoping a bug fix

**Task:** timeline events are occasionally offset by one rank.

Good agent patch:

- Reproduce in a focused test with a hand-built `DataMap`.
- Fix the rank assignment in the owning parser helper.
- Leave the adjacent unused imports alone; mention them as a follow-up.

Bad agent patch:

- Rewrite the reducer, rename variables, reformat the whole file and bump
  `pandas` while fixing one line.

## Example 5: When to stop and ask

Stop and ask if the task requires any of:

- Renaming/removing a public config key, CLI flag or metric.
- Changing the `EventRow` schema or time unit.
- Adding a runtime dependency or raising the minimum Python version.
- Moving code across top-level packages (`rl_insight/` <-> `experimental/`).
- Touching multiple parsers/pipelines for an "architecture cleanup".

Propose the smallest compatible path and let the owner decide.
