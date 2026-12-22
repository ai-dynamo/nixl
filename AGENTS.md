# Repository instructions for AI agents

## Register documentation in CI path filters

Whenever you create, move, or rename a Markdown file (`.md` or `.mdx`) or a
README file, check its classification in `.ci/path-filters.yaml` and update
that file in the same change when needed.

- Classify documentation-only files under `components.docs` so they do not
  launch Jenkins build/test jobs. Reuse an existing matching rule when it
  already selects `docs`; do not add redundant entries.
- Check the winning component, not merely whether a pattern matches. The
  most specific matching entry wins, so `*.md` does not override `src/**`,
  `benchmark/**`, or other code subtrees. Add a more specific path or a narrow
  glob that covers documentation without excluding code from CI.
- Use the existing glob syntax: `*` matches within one path segment, and `**`
  is supported only as the entire final segment. Do not use `**/*.md` or
  `**.md`, and do not change matching semantics just to register a file.
- Inspect consumers before treating a file as documentation-only. Markdown
  used by packaging, builds, generated code, or tests must retain the
  appropriate build/test component. Existing packaging inputs include
  `/README.md`, `benchmark/kvbench/README.md`,
  `src/bindings/python/nixl-meta/README.md`, and
  `runtime/store/crates/python-bindings/README.md`.
- On moves and renames, update obsolete exact-path entries when appropriate
  and check both paths: the dispatcher considers the old and new names.
- Verify the resulting component with `load_components` and `components_for`
  in `.ci/scripts/check_path_filters.py`. Its command-line registration check
  alone does not prove a documentation file selects `docs`. Confirm that
  accompanying code changes still select their existing build components.

These filters control Jenkins jobs. GitHub Actions workflows have separate
triggers; registering documentation here does not disable those workflows.
