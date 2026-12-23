## What changes, and why

-

## Cause and owner

<!-- For a fix: what caused the problem, and which file owns it (see the table in docs/ARCHITECTURE.md)?
If this covers only the reported case, say why that is right and what will remove it. -->

## Checks

- [ ] `pytest`
- [ ] Engine, network, video or training changes: one real run, and I looked at the result
- [ ] Browser page changes: I used the page
- [ ] Packaging changes: `uv lock --check` and `uv build`
- [ ] Launcher changes: `bash -n run.sh run.command` and `scripts/test-launcher-helpers.ps1`
- [ ] `CHANGELOG.md` has a line under "Unreleased" if a user could notice the change
- [ ] No local paths, datasets, results, weights or large media
