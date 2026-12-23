# AGENTS.md

## Project

SegCraft labels every pixel of images and videos with a trained model, and trains a model on a user's own images. The
command line, the Python API, the browser app and the MCP server are thin layers over the same functions in `src/segcraft/api.py`.

`docs/ARCHITECTURE.md` says which file owns which question, and why. `docs/GUIDE.md` is the user reference.
`docs/ROADMAP.md` has the direction and what is next.

## Commands

```bash
uv sync --frozen --all-extras --group cpu   # or --group cu130 / cu126 with an NVIDIA GPU
uv run --no-sync pytest
uv run --no-sync segcraft doctor
```

`pytest` needs no network, no downloads and no GPU, and takes about a minute. `SEGCRAFT_FULL_TESTS=1` turns a skipped
test into a failure, as in CI.

## No patchwork

Fix a problem in the file that owns it, for every case it covers.

- Before writing code, name the cause and its owner from the table in `docs/ARCHITECTURE.md`.
- A condition for one model, site or file, a list that someone must keep up to date, a second copy of a rule, and a
  retry over an unexplained failure are signs of a patch. Say so and propose the change at the owner instead.
- A behavior that exists in one interface only is a bug. Put it in `api.py` or below.
- A default, a limit or a setting name appears in `config.py` and nowhere else in the code.
- Do not add a language, an engine or compiled code without a measurement that shows the current design cannot do it.

## Rules

- `predict`, `evaluate` and the score during training use the same engine. Never add a second path.
- Raise a `SegCraftError` with a `hint` for anything a user can fix. Other exceptions are bugs.
- Report the real device, model, license and score. Never describe a result that was not observed.
- State the license of weights and the terms of their training data separately, and check both at the source.
- Tests build tiny networks with random weights. `tests/conftest.py` fails any test that opens a connection.
- Changes to `jobs.py` keep the rules in its docstring; each has a test in `tests/test_jobs.py`.
- Do not commit local paths, datasets, results, weights, notebook output or large media. Confirm the right to
  redistribute before adding a picture, a video or a dataset.
- Do not publish to PyPI or TestPyPI and do not start a release workflow unless asked.

## Verification

| Change | Check |
|---|---|
| Text only | paths and links exist; `git diff --check` |
| Code | the test file next to the change, then `pytest` |
| Engine, networks, video, training | also one real run on a GPU, and look at the output |
| MCP server | `tests/test_mcp_server.py`, and one conversation through a real client |
| Browser page | open it, run a picture and a video, stop one job; check light, dark and a narrow window |
| Packaging | `uv lock --check`, `uv build`, `uvx twine check dist/*`, then install the wheel elsewhere and use it |
| Launchers | PowerShell parsing, `bash -n run.sh run.command`, `scripts/test-launcher-helpers.ps1`, `docker compose config` |

Say which of these were skipped and why.

## Git

- Keep unrelated changes and commits separate. Use the configured repository-owner identity.
- Do not add assistant names, co-author trailers, session links or tool attribution.

## Install and run contract

- `run.bat`, `run.ps1`, `run.command` and `run.sh` are the entry points for users and keep the actions `run`, `doctor`,
  `repair`, `docker`, `logs` and `stop`.
- `scripts/install-utils.*` come from the shared launcher kit. Change them there and update with
  `uvx copier update -a .copier-answers.launcher-kit.yml`, not here.
- Use the `native-app-delivery` skill when changing setup, repair, Docker or launcher behavior. That name is internal
  and must not appear in product copy or the README.
