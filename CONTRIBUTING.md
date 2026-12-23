# Contributing

## Set up

```bash
git clone https://github.com/oney-erge/SegCraft-Semantic-Segmentation.git
cd SegCraft-Semantic-Segmentation
uv sync --frozen --all-extras --group cpu
```

Use `--group cu130` or `--group cu126` with an NVIDIA GPU. With pip: `pip install -e ".[web,smp,dev]"`.

## Check your change

```bash
uv run --no-sync pytest
```

The tests need no network, no downloads and no GPU. They build tiny networks with random weights, so they check that
SegCraft treats a model correctly, not that a published model is good. If you change the engine, a network, video or
training, also run it once on a real image and look at the result.

If you change packaging, run `uv lock --check` and `uv build`. If you change a launcher, run `bash -n run.sh run.command`
and, on Windows, `powershell -NoProfile -File scripts/test-launcher-helpers.ps1`. CI runs all of this too.
When a change is about speed, run `python scripts/benchmark.py VIDEO` before and after it.

## What makes a change easy to accept

- It is in the file that owns the question. The table in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) shows which.
- It fixes every case of the problem, not only the one that was reported.
- It has a test that failed before.
- An error that a user can fix is a `SegCraftError` that says how.
- `CHANGELOG.md` has a line under "Unreleased" if a user could notice it. Before a release, these lines move into a
  section for the version; the release workflow stops if that section is missing.
- It contains no local paths, datasets, results, weights, notebook output or large media.

A new trained model is usually one entry in `src/segcraft/models/catalog.yaml`. Please link the license of the weights
and the terms of the data they were trained on.

## Report a problem

Use the issue templates. For anything that affects security, read [SECURITY.md](SECURITY.md) first and do not post
details in a public issue.
