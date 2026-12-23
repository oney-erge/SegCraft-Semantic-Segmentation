# Changelog

## Unreleased

### Changed
- `segcraft train`, `evaluate`, and `predict` now exit with status 1 and a message on stderr when nothing
  ran, for example because the input is missing. They used to exit 0. The JSON on stdout is unchanged.
- The CUDA builds of PyTorch are locked in `uv.lock` as the dependency groups `cu126` and `cu130`, and a `cpu`
  group holds the small CPU build. The launchers on Windows and Linux pick from these.
  `SEGCRAFT_TORCH_INDEX_URL` is gone; use `uv sync --group` or `pip` for another build.
- `opencv-python` 5.1 is supported.

### Security
- The web app checks that a video URL is a web address before downloading it, and refuses requests made by
  other websites.
- Updated Transformers to 5.27.1, docutils to 0.23.2, filelock to 4.7.0, and opentelemetry-api to 1.46.2 for
  published advisories.

### Fixed
- `run.bat` failed on a fresh checkout with an NVIDIA GPU, because the PyTorch version in the lockfile was not
  in the CUDA index the launcher named.
- The launcher did not find the GPU with newer NVIDIA drivers, which print "CUDA UMD Version" instead of
  "CUDA Version", and installed the CPU build without saying so.
- `run.sh` could mistake another tool on port 8000 for SegCraft, as `run.bat` did before 0.1.7.
- The side-by-side video labeled every input "Original dashcam". It now says "Original".
- `segcraft doctor` suggested outdated NumPy and OpenCV versions when an import failed.
- An explicitly requested local override now fails if the file is missing,
  instead of silently running with different settings. The CLI still discovers
  `configs/local.yaml` automatically when it exists.
- The Python configuration API can use the packaged base configuration without
  a source checkout; its README and guide examples now work with an installation.

## [0.1.7] - 2026-10-22

### Changed
- SegCraft now requires Python 3.11 or newer. Python 3.10 reaches end of life this month, and the Pillow
  release that fixes nine published advisories (13.0.0) does not support it, so a 3.10 install could not be
  patched. The test suite and the Docker image only ever ran on 3.11. `pip` on 3.10 keeps installing 0.1.6.

### Security
- Moved Pillow to 13.0 (nine advisories, fixed in 13.0.0) and certifi to 2026.10.19. Pillow 13 needs Python 3.11,
  which is why the minimum version changed.

### Fixed
- The Windows launcher decided SegCraft was already running whenever anything answered `/health` on port 8000.
  LocalDeploy uses the same port and path, so with LocalDeploy running it printed "SegCraft is already running"
  and opened LocalDeploy. `/health` now includes `"service": "segcraft"` and the launcher checks it.
- `segcraft --version` failed with "unrecognized arguments". It now prints the installed version, and
  `segcraft.__version__` is available.
- `segcraft-web --help` started the server and opened a browser instead of printing help, because the command
  took no arguments. It now accepts `--host`, `--port`, `--no-browser` and `--version`.
- When port 8000 is taken (LocalDeploy also defaults to it), `segcraft-web` used to stop with a raw uvicorn error.
  Without an explicit port it now uses the next free one and says so; an explicit busy port exits with a clear
  message and a suggested `--port`.
- The Windows launcher (`run.bat`) failed on every fresh clone: uv prints ordinary progress such as
  "Using CPython 3.12" on stderr, and Windows PowerShell 5.1 treated that as a fatal error. It also left a
  half-built `.venv` that made every retry fail. Both are fixed, and CI now runs the launcher helpers under
  Windows PowerShell 5.1.
- The Windows launcher always installed the locked CPU-only PyTorch wheel, so an NVIDIA GPU was never used
  ("CPU-only Torch build; CUDA unavailable"). When an NVIDIA GPU is found it now installs the matching CUDA
  build (cu130 or cu126, chosen from the driver) and keeps it between launches. `SEGCRAFT_CPU_ONLY=1` opts out.

## [0.1.6] - 2026-10-03

### Fixed
- The README logo and demo GIF were broken on the PyPI project page because they used relative paths. They
  now use absolute URLs.
- The Changelog link in the package metadata pointed at a `master` branch that does not exist. It now points
  at `main`.

### Changed
- The package supports NumPy 2.x and OpenCV 5.0 (`numpy>=1.26,<3.0`, `opencv-python>=4.8,<5.1`), and
  `rich` was updated to 15. The lock file moves to NumPy 2.2.6, OpenCV 5.0.0.93, torchvision 0.29.0, and
  urllib3 2.8.0 (GHSA-8988-9cw3-xx77).
- The PyPI summary now matches the repository description.
- README: logo, badges, a short quick start, and a demo GIF reduced from 19.8 MB to 5.3 MB.
- The install and run lifecycle of the launchers was hardened, and launcher readiness handling improved.
- The release workflow can complete a tagged release again after a partial failure, uses Buildx for
  release attestations, and checks out the repository before creating the GitHub release.
- CI cancels superseded runs, caches pip, and runs with read-only repository permissions. Dependabot is
  configured with grouped updates.

## [0.1.5] - 2026-08-25

### Added
- One-command native launchers for Windows, macOS, and Linux with diagnostics and repair modes.
- CPU-first Docker Compose deployment, optional NVIDIA device access, persistent outputs and model caches, and a health endpoint.
- CI coverage for launcher syntax and container startup.

### Changed
- The web launcher now waits for readiness before opening a browser.
- Tagged releases publish the Python package, GHCR image, distribution files, and GitHub release together.

## [0.1.4] - 2026-05-11

### Changed
- `segcraft doctor` now reports NumPy/OpenCV import failures such as `numpy.core.multiarray failed to import`.
- The web/video extras cap `opencv-python` below 4.12 to stay aligned with the NumPy 1.x runtime range.
- README install commands use `python -m pip` and avoid assuming the Windows `py` launcher is installed.

## [0.1.3] - 2026-05-11

### Added
- Web job stop button and cancel endpoint for downloads/prediction.
- Shared YouTube download cache keyed by URL and yt-dlp format selector.
- Fast/quality PASCAL video presets and quality Cityscapes/ADE20K SegFormer presets.
- Additional tests for download caching, cancellation, web job state, and packaged presets.

## [0.1.2] - 2026-05-11

### Added
- `segcraft doctor` runtime diagnostics for Python, installed package versions, Torch CUDA build, CUDA availability, and visible GPU names.
- Web app runtime endpoint and UI status line showing the active Torch/CUDA environment.
- `web` extra for installing the FastAPI UI, video helpers, Torch/TorchVision, and default Transformers backend in one command.

### Changed
- CUDA device failures now include Python executable, Torch version, CUDA build, visible device count, and CPU fallback guidance.
- Optional dependency ranges are capped for a calmer resolver result across NumPy, Pillow, Transformers, FastAPI, pytest, packaging, docutils, and rich.
- Missing optional dependency messages now use package install commands instead of editable checkout commands.

## [0.1.1] - 2026-05-10

### Added
- Packaged named presets for installed-package use.
- Web app preset dropdown with a custom preset path/name override.
- Additional presets for PASCAL video, ADE20K video, CPU demo video, and SMP Unet training.
- Optional FastAPI web app for video upload, YouTube input, progress, and output downloads.
- Prediction progress callback support.
- Optional-extra smoke CI and release publishing workflow.
- Real image prediction test using a dummy model when PyTorch is installed.
- Release metadata for PyPI packaging.
- Lightweight API notebook for config loading, model specs, and dataset pairing.
- Packaged CLI base config so `segcraft validate` works after wheel install.
- Direct video prediction that writes annotated overlay MP4 files from video input.
- Original-video copies and side-by-side comparison MP4 files for video prediction.
- Cityscapes video preset using SegFormer through the optional Transformers backend.
- Configurable overlay display controls for panels, region labels, confidence, percentages, and palette.
- Video sampling controls for first-N-seconds prediction and frame stride.
- Stabilized video label placement to reduce frame-to-frame jitter.
- Explicit floating-label toggle and concise GPU setup notes.
- Per-class confidence metadata in prediction overlays and `summary.json`.
- Minimal training controls for schedulers, AMP, checkpoint resume, early stopping, and JSON run summaries.

### Changed
- Config validation now treats `task.class_names` as display metadata so mismatched label lists do not block prediction experiments.
- Transformers prediction now uses model label metadata when available.
- README streamlined around install, CLI, notebooks, web app, presets, and release commands.
- Video examples now use a 16:9 prediction size to avoid square-frame distortion.
- Prediction overlays now use a vivid class palette by default.

## [0.1.0] - 2026-05-02

### Added
- Installable `segcraft` package scaffold under `src/segcraft`.
- Config system with schema validation and base/preset/local merging.
- Typed config sections through `load_config_object`.
- Dataset file discovery and image/mask pairing helpers.
- Optional model factories for TorchVision and segmentation-models-pytorch.
- Real image-folder prediction with mask and overlay outputs.
- Automatic overlay video writing for prediction outputs.
- Annotated prediction overlays with frame metadata and per-frame class summaries.
- Prediction `summary.json` with per-frame artifact paths and detected classes.
- Small video helpers for YouTube download, frame extraction, and verified video writing.
- Minimal supervised train/evaluate loops for paired image/mask datasets.
- CLI modes: `validate`, `train`, `evaluate`, `predict`.
- Workflow scaffolding with task-aware loss/metric defaults.
- Example notebook: `notebooks/01_quickstart.ipynb`.
- Tests for schema, merge semantics, and workflow summaries.
- CI workflow to run pytest.

### Changed
- README rewritten around package-first usage.
