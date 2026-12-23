# Changelog

## Unreleased

Version 0.2 is a rewrite of the parts between the model and the user. Commands, settings and model files from 0.1 do not
carry over; the table below shows the replacements.

### Added
- `segcraft predict photo.jpg`, `drive.mp4`, a folder or a link works without a configuration file.
- `segcraft train --images ... --masks ... --classes ...` trains any offered model on your own classes, including
  Hugging Face models, which 0.1 could only run.
- Training writes one `model.pt` that holds the weights, the class names, the image preparation and the license. It works
  on another computer without a connection.
- `segcraft check` finds labeling mistakes before training: missing masks, wrong sizes, ids without a name, rare classes.
- Black and white masks and masks with a color palette are read correctly.
- `segcraft models` lists the trained models with their license and whether commercial use is allowed.
- Scores per class: IoU, precision and recall.
- The browser app takes pictures as well as video, compares before and after with a slider, lists the models you trained,
  and keeps a list of recent results.
- `--json` for every command, with one format for errors.
- `--model any-class --classes background,crack` finds what you name without training, for a first version of the masks.
- `segcraft compare` scores several models on the same labeled images, with speed, size, license and example pictures.
- `segcraft export` writes an ONNX file with the image preparation inside, and checks it against the original.
- `segcraft mcp` lets an AI assistant check data, train, predict and compare (Model Context Protocol).
- A notebook that trains on a public set of microscope images, and `scripts/benchmark.py`, which measures frames per second.
- `evaluate` and `compare` match classes by name, so a trained model can be scored on labels with other classes.

### Changed
- The default model is EoMT (MIT license, 133 everyday classes). The SegFormer models that 0.1 used by default are
  licensed for research only; they are still available as `street-research` and `street-research-large`.
- Videos are written as H.264, so they play in browsers, and keep the sound of the source.
- The learning rate suits the kind of network when it is not given: 0.0001 for region models such as `everyday`, 0.001 for
  models that score every pixel.
- Prediction runs in batches and keeps pixels on the GPU, with reading and encoding in the background.
- `pip install segcraft` installs everything needed to predict and train. The extras `torch`, `transformers`, `video` and
  `app` are gone; `web` and `smp` remain, and `export` and `mcp` are new.
- A failed command exits with 2 and says what to do next.

| 0.1 | 0.2 |
|---|---|
| `segcraft-web` | `segcraft web` |
| `segcraft validate` | `segcraft config` |
| `--preset cityscapes_video`, `cpu_video_demo` | `--model street-research` |
| `--preset cityscapes_quality_video` | `--model street-research-large` |
| `--preset pascal_fast_video` | `--model objects-fast` |
| `--preset pascal_video`, `pascal_quality_video` | `--model objects` |
| `--preset ade20k_video`, `ade20k_quality_video` | `--model scenes`, or a Hugging Face id |
| `--preset smp_unet_resnet34` | `--model unet --set model.encoder=resnet34` |
| `--preset fast_dev`, `quality`, `binary_quickstart` | flags of `segcraft train` |
| `--local configs/local.yaml` | `--config FILE` |
| `run_prediction(config)` | `segcraft.predict(source, ...)` |
| checkpoints from 0.1 | train again; they do not hold the class names |

### Fixed
- `predict` used the published weights instead of the ones that were just trained unless the checkpoint was set in a
  second place. A model that scored 0.98 mIoU in training scored 0.18 to 0.40 when used.
- Classes that appear in neither the labels nor the prediction counted as 0 in mean IoU. A perfect prediction with 2 of 21
  classes scored 0.095.
- Masks with a color palette, such as PASCAL VOC and SegCraft's own output, were read as brightness, so ids 0, 1, 2 and 20
  became 0, 38, 75 and 52.
- The summary listed only the classes that fit into the panel on the image.
- Images with the same name in different folders overwrote each other's results.
- Photos from phones were processed without their rotation.

### Changed since 0.1.7 in the installation
- The CUDA builds of PyTorch are locked in `uv.lock` as the dependency groups `cu126` and `cu130`, and a `cpu`
  group holds the small CPU build. The launchers on Windows and Linux pick from these.
  `SEGCRAFT_TORCH_INDEX_URL` is gone; use `uv sync --group` or `pip` for another build.
- `opencv-python` 5.1 is supported.
- `run.bat` failed on a fresh checkout with an NVIDIA GPU, because the PyTorch version in the lockfile was not
  in the CUDA index the launcher named.
- The launcher did not find the GPU with newer NVIDIA drivers, which print "CUDA UMD Version" instead of
  "CUDA Version", and installed the CPU build without saying so.
- `run.sh` could mistake another tool on port 8000 for SegCraft, as `run.bat` did before 0.1.7.

### Security
- The web app checks that a video URL is a web address before downloading it, and refuses requests made by
  other websites.
- Updated Transformers to 5.27.1, docutils to 0.23.2, filelock to 4.7.0, and opentelemetry-api to 1.46.2 for
  published advisories.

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
