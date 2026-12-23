# Guide

## Install

```bash
pip install segcraft            # command line and Python
pip install "segcraft[web]"     # also the browser app
pip install "segcraft[smp]"     # also U-Net, FPN and other architectures from segmentation-models-pytorch
```

SegCraft needs Python 3.11 or newer. On Linux, pip installs a PyTorch that can use an NVIDIA GPU. On Windows it does
not; install PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first. `segcraft doctor` shows
whether the GPU can be used.

From a checkout, the launcher does all of this, picks the PyTorch build that matches your NVIDIA driver, and opens the
browser app:

```bash
./run.sh           # Linux
./run.command      # macOS
.\run.bat          # Windows
```

The same launcher takes `doctor`, `repair`, `docker`, `logs` and `stop`. On Windows, use `.\run.ps1 doctor` and so on.
Set `SEGCRAFT_CPU_ONLY=1` to skip the GPU build. A failed setup leaves details in `.setup/install.log`.

With Docker on a computer with an NVIDIA GPU:

```bash
docker compose -f compose.yaml -f compose.nvidia.yaml up --build
```

The container listens on this computer only and keeps results and downloaded models in named volumes.

## Label images and videos

```bash
segcraft predict photo.jpg
segcraft predict photos/ --output results
segcraft predict drive.mp4 --max-seconds 10
segcraft predict https://www.youtube.com/watch?v=VIDEO --every 3
```

The first run downloads the model. Results go to `outputs/<name of the input>`:

| File | Content |
|---|---|
| `overlays/` | images with the classes painted over them |
| `masks/` | one PNG per image: the pixel value is the class id, and viewers show it in color |
| `overlay.mp4` | the video with the classes painted over it, with its sound |
| `comparison.mp4` | the original beside the result |
| `summary.json` | classes with their share of the pixels, average confidence and color; speed; model and license |

For video, masks are written only with `--save-masks`, because there is one file per frame.

Add `--json` to any command to get the summary on standard output and nothing else. A failed command exits with 2 and
says what to do next; with `--json` the same comes as `code`, `message` and `hint`.

## Choose a model

```bash
segcraft models
segcraft predict photo.jpg --model scenes
segcraft predict photo.jpg --model facebook/mask2former-swin-tiny-ade-semantic
```

`--model` takes a name from the list, a file written by `segcraft train`, or a semantic or universal segmentation model
from Hugging Face. The list shows for every model whether its publisher allows commercial use. The data a model was
trained on has its own terms, so the list names it too.

## Train on your own classes

You need a folder of images and a folder of masks with the same file names. A mask is a PNG of the same size as its
image, and each pixel holds a class id, starting with 0. Black and white masks work too: white is class 1.

```bash
segcraft check --images data/images --masks data/masks --classes background,crack,rust
segcraft train --images data/images --masks data/masks --classes background,crack,rust
segcraft predict new_photos/ --model outputs/train/model.pt
```

`segcraft check` finds images without a mask, masks of another size, and ids without a name. It also warns about classes
that are missing or very rare. `segcraft train` runs the same check first.

A fifth of the images is held out to score the model after every epoch. To choose them yourself, use `--val-images` and
`--val-masks`. `outputs/train/model.pt` is the epoch with the best score, and it is all you need to use the model on
another computer.

```bash
segcraft train --images data/images --masks data/masks --classes classes.txt --epochs 60 --batch-size 2
segcraft train --images data/images --masks data/masks --resume outputs/train/last.pt --epochs 90
segcraft evaluate --images data/test/images --masks data/test/masks --model outputs/train/model.pt
```

`classes.txt` has one name per line. The score is mean IoU: for each class, the overlap of prediction and label divided
by their union, averaged over the classes that occur. `evaluate` also lists precision and recall per class.

If the GPU runs out of memory, use a smaller `--batch-size`.

## The browser app

```bash
segcraft web
segcraft web --port 8080 --no-browser
```

Drop in pictures or a video, or paste a link. Models that you trained on this computer appear in the list. The app
listens on this computer only and has no sign-in; read [SECURITY.md](../SECURITY.md) before you change `--host`.
`SEGCRAFT_HOST` and `SEGCRAFT_PORT` set the defaults.

## Python

```python
import segcraft

summary = segcraft.predict("drive.mp4", max_seconds=10)
print(summary["files"]["overlay"], summary["classes"][:3])

trained = segcraft.train("data/images", "data/masks", classes=["background", "crack"], epochs=30)
model = segcraft.load_model(trained["files"]["model"])
mask = model.predict(image)  # a NumPy RGB image in, one class id per pixel out
```

`evaluate`, `check_data` and `list_models` work the same way. Errors are `segcraft.SegCraftError` with `code`,
`message` and `hint`. Every function that takes long accepts `on_progress`, which gets a dictionary with `stage`,
`done`, `total` and `percent`, and `should_stop`, which stops the work when it returns true.

## Settings

Common settings have a flag. Any setting can come from a YAML file or from `--set`; flags win over the file.

```bash
segcraft config
segcraft train --config project.yaml
segcraft predict photo.jpg --set predict.overlay_alpha=0.6 --set display.position=top_right
```

```yaml
data:
  images: data/images
  masks: data/masks
  classes: [background, crack, rust]
train:
  epochs: 60
```

| Setting | Default | Meaning |
|---|---|---|
| `model.name` | `everyday` | what `--model` sets |
| `model.encoder` | | encoder for an architecture such as `unet`, for example `resnet34` |
| `model.pretrained` | true | false starts training from random weights |
| `model.image_size` | the model's own | `[height, width]` the model works at; images keep their shape |
| `data.images`, `data.masks` | | training images and masks |
| `data.val_images`, `data.val_masks` | | images and masks to score on |
| `data.val_fraction` | 0.2 | share of the images held out when there are no validation folders; 0 trains without a score |
| `data.classes` | from the masks | class names, starting with id 0 |
| `data.mask_suffix` | | `_mask` if `photo_mask.png` belongs to `photo.jpg` |
| `data.ignore_index` | 255 | mask value that is neither learned nor scored |
| `train.epochs` | 30 | passes over the images |
| `train.batch_size` | 4 | images per step |
| `train.learning_rate` | 0.0001 | new layers learn ten times faster |
| `train.loss` | `cross_entropy_dice` | or `cross_entropy`; region models such as `everyday` use their own loss |
| `train.augment` | true | vary scale, position, mirroring and color |
| `train.half_precision` | true | faster and smaller, on a GPU only |
| `train.patience` | | stop after this many epochs without a better score |
| `train.seed` | 42 | start value for everything random |
| `train.resume` | | a `last.pt` file to continue from |
| `predict.max_seconds` | the whole video | stop after this many seconds |
| `predict.every` | 1 | use every Nth frame |
| `predict.save_masks` | images only | write class ids as PNG |
| `predict.overlay_alpha` | 0.45 | strength of the colors, from 0 to 1 |
| `display.panel` | true | draw the class names onto the result |
| `display.max_classes` | 8 | rows in that panel |
| `display.position` | `bottom_left` | or `top_left`, `top_right`, `bottom_right` |
| `runtime.device` | `auto` | `auto`, `cpu`, `cuda` or `cuda:1` |
| `runtime.output` | `outputs` | folder for results |
| `runtime.batch_size` | fits the free memory | images per batch when predicting |
| `runtime.workers` | 4 | threads that read and write files |

## Develop

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the setup and the checks, and [ARCHITECTURE.md](ARCHITECTURE.md) for
where things live.

Releases use `.github/workflows/release.yml` with PyPI trusted publishing (owner `oney-erge`, repository
`SegCraft-Semantic-Segmentation`, environment `pypi`). A `v*` tag publishes the package, the container image and the
GitHub release. A manual run can publish to TestPyPI only.
