# Guide

## Install

```bash
pip install segcraft            # command line and Python
pip install "segcraft[web]"     # also the browser app
pip install "segcraft[mcp]"     # also use from AI assistants
pip install "segcraft[export]"  # also export to ONNX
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

For video, masks are written only with `--save-masks`, because there is one file per frame. Each frame is segmented by
itself, so an area where two classes look alike, e.g. road and pavement, can switch between them from frame to frame.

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

## Draft masks from class names

`any-class` looks for what you name, without training. Use it to get a first version of the masks, correct them, and
train a model on the corrected ones.

```bash
segcraft predict data/images --model any-class --classes background,crack,pothole --output drafts
segcraft train --images data/images --masks drafts/masks --classes background,crack,pothole
```

The first class has to be `background`, because most pixels will belong to nothing that you named. Short, common names
work best: "crack", not "longitudinal surface defect". Look at `drafts/overlays` before you use the masks. A training
learns the mistakes in them, and a score against drafts says how well the model copies the drafts, not how good it is.
To correct a mask, use an editor or a labeling tool that keeps the pixel values.

How good the drafts are depends on how common the thing is. Measured as overlap with the labels (IoU, mean over the
classes):

| Test pictures | `any-class` | CLIPSeg at its best threshold |
|---|---|---|
| 9 photos from Pascal VOC with 10 classes, 13 names given | 0.92 | 0.75 |
| 16 endoscopy pictures from Kvasir-SEG, "polyp" | 0.28 | not better on the 8 it was run on (0.26) |

These are small tests that show the difference between common and special things, not a benchmark.

The model finds boxes with Grounding DINO and turns them into masks with SAM 2.1 (both Apache-2.0, 875 MB together). It
takes about 15 seconds per image on a CPU. It cannot be trained or exported.

## Compare models

```bash
segcraft compare outputs/train/model.pt outputs/other/model.pt --images data/test/images --masks data/test/masks
segcraft compare everyday scenes --images data/test/images --masks data/test/masks --classes background,person
```

Every model is scored on the same images at its own image size. The table shows mean IoU, images per second, size and
whether commercial use is allowed. `summary.json` adds the scores per class, and `sheet.jpg` shows the labels and each
model's result for four of the images.

`--classes` names the ids in your masks. A model with other classes is matched by name: what it calls `person` is scored
against your `person`, and everything you did not label counts as background. That tells you whether a trained model
is good enough before you label and train. `evaluate` takes `--classes` for the same reason.

The speed includes reading the images, and leaves out the first batch because the model is still warming up.

## Export to ONNX

```bash
segcraft export outputs/train/model.pt
```

This writes `model.onnx` next to the model, for programs without PyTorch. The image preparation is inside the file:

| | Name | Type | Shape |
|---|---|---|---|
| Input | `images` | uint8, RGB | 1, height, width, 3 |
| Output | `classes` | uint8 class id | 1, height, width |
| Output | `confidence` | float32, 0 to 1 | 1, height, width |

```python
import json
import onnxruntime

session = onnxruntime.InferenceSession("model.onnx")
names = json.loads(session.get_modelmeta().custom_metadata_map["class_names"])
height, width = session.get_inputs()[0].shape[1:3]
classes, confidence = session.run(None, {"images": image[None]})  # image: RGB, uint8, height x width
```

The height and width are fixed. Choose them with `--size` for models that work at any size. `keep_shape` in the metadata
says how to bring a picture to that size: `resize`, or `scale to fit, pad right and bottom with black`.

SegCraft runs every exported file once and compares it with the original. A file that gives other classes is not kept.

## Use it from an AI assistant

`segcraft mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server. An assistant can check a dataset,
start a training, compare models and look at the results, with the same functions that the command line uses.

```bash
claude mcp add segcraft -- segcraft mcp
```

For other programs that start MCP servers:

```json
{ "mcpServers": { "segcraft": { "command": "segcraft", "args": ["mcp"] } } }
```

Work that takes long becomes a job: the assistant gets an id, follows the progress and can stop it. One job runs at a
time. Results go to `outputs/agent/<job>` in the folder where the server was started. The server can read any image or
folder that the assistant names, like the command line can, and it writes only into its own job folders.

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

`evaluate`, `compare`, `export`, `check_data` and `list_models` work the same way. Errors are `segcraft.SegCraftError` with `code`,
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
| `train.learning_rate` | what suits the model | 0.0001 for region models such as `everyday`, 0.001 for the others; new layers learn ten times faster |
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
