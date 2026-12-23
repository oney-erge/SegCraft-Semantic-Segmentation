<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/SegCraft-Semantic-Segmentation/main/assets/segcraft-logo.svg" width="96" height="96" alt="SegCraft logo" />
</p>

<h1 align="center">SegCraft</h1>

<p align="center"><strong>Image and video segmentation with a trained model, or with one you train on your own images.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/SegCraft-Semantic-Segmentation/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/SegCraft-Semantic-Segmentation/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/segcraft/"><img src="https://img.shields.io/pypi/v/segcraft.svg" alt="PyPI version" /></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" />
</p>

SegCraft labels every pixel of an image or a video with its class (e.g. road, person, sky). You can use a trained model right away, or train one on your own images and classes. Then you have a single model file that you own, and it works on another computer without a connection.

Using a segmentation model on your own images usually fails on small things: a mask that does not match its image, weights that are licensed for research only, or a trained model that is later run with a different image size. SegCraft checks the labels before training, shows the license of every model and keeps the classes and the image preparation inside the model file.

## Quick Start

```bash
pip install "segcraft[web]"
segcraft web
```

This opens SegCraft in your browser. Drop in pictures or a video and compare the original with the result. The first run downloads the model (92 MB).

The same from the command line:

```bash
segcraft predict photo.jpg
segcraft predict drive.mp4 --max-seconds 10
```

It uses an NVIDIA GPU when PyTorch can see one, and the CPU otherwise. `segcraft doctor` shows which one it is. On Windows, pip installs PyTorch without GPU support; `run.bat` in a checkout of this repository installs the build that matches your driver.

## Train on Your Own Classes

You need a folder of images and a folder of masks with the same file names, where the value of each pixel is the class number. Black and white masks work too.

```bash
segcraft check --images data/images --masks data/masks --classes background,crack
segcraft train --images data/images --masks data/masks --classes background,crack
segcraft predict new_photos/ --model outputs/train/model.pt
```

`check` finds missing masks, wrong sizes and unknown class numbers. `train` holds out a fifth of the images to score the model, and the model gives the same score later when you use it.

In Python:

```python
import segcraft

trained = segcraft.train("data/images", "data/masks", classes=["background", "crack"])
segcraft.predict("new_photos", model=trained["files"]["model"])
```

## Models

| Name | Classes | License of the weights |
|---|---|---|
| `everyday` (default) | 133 things and surfaces | MIT |
| `everyday-large` | the same, larger model | MIT |
| `objects-fast`, `objects` | 20 objects | BSD-3-Clause |
| `scenes` | 150 indoor and outdoor classes | MIT |
| `street-research`, `street-research-large` | 19 street classes | NVIDIA, research only |

Most semantic segmentation models from Hugging Face work as well, e.g. `--model facebook/mask2former-swin-tiny-ade-semantic`. The data that a model was trained on has its own terms. `segcraft models` lists it for each model.

## Limits

- SegCraft labels classes and not separate objects. Two cars next to each other become one area. If you need boxes or one mask per object, Ultralytics YOLO and Detectron2 do that.
- The trained models only know their own classes. For anything else, you need labeled images.
- This is alpha software, and settings can still change between versions.

The [guide](docs/GUIDE.md) has every command and setting, Docker and the Python functions. The [architecture](docs/ARCHITECTURE.md) explains how it works, and the [roadmap](docs/ROADMAP.md) shows what comes next. Changes are in the [changelog](CHANGELOG.md).

MIT licensed. Built by [Oney Erge](https://oneyerge.com).
