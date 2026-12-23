<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/SegCraft-Semantic-Segmentation/main/assets/segcraft-logo.svg" width="96" height="96" alt="SegCraft logo" />
</p>

<h1 align="center">SegCraft</h1>

<p align="center"><strong>Image and video segmentation with a trained model, or with one you train on your own images.</strong></p>

<p align="center">
  <a href="https://github.com/oney-erge/SegCraft-Semantic-Segmentation/actions/workflows/ci.yml"><img src="https://github.com/oney-erge/SegCraft-Semantic-Segmentation/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <a href="https://pypi.org/project/segcraft/"><img src="https://img.shields.io/pypi/v/segcraft.svg" alt="PyPI version" /></a>
  <a href="https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/LICENSE.md"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license" /></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" />
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/SegCraft-Semantic-Segmentation/main/assets/example-street.jpg" alt="A street photo beside the result of SegCraft, where building, road, sky, person, car, truck, pavement and traffic light each have a color" width="100%" />
</p>

SegCraft labels every pixel of an image or a video with its class (e.g. road, person, sky). You can use a trained model right away, or train one on your own images and classes. Then you have a single model file that you own, and it works on another computer without a connection.

Projects with your own images often fail on small things, e.g. a mask that does not match its image, weights that are for research only, or a trained model that is later run at another image size. Therefore, SegCraft checks the labels before training, shows the license of every model and keeps the image preparation inside the model file.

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

For a video you also get the original beside the result:

<p align="center">
  <img src="https://raw.githubusercontent.com/oney-erge/SegCraft-Semantic-Segmentation/main/assets/segcraft-gpu-demo.gif" alt="A street video beside the result of SegCraft, with road, buildings, sky, trees and cars in color" width="100%" />
</p>

It uses an NVIDIA GPU when PyTorch can see one, and the CPU otherwise. `segcraft doctor` shows which one it is. On Windows, pip installs PyTorch without GPU support; `run.bat` in a checkout of this repository installs the build that matches your driver.

## Train on Your Own Classes

You need a folder of images and a folder of masks with the same file names, where the value of each pixel is the class number. Black and white masks work too.

```bash
segcraft check --images data/images --masks data/masks --classes background,crack
segcraft train --images data/images --masks data/masks --classes background,crack
segcraft predict new_photos/ --model outputs/train/model.pt
```

The [notebook](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/notebooks/train_on_your_images.ipynb) does the same with a public set of microscope images, and it also runs in [Colab](https://colab.research.google.com/github/oney-erge/SegCraft-Semantic-Segmentation/blob/main/notebooks/train_on_your_images.ipynb).

`check` finds missing masks, wrong sizes and unknown class numbers. `train` holds out a fifth of the images to score the model, and the model gives the same score later when you use it.

### First Masks from Class Names

Labeling takes the most time in a segmentation project. With the model `any-class`, you type the names of your classes and get the first masks. Then you only need to correct them before training.

```bash
segcraft predict data/images --model any-class --classes background,crack --output drafts
```

This works well for common things and badly for special ones. In a small test, the drafts overlapped 92% with the labels on 9 photos of people, animals and vehicles, but only 28% on 16 medical images of polyps. Therefore, look at the drafts before you train on them.

### Python

```python
import segcraft

trained = segcraft.train("data/images", "data/masks", classes=["background", "crack"])
segcraft.predict("new_photos", model=trained["files"]["model"])
```

## More You Can Do

- `segcraft compare` scores several models on the same labeled images and shows their speed, size and license.
- `segcraft export` writes an ONNX file that runs without PyTorch, with the image preparation inside.
- `segcraft mcp` lets an AI assistant such as Claude check your labels, start a training and look at the results.

The [guide](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/docs/GUIDE.md) shows how to use each of them.

## Models

| Name | Classes | License of the weights |
|---|---|---|
| `everyday` (default) | 133 things and surfaces | MIT |
| `everyday-large` | the same, larger model | MIT |
| `objects-fast`, `objects` | 20 objects | BSD-3-Clause |
| `scenes` | 150 indoor and outdoor classes | MIT |
| `any-class` | the ones you name; slow | Apache-2.0 |
| `street-research`, `street-research-large` | 19 street classes | NVIDIA, research only |

Most semantic segmentation models from Hugging Face work as well, e.g. `--model facebook/mask2former-swin-tiny-ade-semantic`. The data that a model was trained on has its own terms. `segcraft models` lists it for each model.

## Limits

- SegCraft labels classes and not separate objects. Two cars next to each other become one area. If you need boxes or one mask per object, Ultralytics YOLO and Detectron2 do that.
- The trained models only know their own classes. For anything else, use `any-class` as a start and label your own images.
- This is alpha software, and settings can still change between versions.

The [guide](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/docs/GUIDE.md) has every command and setting, Docker and the Python functions. The [architecture](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/docs/ARCHITECTURE.md) explains how it works, and the [roadmap](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/docs/ROADMAP.md) shows what comes next. Changes are in the [changelog](https://github.com/oney-erge/SegCraft-Semantic-Segmentation/blob/main/CHANGELOG.md).

MIT licensed. Built by [Oney Erge](https://oneyerge.com).
