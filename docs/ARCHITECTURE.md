# Architecture

One operation, one implementation. The command line, the Python API, the web app and the MCP server call the same
functions in `segcraft/api.py`, so they give the same results and the same errors.

```text
cli/main.py   webapp.py   mcp_server.py       interfaces: read arguments, show progress, print or serve results
      |            \     jobs.py   /          work that can be watched, stopped and found again
      |             \      |      /
                 api.py                       predict, train, evaluate, compare, export, check_data
        /       |       |        \
prediction  training  scoring  comparison     what is done with the masks
        \       |       |        /
              engine.py                       images in, masks out: the only prediction loop
                  |
  models/ (model, networks, prompted, catalog)    the network and everything needed to use it correctly
```

## Who owns what

Fix a problem in the file that owns it. If a change needs the same rule in two places, one of them is wrong.

| Question | Owner |
|---|---|
| Which settings exist, their limits and defaults | `config.py` |
| How an image or a mask file is read | `data/files.py` |
| Which mask belongs to which image, and what counts as a labeling mistake | `data/dataset.py` |
| Which trained models are offered, and under which license | `models/catalog.yaml` |
| How a library's network is built and called | `models/networks.py` |
| How things are found by their name, without training | `models/prompted.py` |
| When two class names mean the same, and which class is the background | `models/names.py` |
| What a saved model contains, and which size an image is resized to | `models/model.py` |
| How pixels become masks, batch size, memory | `engine.py` |
| What a score means, and how other class names are matched | `scoring.py` |
| What an ONNX file takes and returns, and whether it is right | `onnx_file.py` |
| Reading, writing and downloading video | `video.py` |
| Colors, borders and the class panel | `render.py` |
| Whether a job runs, was stopped, or finished | `jobs.py` |
| What an error is called and what to do about it | `errors.py` |
| Which PyTorch build gets installed | `[dependency-groups]` in `pyproject.toml`, locked in `uv.lock` |

## The model file

`segcraft train` writes one file that works on another computer without a connection. It holds:

- a description that rebuilds the network
- the weights
- the class names, in the order of their ids
- the size and color normalization that images need
- the license of the starting weights and what they were trained on
- how it was trained: images, epoch, score and SegCraft version

Version 0.1 kept the network's settings in YAML and the weights in a checkpoint. `predict` did not load the
checkpoint, so a model that scored 0.98 mIoU in training scored 0.18 to 0.40 when it was used. Training now scores with
the same engine that `predict` uses, and `tests/test_training.py` fails if the two ever disagree.

The file is read with PyTorch's `weights_only=True`, so opening someone else's model cannot run code from it.

## Three families of networks

Some networks score every class at every pixel (SegFormer, UPerNet, DeepLabV3, U-Net). Others propose regions and name
each one (EoMT, Mask2Former, MaskFormer). `networks.py` wraps both so that they take normalized images and return scores
per class, and each keeps the training loss it was designed for. Nothing else in SegCraft knows which family it is using.

Each family also has its own learning rate, because one rate does not fit both. It was measured with 48 training images
of cell nuclei and 10 other images for the score (IoU of the nuclei at 256x256, one run each, so differences of a few
hundredths mean nothing):

| Network | Epochs | 0.0001 | 0.0003 | 0.001 |
|---|---|---|---|---|
| LR-ASPP MobileNetV3 (`objects-fast`) | 6 | 0.13 | 0.40 | 0.59 |
| the same | 30 | 0.62 | | 0.76 |
| SegFormer B0 (`street-research`) | 6 | 0.62 | 0.79 | 0.78 |
| U-Net ResNet-34 | 6 | 0.77 | 0.73 | 0.76 |
| DeepLabV3 ResNet-50 (`objects`) | 3 | 0.56 | 0.68 | 0.69 |
| UPerNet ConvNeXt-T (`scenes`) | 3 | 0.70 | 0.78 | 0.74 |

EoMT, a region network, is different: at 0.001 its loss doubled in the first epoch and it gave every pixel the same class.

The third family has no classes of its own. `any-class` gets them as text: Grounding DINO finds boxes for each name, and
SAM 2.1 turns the boxes into masks. It has the same input and output, so it can draft masks, be scored and be compared
like any other model, and there is no separate drafting command. CLIPSeg, a single network that is several times faster,
was measured as the alternative and drew less exact masks ([numbers](GUIDE.md#draft-masks-from-class-names)).
Autodistill was not used as a base: its last release is from November 2024, and these two networks come with
`transformers`, which SegCraft needs anyway.

Networks with a fixed input size, such as EoMT, get the image scaled to fit and padded. `networks.takes_any_size` finds
this out by trying, so there is no list of such models.

## The prediction loop

`engine.segment` takes a stream of images of any size and yields batches of masks at the original size. Images are
resized, normalized, enlarged back and counted on the GPU; reading and encoding run in background threads. The batch
size comes from the memory that the first image used and the memory that is free, because Windows slows down heavily
instead of failing when a GPU is overfull.

Video is encoded as H.264 by the ffmpeg program that comes with `imageio-ffmpeg`. It runs as a separate program, writes
both videos in one pass, and copies the sound of the source.

SegCraft has no compiled code of its own. Version 0.1 spent most of its time between the steps: copying every frame to
the CPU and back, one at a time. Compiled code would not have fixed that.

## Jobs in the web app and the MCP server

`jobs.py` follows these rules, and `tests/test_jobs.py` checks each one:

- One job runs at a time, because a model fills the GPU.
- A stop that is accepted before a job ends always wins, also over an error. A later stop sees how the job ended.
- Every change of status is written to `job.json` before it is shown. If writing fails, the job is shown as failed or
  canceled with the reason, never as completed.
- After a restart, a job that was running is reported as interrupted. It is never started again by itself.
- Result files are offered only after the job has completed, and only while their size and time are unchanged.
- Progress is kept in memory only. It changes many times per second and is worthless after a restart.

The rules hold inside one server process. Do not run several workers on the same output folder. The web app keeps its jobs
in `outputs/web` and the MCP server in `outputs/agent`, so they can run side by side.

## Training

- `model.pt` is the epoch with the best score. `last.pt` also holds the optimizer and the history for `--resume`.
  Both are written to a temporary file first, so a crash never leaves a broken model.
- A resumed run draws the same random numbers as an uninterrupted one. GPU results can still differ in the last digits.
- A part of the images is held out by a fixed seed when no validation folder is given, so scores can be compared
  between runs on the same data.
- Mistakes in the data stop the training before a model is loaded.

## Changing SegCraft

- **A new trained model** is an entry in `catalog.yaml`. If it needs code, `networks.py` does not cover its family yet;
  extend that, not the entry.
- **A new setting** is a field in `config.py`. The command line, YAML files, `segcraft config` and the check that keeps
  the guide complete pick it up from there.
- **A new interface** calls `api.py` and passes on `SegCraftError.to_dict()`.
- **Other projects** use the package, the command line with `--json`, or the files it writes. They do not import
  internal modules.

Signs that a change is in the wrong place: a condition for one model, site or file; a list that someone has to keep up
to date; a second copy of a rule; a retry or a longer timeout without a known cause.
