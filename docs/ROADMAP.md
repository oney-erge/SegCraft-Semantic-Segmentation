# Roadmap

## Aim

SegCraft should take you from a folder of images to a segmentation model that you own and can use at work. It is for engineers and researchers with a small set of their own images and one GPU.

Three things decide what gets added:

- It has to help with your own images, not only with a benchmark.
- It has to work the same from the command line, Python and the browser.
- The license has to be clear, for the code and for the weights.

## Where It Is Now

Version 0.2 covers the full path. You can draft the first masks from class names, check the labels, train, compare the models and use the best one on images and video. The model file holds everything that is needed to use it, and it can be exported to ONNX. AI assistants can do the same steps through MCP.

## Next, in This Order

1. **Correct masks in the browser.** The drafts from class names still need another program to fix them. A brush and an eraser in the browser app would close this gap.
2. **Steadier video.** Each frame is labeled by itself, so a large surface can switch between two similar classes, e.g. road and pavement. The frames before it should be used too.
3. **Speed results.** `scripts/benchmark.py` measures the frames per second on a fixed video. The guide should show the results on common GPUs for each version.
4. **Label the images that help the most.** After a first training, the model can show the images where it is least sure. These are the ones worth labeling next.
5. **Examples from real projects**, with the number of images, the training time and the score.

## Not Planned

- Boxes, one mask per object, and tracking. Other tools do this well.
- A hosted service or accounts. SegCraft runs on your computer.
- Its own training language or compiled engine. The time is spent in the model and the video encoder, and both are already compiled.

## How Progress Is Measured

| Question | Measure |
|---|---|
| Does a trained model keep its quality when it is used | the score in training and in `evaluate` is the same (tested in every change) |
| Can a new user get a result | one command after the installation, without a settings file |
| Is it fast enough | frames per second on the same video, before and after a change |
| Does it help anyone | issues and results from people who trained on their own images |

If you try SegCraft on your own images, an issue with what worked and what did not would help me decide what to improve first.
