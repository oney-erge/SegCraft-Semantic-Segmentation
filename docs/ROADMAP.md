# Roadmap

## Aim

SegCraft should take you from a folder of images to a segmentation model that you own and can use at work. It is for engineers and researchers with a small set of their own images and one GPU.

Three things decide what gets added:

- It has to help with your own images, not only with a benchmark.
- It has to work the same from the command line, Python and the browser.
- The license has to be clear, for the code and for the weights.

## Where It Is Now

Version 0.2 covers the full path: check the labels, train, score the model and use it on images and video. The model file holds everything that is needed to use it.

## Next, in This Order

1. **Draft masks from class names.** Labeling is the slowest part of a segmentation project. You would type the names of your classes, a large model would draw the first masks, and you would correct them before training a small model.
2. **Use from AI assistants (MCP).** An assistant could check a dataset, start a training and look at the result through the same functions that the command line uses.
3. **Compare two models** on the same images, with the scores per class and the images where they differ the most.
4. **Export to ONNX**, so that a trained model can run without PyTorch.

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
