"""Find what class names describe, without training: Grounding DINO draws boxes, and SAM 2 turns each box into a mask.

This is the third family of networks. It is slow and less exact than a trained model, so its use is a first version of the
masks for a training. It takes and returns the same as the other families (see networks.py).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from segcraft.errors import ModelError
from segcraft.models.names import background_of

DETECTORS = {"grounding-dino", "mm-grounding-dino"}  # model types that score every word of a text at every box
SEGMENTER = "facebook/sam2.1-hiera-small"
SIZE = 1024  # SAM 2 only accepts squares of this size
SURE = 0.3  # a box needs this score, as in the examples of the authors
BOXES = 40  # per image, the best ones
WHOLE = 0.9  # share of the picture from which a box says that something is in it, but not where


class PromptedNetwork(nn.Module):
    def __init__(self, detector: nn.Module, segmenter: nn.Module, words: Sequence[int], spans: Sequence[tuple[int, int]]) -> None:
        super().__init__()
        self.detector = detector
        self.segmenter = segmenter
        self.spans = list(spans)  # which words belong to which class
        self.register_buffer("words", torch.tensor([list(words)]), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        words = self.words.expand(len(images), -1)
        found = self.detector(
            pixel_values=images, input_ids=words, attention_mask=torch.ones_like(words), token_type_ids=torch.zeros_like(words)
        )
        scores = found.logits.float().sigmoid()
        scores = torch.stack([scores[..., start:end].amax(-1) for start, end in self.spans], dim=-1)
        boxes = found.pred_boxes.float()
        corners = torch.cat([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], dim=-1).clamp(0, 1) * SIZE
        return torch.stack([self._regions(*result) for result in zip(images, scores, corners)])

    def _regions(self, image: torch.Tensor, scores: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Scores (classes, h, w) of one image. A pixel belongs to the best box whose mask covers it, or to the background."""
        strength, which = scores.max(-1)
        best = strength.topk(min(BOXES, len(strength))).indices
        best = self._without_whole_pictures(image, best[strength[best] > SURE], which, boxes)
        if not len(best):
            empty = image.new_full((len(self.spans) + 1, SIZE // 4, SIZE // 4), 1e-6)
            empty[0] = 1
            return empty.log()
        masks = self.segmenter(pixel_values=image[None], input_boxes=boxes[best][None], multimask_output=False).pred_masks
        covered = masks[0, :, 0].float().sigmoid()
        weighted = covered * strength[best, None, None]
        top = weighted.max(0)
        classes = [torch.where((which[best] == index)[:, None, None], weighted, 0).amax(0) for index in range(len(self.spans))]
        nothing = strength[best][top.indices] - top.values  # more than the best class when its mask covers less than half
        return torch.stack([nothing, *classes]).clamp_min(1e-6).log()

    @staticmethod
    def _without_whole_pictures(image: torch.Tensor, best: torch.Tensor, which: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        """Drop a box around the whole picture when a smaller one shows where the same thing is."""
        filled = (image != image[:, -1:, -1:]).any(0).nonzero()  # the padding has one color and ends in the last corner
        picture = (filled.amax(0) + 1).prod() if len(filled) else SIZE * SIZE
        area = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
        whole = area > WHOLE * picture
        located = (which[best][:, None] == which[best][None, ~whole]).any(1)
        return best[~(whole & located)]

    def loss(self, images: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
        raise not_trainable()


def load(name: str, classes: Sequence[str]) -> PromptedNetwork:
    """Download both networks, and turn the class names into the text that the detector reads."""
    from transformers import AutoModelForZeroShotObjectDetection, AutoTokenizer, Sam2Model
    from transformers.utils import logging

    if len(classes) < 2 or background_of(classes) is None:
        raise ModelError(
            "This model looks for the classes you name.",
            hint="Name them with the background first, for example: --classes background,crack,pothole",
        )
    text, places = "", []
    for item in classes[1:]:
        phrase = item.lower().replace("_", " ").strip()
        places.append((len(text), len(text) + len(phrase)))
        text += f"{phrase} . "
    coded = AutoTokenizer.from_pretrained(name)(text.strip(), return_offsets_mapping=True)
    spans = []
    for start, end in places:
        inside = [index for index, (left, right) in enumerate(coded["offset_mapping"]) if start <= left < right <= end]
        spans.append((inside[0], inside[-1] + 1))

    logging.disable_progress_bar()
    before = logging.get_verbosity()
    logging.set_verbosity_error()  # it warns that SAM 2 for images is a part of SAM 2 for video, which is intended
    try:
        detector = AutoModelForZeroShotObjectDetection.from_pretrained(name, dtype=torch.float32)
        segmenter = Sam2Model.from_pretrained(SEGMENTER, dtype=torch.float32)
    finally:
        logging.set_verbosity(before)
    if len(coded["input_ids"]) > detector.config.max_text_len:
        raise ModelError(f"{len(classes)} class names are too many for this model.", hint="Look for fewer classes at a time.")
    return PromptedNetwork(detector, segmenter, coded["input_ids"], spans)


def not_trainable() -> ModelError:
    return ModelError(
        "This model looks for class names and is used as it is.",
        hint="Use it to draft masks, correct them, and train another model on them.",
    )
