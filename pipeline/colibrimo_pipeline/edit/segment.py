"""Text-prompted segmentation of the filmed frames (Phase B, D-029).

Grounding DINO tiny finds boxes for the class names, SAM 2.1 small turns each box
into a mask; both run on the GPU from Hugging Face ``transformers`` (optional
extra ``edit-ml``; torch with CUDA is installed separately, docs/editing.md).
Each frame becomes one class map (uint8, ``NONE`` where nothing was found);
where masks overlap the smaller one wins, so a poster keeps its own label on a
wall and a cup on a table. Maps are cached in ``edits/masks/`` with the models
and classes they were made with.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from colibrimo_pipeline.edit.store import EditError

NONE = 255
DETECTOR = "IDEA-Research/grounding-dino-tiny"
SEGMENTER = "facebook/sam2.1-hiera-small"
INSTALL_HINT = (
    "Labelling needs PyTorch with CUDA and transformers: "
    "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 "
    'then pip install -e "pipeline[edit-ml]" (docs/editing.md).'
)


class Segmenter:
    """Both models, loaded once. ``__call__(image) -> class map`` (H x W uint8)."""

    def __init__(self, classes: list[str], box_threshold: float, text_threshold: float):
        try:
            import torch
            from transformers import (
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
                Sam2Model,
                Sam2Processor,
            )
        except ImportError as exc:
            raise EditError(INSTALL_HINT) from exc
        if not torch.cuda.is_available():
            raise EditError("Labelling needs an NVIDIA GPU with CUDA. " + INSTALL_HINT)
        self.torch = torch
        self.classes = classes
        self.prompt = ". ".join(classes) + "."
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.dproc = AutoProcessor.from_pretrained(DETECTOR)
        self.dino = AutoModelForZeroShotObjectDetection.from_pretrained(
            DETECTOR, dtype=torch.float16
        ).to("cuda")
        self.sproc = Sam2Processor.from_pretrained(SEGMENTER)
        # Full precision: SAM 2.1's masks came out empty in float16 (D-029).
        self.sam = Sam2Model.from_pretrained(SEGMENTER).to("cuda")

    def _class_of(self, text: str) -> int | None:
        """Detector phrase -> class index (it may return e.g. 'fridge cabinet')."""
        for i, name in enumerate(self.classes):
            if name == text:
                return i
        for i, name in enumerate(self.classes):
            if name in text:
                return i
        return None

    def __call__(self, image: Image.Image) -> np.ndarray:
        torch = self.torch
        inputs = self.dproc(images=image, text=self.prompt, return_tensors="pt").to(
            "cuda"
        )
        inputs["pixel_values"] = inputs["pixel_values"].half()
        with torch.no_grad():
            out = self.dino(**inputs)
        det = self.dproc.post_process_grounded_object_detection(
            out,
            inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[image.size[::-1]],
        )[0]
        result = np.full((image.height, image.width), NONE, np.uint8)
        found = [
            (box, c)
            for box, text in zip(
                det["boxes"].float().cpu().numpy(), det["text_labels"], strict=True
            )
            if (c := self._class_of(text)) is not None
        ]
        if not found:
            return result
        sin = self.sproc(
            images=image,
            input_boxes=[[b.tolist() for b, _ in found]],
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad():
            sout = self.sam(**sin, multimask_output=False)
        masks = self.sproc.post_process_masks(
            sout.pred_masks.cpu(), sin["original_sizes"]
        )[0]
        masks = masks[:, 0].numpy() > 0
        # Biggest first, so smaller masks (objects on surfaces) are written last.
        for k in np.argsort([-m.sum() for m in masks]):
            result[masks[k]] = found[k][1]
        return result


def load_frame(path: Path, scale: float) -> Image.Image:
    image = Image.open(path).convert("RGB")
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    )


def cached_map(cache: Path, key: str) -> np.ndarray | None:
    try:
        with np.load(cache) as data:
            return data["classes"] if str(data["key"]) == key else None
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return None


def save_map(cache: Path, key: str, classes: np.ndarray) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, classes=classes, key=np.array(key))
