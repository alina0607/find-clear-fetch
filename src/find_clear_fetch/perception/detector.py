"""Pretrained RF-DETR instance segmentation for tabletop objects."""

from pathlib import Path

import supervision as sv
import torch
from PIL import Image, ImageOps
from rfdetr import RFDETRSegMedium, RFDETRSegNano, RFDETRSegSmall
from rfdetr.assets.coco_classes import COCO_CLASSES

MODELS = {"nano": RFDETRSegNano, "small": RFDETRSegSmall, "medium": RFDETRSegMedium}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(size: str = "medium"):
    return MODELS[size](device=pick_device()).inference()


def class_name(class_id: int) -> str:
    return COCO_CLASSES.get(int(class_id), f"class_{class_id}")


def load_image(path: Path) -> Image.Image:
    # Phone photos store rotation in EXIF; apply it so boxes line up.
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def annotate(image: Image.Image, detections: sv.Detections) -> Image.Image:
    labels = [
        f"{class_name(c)} {s:.0%}" for c, s in zip(detections.class_id, detections.confidence, strict=True)
    ]
    scale = sv.calculate_optimal_text_scale(image.size)
    thickness = sv.calculate_optimal_line_thickness(image.size)
    out = sv.MaskAnnotator(opacity=0.45).annotate(image.copy(), detections)
    out = sv.BoxAnnotator(thickness=thickness).annotate(out, detections)
    return sv.LabelAnnotator(text_scale=scale).annotate(out, detections, labels)
