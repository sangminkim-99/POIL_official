"""Minimal bounding-box drawer for Rex-Omni / SAM2 visualizations."""

from typing import Any, Dict, List, Optional, Tuple
from PIL import Image, ImageDraw, ImageFont

_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (255, 225, 25),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
]


def _load_font(size: int = 16) -> ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class BBoxDrawer:
    """Draw labelled bounding boxes on PIL images."""

    def __init__(self, line_width: int = 6, font_size: int = 16):
        self.lw = line_width
        self.font = _load_font(font_size)

    def draw_boxes(
        self,
        image: Image.Image,
        boxes: List[List[float]],
        labels: Optional[List[str]] = None,
        colors: Optional[List[Tuple[int, int, int]]] = None,
    ) -> Image.Image:
        img = image.copy()
        draw = ImageDraw.Draw(img)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            c = colors[i] if colors and i < len(colors) else _PALETTE[i % len(_PALETTE)]
            draw.rectangle([(x0, y0), (x1, y1)], outline=c, width=self.lw)
            if labels and i < len(labels):
                self._draw_label(draw, labels[i], x0, y0, c)
        return img

    def draw_boxes_by_category(
        self,
        image: Image.Image,
        predictions: Dict[str, List[Dict[str, Any]]],
    ) -> Image.Image:
        img = image.copy()
        draw = ImageDraw.Draw(img)
        for ci, (category, dets) in enumerate(predictions.items()):
            c = _PALETTE[ci % len(_PALETTE)]
            for det in dets:
                if det.get("type") != "box":
                    continue
                x0, y0, x1, y1 = det["coords"]
                draw.rectangle([(x0, y0), (x1, y1)], outline=c, width=self.lw)
                self._draw_label(draw, category, x0, y0, c)
        return img

    def _draw_label(
        self, draw: ImageDraw.ImageDraw, text: str, x: float, y: float, color: Tuple
    ) -> None:
        bb = draw.textbbox((x, y), text, font=self.font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        draw.rectangle([(x, y - th - 4), (x + tw + 6, y)], fill=color)
        draw.text((x + 3, y - th - 2), text, fill=(255, 255, 255), font=self.font)
