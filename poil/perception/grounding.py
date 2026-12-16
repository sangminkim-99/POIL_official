"""
Grounding configuration and Rex-Omni wrapper for semantic transfer.

Provides dataclasses for grounding phrase configs (JSON-serializable)
and a SemanticGrounder that wraps Rex-Omni's detection API.
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

# Add Rex-Omni (third_party/rex_omni) to path
_REX_OMNI_PATH = str(Path(__file__).resolve().parents[2] / "third_party")
if _REX_OMNI_PATH not in sys.path:
    sys.path.insert(0, _REX_OMNI_PATH)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class GroundingPhrase:
    """A single grounding phrase describing a semantic part."""
    name: str       # e.g. "handle", "body"
    phrase: str     # e.g. "curved handle on the right side"
    description: Optional[str] = None


@dataclass
class GroundingConfig:
    """Configuration for a semantic transfer grounding task.

    Two-stage: object-level phrases detect the whole object,
    then part-level phrases detect parts within the object crop.
    """
    demo_object_phrase: GroundingPhrase       # e.g. "coffee mug"
    target_object_phrase: GroundingPhrase     # e.g. "tea cup"
    demo_phrases: List[GroundingPhrase]       # part phrases
    target_phrases: List[GroundingPhrase]     # part phrases
    task_description: Optional[str] = None
    demo_data: Optional[str] = None          # path to demo RGBD data dir
    target_data: Optional[str] = None        # path to target RGBD data dir
    output_dir: Optional[str] = None         # output directory for results

    # --- serialization ---
    @classmethod
    def from_json(cls, json_path: str) -> "GroundingConfig":
        with open(json_path, "r") as f:
            data = json.load(f)
        return cls(
            demo_object_phrase=GroundingPhrase(**data["demo_object_phrase"]),
            target_object_phrase=GroundingPhrase(**data["target_object_phrase"]),
            demo_phrases=[GroundingPhrase(**p) for p in data["demo_phrases"]],
            target_phrases=[GroundingPhrase(**p) for p in data["target_phrases"]],
            task_description=data.get("task_description"),
            demo_data=data.get("demo_data"),
            target_data=data.get("target_data"),
            output_dir=data.get("output_dir"),
        )

    def to_json(self, json_path: str) -> None:
        def _phrase_dict(p: GroundingPhrase) -> dict:
            return {"name": p.name, "phrase": p.phrase, "description": p.description}

        data = {
            "task_description": self.task_description,
            "demo_data": self.demo_data,
            "target_data": self.target_data,
            "output_dir": self.output_dir,
            "demo_object_phrase": _phrase_dict(self.demo_object_phrase),
            "target_object_phrase": _phrase_dict(self.target_object_phrase),
            "demo_phrases": [_phrase_dict(p) for p in self.demo_phrases],
            "target_phrases": [_phrase_dict(p) for p in self.target_phrases],
        }
        data = {k: v for k, v in data.items() if v is not None}
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)


def create_simple_config(
    demo_object_phrase: str,
    target_object_phrase: str,
    demo_phrases: List[str],
    target_phrases: List[str],
    task_description: Optional[str] = None,
) -> GroundingConfig:
    """Quick helper to build a config from plain string lists."""
    return GroundingConfig(
        demo_object_phrase=GroundingPhrase(name="demo_object", phrase=demo_object_phrase),
        target_object_phrase=GroundingPhrase(name="target_object", phrase=target_object_phrase),
        demo_phrases=[
            GroundingPhrase(name=f"demo_part_{i}", phrase=p)
            for i, p in enumerate(demo_phrases)
        ],
        target_phrases=[
            GroundingPhrase(name=f"target_part_{i}", phrase=p)
            for i, p in enumerate(target_phrases)
        ],
        task_description=task_description,
    )


# ---------------------------------------------------------------------------
# Grounding result container
# ---------------------------------------------------------------------------

class GroundingResult:
    """Container for Rex-Omni grounding results with helper methods."""

    def __init__(
        self,
        image: Image.Image,
        predictions: Dict[str, List[Dict[str, Any]]],
        phrases: List[str],
    ):
        self.image = image
        self.predictions = predictions  # {category: [{"type":"box","coords":[x0,y0,x1,y1]}, ...]}
        self.phrases = phrases
        self.image_size = image.size  # (width, height)

    def get_boxes_for_phrase(self, phrase: str) -> List[List[float]]:
        """Return all bounding boxes detected for *phrase*."""
        return [
            det["coords"]
            for det in self.predictions.get(phrase, [])
            if det.get("type") == "box"
        ]

    def get_detections_for_phrase(self, phrase: str) -> List[Dict[str, Any]]:
        """Return the raw detection dicts for *phrase* (with metadata such as
        `source_beam` from diverse beam search). Each dict has at minimum a
        ``coords`` key. Use this instead of ``get_boxes_for_phrase`` when the
        caller needs to know which decoder beam produced each box.
        """
        return [
            det
            for det in self.predictions.get(phrase, [])
            if det.get("type") == "box"
        ]

    def get_best_box(self, phrase: str) -> Optional[List[float]]:
        """Return the first (highest-confidence) box for *phrase*, or None."""
        boxes = self.get_boxes_for_phrase(phrase)
        return boxes[0] if boxes else None

    def get_all_boxes(self) -> Dict[str, List[List[float]]]:
        return {p: self.get_boxes_for_phrase(p) for p in self.phrases}

    def has_detections(self, phrase: str) -> bool:
        return len(self.get_boxes_for_phrase(phrase)) > 0


# ---------------------------------------------------------------------------
# Rex-Omni semantic grounder
# ---------------------------------------------------------------------------

class SemanticGrounder:
    """Wraps Rex-Omni for text-based grounding (detection task)."""

    def __init__(
        self,
        model_path: str = "IDEA-Research/Rex-Omni",
        backend: str = "transformers",
        attn_implementation: str = "sdpa",
        # max_pixels: int = 1280 * 28 * 28,
        **wrapper_kwargs,
    ):
        """Extra kwargs (e.g. num_beams, num_beam_groups, diversity_penalty,
        num_return_sequences for diverse beam search) are forwarded to
        RexOmniWrapper."""
        from rex_omni.wrapper import RexOmniWrapper

        print(f"[SemanticGrounder] Loading Rex-Omni ({backend}) from {model_path} ...")
        self.wrapper = RexOmniWrapper(
            model_path=model_path,
            backend=backend,
            attn_implementation=attn_implementation,
            # max_pixels=max_pixels,
            **wrapper_kwargs,
        )
        print("[SemanticGrounder] Ready.")

    @staticmethod
    def _resize_image(image: Image.Image, max_side: int,
                       min_side: int = 64) -> Image.Image:
        """Resize so the longer side is *max_side* and the shorter side is
        at least *min_side*, preserving aspect ratio.

        Lower bound exists because Rex-Omni's backbone (Qwen2.5-VL) uses an
        image patch factor of 28 — both dimensions must exceed that or the
        preprocessor crashes. Tight crops of small distant objects (e.g.
        29x24 → padded to 36x27) routinely violate this. Upscaling the crop
        is safe: the model never sees sub-pixel detail anyway, and the
        returned box coords scale back correctly via the caller's sx, sy.
        """
        w, h = image.size
        scale = 1.0
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
        # After the max-side scale, the short side may be below min_side; bump
        # it up by the larger of the two required scales.
        short_after = min(w, h) * scale
        if short_after < min_side:
            scale = scale * (min_side / short_after)
        if abs(scale - 1.0) < 1e-9:
            return image
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return image.resize((new_w, new_h), Image.BILINEAR)

    def ground_phrases(
        self,
        image: Image.Image,
        phrases: List[str],
        max_side: int = 1024,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Detect regions for each phrase in *image*.

        The image is resized so its longer side is *max_side* before
        grounding, then the returned box coordinates are scaled back to the
        original resolution.

        Returns Rex-Omni extracted_predictions dict:
            {phrase: [{"type": "box", "coords": [x0,y0,x1,y1]}, ...]}
        """
        orig_w, orig_h = image.size
        resized = self._resize_image(image, max_side)
        res_w, res_h = resized.size
        sx, sy = orig_w / res_w, orig_h / res_h

        results = self.wrapper.inference(
            images=resized,
            task="detection",
            categories=phrases,
        )
        result = results[0]
        if not result["success"]:
            print(f"[SemanticGrounder] WARNING: grounding failed for {phrases}")
            return {}

        # Scale boxes back to original resolution
        preds = result["extracted_predictions"]
        for phrase, dets in preds.items():
            for det in dets:
                if det.get("type") == "box":
                    x0, y0, x1, y1 = det["coords"]
                    det["coords"] = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
        return preds

    def ground_image(
        self,
        image: Image.Image,
        phrase_configs: List[GroundingPhrase],
        label: str = "",
    ) -> GroundingResult:
        """Ground a list of GroundingPhrase objects and return a GroundingResult."""
        phrase_strings = [p.phrase for p in phrase_configs]
        predictions = self.ground_phrases(image, phrase_strings)

        if label:
            print(f"  [{label}] grounded {len(predictions)} phrases:")
            for phrase in phrase_strings:
                n = len(predictions.get(phrase, []))
                print(f"    - '{phrase}': {n} detection(s)")

        return GroundingResult(image=image, predictions=predictions, phrases=phrase_strings)
