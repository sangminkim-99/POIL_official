"""
SAM2 segmentation for refining Rex-Omni bounding boxes into precise masks.

Uses box prompts from the grounding step to produce per-region binary masks,
ensuring DINOv2 features are extracted only from foreground pixels.

Loads SAM2 from local checkpoints via ``build_sam2`` + ``SAM2ImagePredictor``.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# Checkpoint dir lives under checkpoints/sam2/
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_CKPT_DIR = _PROJECT_ROOT / "checkpoints" / "sam2"

# model_name → (config_file, checkpoint_filename)
# config_file paths must include the "configs/" prefix to match the layout
# inside the installed sam2 package (pkg://sam2/configs/sam2.1/…).
_MODEL_REGISTRY = {
    "sam2.1_hiera_tiny":      ("configs/sam2.1/sam2.1_hiera_t.yaml",  "sam2.1_hiera_tiny.pt"),
    "sam2.1_hiera_small":     ("configs/sam2.1/sam2.1_hiera_s.yaml",  "sam2.1_hiera_small.pt"),
    "sam2.1_hiera_base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "sam2.1_hiera_large":     ("configs/sam2.1/sam2.1_hiera_l.yaml",  "sam2.1_hiera_large.pt"),
}


class SAM2Segmentor:
    """
    Wraps SAM2 for box-prompted image segmentation.

    Parameters
    ----------
    model_name : str
        One of the keys in ``_MODEL_REGISTRY``.
    device : str or None
        Torch device. Auto-detected if None.
    """

    def __init__(
        self,
        model_name: str = "sam2.1_hiera_small",
        device: Optional[str] = None,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if model_name not in _MODEL_REGISTRY:
            raise ValueError(
                f"Unknown SAM2 model '{model_name}'. "
                f"Choose from: {list(_MODEL_REGISTRY.keys())}"
            )

        config_file, ckpt_filename = _MODEL_REGISTRY[model_name]
        ckpt_path = _CKPT_DIR / ckpt_filename

        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found at {ckpt_path}. "
                f"Download it to sam2/checkpoints/."
            )

        print(f"[SAM2] Loading {model_name} from {ckpt_path} ...")

        # Ensure Hydra knows about SAM2's config module.
        # SAM2's __init__.py registers it, but only if Hydra hasn't been
        # initialized yet (e.g. by transformers/Rex-Omni).  Re-register
        # the search path explicitly so configs are always found.
        self._ensure_hydra_config()

        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        sam2_model = build_sam2(
            config_file=config_file,
            ckpt_path=str(ckpt_path),
            device=self.device,
        )
        self.predictor = SAM2ImagePredictor(sam2_model)
        print("[SAM2] Ready.")

        self._current_image: Optional[np.ndarray] = None

    @staticmethod
    def _ensure_hydra_config() -> None:
        """Make sure Hydra can find SAM2's config YAML files."""
        from hydra.core.global_hydra import GlobalHydra

        gh = GlobalHydra.instance()
        if gh.is_initialized():
            # Hydra was already initialised (e.g. by another library).
            # Clear and re-initialise so the sam2 config module is included.
            gh.clear()

        from hydra import initialize_config_module
        initialize_config_module("sam2", version_base="1.2")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_image(self, image: Image.Image) -> None:
        """Load an image into the predictor (call once, then segment many boxes)."""
        img_np = np.asarray(image.convert("RGB"))
        self.predictor.set_image(img_np)
        self._current_image = img_np

    def segment_box(
        self,
        box: List[float],
    ) -> Tuple[np.ndarray, float]:
        """
        Segment the region specified by *box*.

        Parameters
        ----------
        box : [x0, y0, x1, y1]  absolute pixel coordinates.

        Returns
        -------
        mask : ndarray (H, W)  bool — foreground mask at full image resolution.
        score : float — SAM2 confidence score.
        """
        box_np = np.array(box, dtype=np.float32)
        masks, scores, _ = self.predictor.predict(
            box=box_np,
            multimask_output=False,
        )
        # masks: (1, H, W), scores: (1,)
        return masks[0], float(scores[0])

    def segment_boxes(
        self,
        boxes: List[List[float]],
    ) -> List[Tuple[np.ndarray, float]]:
        """Segment multiple boxes in the currently-set image."""
        return [self.segment_box(b) for b in boxes]

    def segment_grounding_result(
        self,
        image: Image.Image,
        grounding_predictions: Dict[str, list],
    ) -> Dict[str, List[Tuple[np.ndarray, float]]]:
        """
        Segment all grounded boxes for an image.

        Parameters
        ----------
        image : PIL Image (will call set_image internally).
        grounding_predictions : Rex-Omni extracted_predictions dict
            {phrase: [{"type": "box", "coords": [x0,y0,x1,y1]}, ...]}

        Returns
        -------
        {phrase: [(mask, score), ...]}   one mask per detection box.
        """
        self.set_image(image)

        results: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        for phrase, dets in grounding_predictions.items():
            phrase_results = []
            for det in dets:
                if det.get("type") != "box":
                    continue
                mask, score = self.segment_box(det["coords"])
                phrase_results.append((mask, score))
            results[phrase] = phrase_results
        return results
