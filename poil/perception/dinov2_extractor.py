"""
DINOv2 feature extraction for cropped bounding-box regions.

Loads a standalone DINOv2 model via torch.hub and provides helpers
to extract both CLS-token (global) and patch-token (dense) features.

Default crop size is 840×840 (→ 60×60 = 3600 patches with patch_size 14)
for high-resolution dense correspondence.  Crops include configurable
padding around the bounding box for spatial context.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class DINOv2Features:
    """Container for features extracted from a single image region."""
    cls_token: torch.Tensor        # (1, D)  — global region descriptor
    patch_tokens: torch.Tensor     # (N, D)  — dense patch descriptors (foreground only when masked)
    patch_grid_shape: Tuple[int, int]  # (H_patches, W_patches)
    image_size: Tuple[int, int]    # original image (W, H)
    bbox: List[float]              # [x0, y0, x1, y1] used for cropping (padded)
    fg_mask: Optional[np.ndarray] = None   # (H_patches, W_patches) bool — foreground patch mask
    masked_global: Optional[torch.Tensor] = None  # (1, D) — mean of foreground patch tokens

    @property
    def feature_dim(self) -> int:
        return self.cls_token.shape[-1]


# ImageNet normalization (used by DINOv2)
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DINOv2Extractor:
    """
    Extract DINOv2 features from image crops.

    Parameters
    ----------
    model_name : str
        One of dinov2_vits14, dinov2_vitb14, dinov2_vitl14, dinov2_vitg14.
    device : str or None
        Torch device. Auto-detected if None.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitl14",
        device: Optional[str] = None,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[DINOv2] Loading {model_name} on {self.device} ...")
        self.model = torch.hub.load(
            "facebookresearch/dinov2", model_name, pretrained=True
        )
        self.model.to(self.device).eval()
        self.patch_size: int = self.model.patch_embed.patch_size[0]  # 14
        print(f"[DINOv2] Ready  (patch_size={self.patch_size}).")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_region_features(
        self,
        image: Image.Image,
        bbox: List[float],
        resize_to: int = 840,
        pad_ratio: float = 0.1,
    ) -> DINOv2Features:
        """
        Crop *bbox* (with padding) from *image*, resize, and extract features.

        Parameters
        ----------
        image : PIL.Image
        bbox : [x0, y0, x1, y1]  in absolute pixel coords.
        resize_to : int
            Side length the crop is resized to.
            840 → 60×60 patch grid (3600 patches) for fine-grained matching.
            Must be divisible by patch_size (14).
        pad_ratio : float
            Fraction of bbox size to add as padding on each side (default 0.1).
        """
        resize_to = (resize_to // self.patch_size) * self.patch_size

        padded = self._pad_bbox(bbox, image.size, pad_ratio)
        px0, py0, px1, py1 = map(int, padded)
        crop = image.crop((px0, py0, px1, py1))
        crop_resized = crop.resize((resize_to, resize_to), Image.BILINEAR)

        tensor = self._preprocess(crop_resized).to(self.device)

        with torch.no_grad():
            out = self.model.forward_features(tensor)

        cls_token = out["x_norm_clstoken"]          # (1, D)
        patch_tokens = out["x_norm_patchtokens"][0]  # (N, D)

        side = resize_to // self.patch_size
        return DINOv2Features(
            cls_token=cls_token,
            patch_tokens=patch_tokens,
            patch_grid_shape=(side, side),
            image_size=image.size,
            bbox=list(map(float, padded)),
        )

    def extract_region_features_masked(
        self,
        image: Image.Image,
        bbox: List[float],
        mask: np.ndarray,
        resize_to: int = 840,
        pad_ratio: float = 0.1,
    ) -> DINOv2Features:
        """
        Crop *bbox* (with padding), extract features, keep only foreground patches.

        The full padded crop is fed to DINOv2 (preserving attention context),
        then the SAM2 mask is cropped/resized to match and used to:
          - filter ``patch_tokens`` to foreground-only
          - compute ``masked_global`` as the mean of foreground patch tokens

        Parameters
        ----------
        image : PIL.Image
        bbox : [x0, y0, x1, y1]
        mask : (H_img, W_img) bool — full-resolution SAM2 foreground mask.
        resize_to : int
            840 → 60×60 patch grid for fine-grained correspondence.
        pad_ratio : float
            Padding around bbox (default 0.1 = 10 % on each side).
        """
        resize_to = (resize_to // self.patch_size) * self.patch_size

        padded = self._pad_bbox(bbox, image.size, pad_ratio)
        px0, py0, px1, py1 = map(int, padded)
        crop = image.crop((px0, py0, px1, py1))
        crop_resized = crop.resize((resize_to, resize_to), Image.BILINEAR)

        # Crop and resize the mask with the *same* padded region
        mask_crop = mask[py0:py1, px0:px1]
        mask_resized = np.array(
            Image.fromarray(mask_crop.astype(np.uint8) * 255).resize(
                (resize_to, resize_to), Image.NEAREST
            )
        ) > 127  # back to bool

        tensor = self._preprocess(crop_resized).to(self.device)

        with torch.no_grad():
            out = self.model.forward_features(tensor)

        cls_token = out["x_norm_clstoken"]           # (1, D)
        all_patches = out["x_norm_patchtokens"][0]    # (N, D)

        side = resize_to // self.patch_size

        # Downsample mask to patch grid: a patch is foreground if >50% of its
        # pixels are foreground.
        fg_mask = self._downsample_mask_to_patches(mask_resized, side)

        # Select foreground patch tokens
        fg_flat = fg_mask.reshape(-1)  # (side*side,)
        fg_indices = np.where(fg_flat)[0]

        if len(fg_indices) > 0:
            fg_patches = all_patches[fg_indices]  # (K, D)
            masked_global = fg_patches.mean(dim=0, keepdim=True)  # (1, D)
        else:
            # Fallback: no foreground patches → use all patches
            fg_patches = all_patches
            masked_global = all_patches.mean(dim=0, keepdim=True)

        return DINOv2Features(
            cls_token=cls_token,
            patch_tokens=fg_patches,
            patch_grid_shape=(side, side),
            image_size=image.size,
            bbox=list(map(float, padded)),
            fg_mask=fg_mask,
            masked_global=masked_global,
        )

    def extract_multi_region_features(
        self,
        image: Image.Image,
        bboxes: List[List[float]],
        masks: Optional[List[np.ndarray]] = None,
        resize_to: int = 840,
        pad_ratio: float = 0.1,
    ) -> List[DINOv2Features]:
        """Extract features for every bbox, optionally with SAM2 masks."""
        if masks is not None:
            return [
                self.extract_region_features_masked(image, bb, m, resize_to, pad_ratio)
                for bb, m in zip(bboxes, masks)
            ]
        return [
            self.extract_region_features(image, bb, resize_to, pad_ratio)
            for bb in bboxes
        ]

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _pad_bbox(
        bbox: List[float],
        image_size: Tuple[int, int],
        pad_ratio: float,
    ) -> List[float]:
        """
        Expand *bbox* by *pad_ratio* on each side, clamped to image bounds.

        Parameters
        ----------
        bbox : [x0, y0, x1, y1]
        image_size : (W, H)
        pad_ratio : fraction of bbox size to add per side.
        """
        x0, y0, x1, y1 = bbox
        w, h = x1 - x0, y1 - y0
        px = w * pad_ratio
        py = h * pad_ratio
        img_w, img_h = image_size
        return [
            max(0, x0 - px),
            max(0, y0 - py),
            min(img_w, x1 + px),
            min(img_h, y1 + py),
        ]

    def _downsample_mask_to_patches(
        self, mask: np.ndarray, grid_side: int
    ) -> np.ndarray:
        """
        Downsample a (H, W) bool mask to (grid_side, grid_side) patch grid.

        A patch is marked foreground if >50 % of its pixels are foreground.
        """
        h, w = mask.shape
        ph = h // grid_side
        pw = w // grid_side
        patch_mask = np.zeros((grid_side, grid_side), dtype=bool)
        for i in range(grid_side):
            for j in range(grid_side):
                block = mask[i * ph : (i + 1) * ph, j * pw : (j + 1) * pw]
                patch_mask[i, j] = block.mean() > 0.5
        return patch_mask

    @staticmethod
    def _preprocess(image: Image.Image) -> torch.Tensor:
        """Convert PIL image to normalised float32 tensor (1,3,H,W)."""
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = (arr - _MEAN) / _STD
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()
