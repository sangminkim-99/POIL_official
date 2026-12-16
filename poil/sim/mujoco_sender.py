"""Render MuJoCo cameras and publish RGBD + camera_info over LCM.

Drop-in replacement for ``realworld.sender.RealWorldSender``.
The receiver sees the same LCM messages regardless of source.
"""

import time
import zlib

import cv2
import mujoco
import numpy as np

from poil.transport.messages.camera_info_t import camera_info_t
from poil.transport.messages.rgbd_frame_t import rgbd_frame_t
from poil.sim.camera_utils import compute_extrinsics, compute_intrinsics


class MuJoCoSender:
    """Renders offscreen from MuJoCo cameras and publishes over LCM.

    Matches the message format of ``RealWorldSender`` exactly:
    - RGB: JPEG-compressed uint8
    - Depth: zlib-compressed float32 (meters)
    - Camera info: intrinsics (9-element) + extrinsics (16-element)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        transport,
        cam_names: list[str],
        width: int = 640,
        height: int = 480,
        jpeg_quality: int = 90,
    ):
        self.model = model
        self.data = data
        self._transport = transport
        self.cam_names = cam_names
        self.width = width
        self.height = height
        self.jpeg_quality = jpeg_quality

        # Create offscreen renderer
        self.renderer = mujoco.Renderer(model, height=height, width=width)

        # Pre-compute intrinsics (same for all cameras since fovy is global)
        K_flat, self._fy, self._cx, self._cy = compute_intrinsics(
            model, width, height
        )
        self._intrinsic_flat = K_flat  # 9-element list

    def render_and_publish(self) -> None:
        """Render all cameras and publish RGBD frames over LCM."""
        timestamp_us = int(time.time() * 1e6)

        for i, cam_name in enumerate(self.cam_names):
            # Render RGB
            self.renderer.update_scene(self.data, camera=cam_name)
            rgb = self.renderer.render().copy()  # (H, W, 3) uint8

            # Render depth
            self.renderer.enable_depth_rendering()
            depth = self.renderer.render().copy()  # (H, W) float32, meters
            self.renderer.disable_depth_rendering()

            # Zero out background (sky) pixels
            # MuJoCo returns max depth for background — threshold it
            depth_max = depth.max()
            if depth_max > 0:
                depth[depth >= depth_max - 0.01] = 0.0

            # Encode RGB as JPEG (same as sender.py)
            rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            _, rgb_buf = cv2.imencode(
                ".jpg", rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            )
            rgb_bytes = rgb_buf.tobytes()

            # Encode depth as zlib-compressed float32
            depth_bytes = zlib.compress(depth.astype(np.float32).tobytes())

            # Build message
            msg = rgbd_frame_t()
            msg.timestamp_us = timestamp_us
            msg.camera_id = i
            msg.camera_name = f"cam_{i}"
            msg.rgb_width = self.width
            msg.rgb_height = self.height
            msg.rgb_size = len(rgb_bytes)
            msg.rgb_data = rgb_bytes
            msg.depth_width = self.width
            msg.depth_height = self.height
            msg.depth_size = len(depth_bytes)
            msg.depth_data = depth_bytes

            channel = f"CAMERA_{i}_RGBD"
            self._transport.publish(channel, msg.encode())

    def publish_camera_info(self) -> None:
        """Publish camera_info_t for each camera (intrinsics + extrinsics).

        Extrinsics are computed from the current MuJoCo state via
        ``camera_utils.compute_extrinsics()`` (world-to-camera, OpenCV convention).
        """
        timestamp_us = int(time.time() * 1e6)

        for i, cam_name in enumerate(self.cam_names):
            extrinsic = compute_extrinsics(self.model, self.data, cam_name)

            msg = camera_info_t()
            msg.timestamp_us = timestamp_us
            msg.camera_id = i
            msg.camera_name = f"cam_{i}"
            msg.width = self.width
            msg.height = self.height
            msg.intrinsic = list(self._intrinsic_flat)
            msg.extrinsic = extrinsic.flatten().tolist()

            channel = f"CAMERA_{i}_INFO"
            self._transport.publish(channel, msg.encode())

    def get_extrinsics(self) -> list[np.ndarray]:
        """Return list of 4x4 extrinsic matrices for all cameras."""
        return [
            compute_extrinsics(self.model, self.data, cam_name)
            for cam_name in self.cam_names
        ]

    def get_intrinsic_matrix(self) -> np.ndarray:
        """Return 3x3 intrinsic matrix."""
        K = np.array(self._intrinsic_flat).reshape(3, 3)
        return K
