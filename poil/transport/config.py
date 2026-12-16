"""Configuration dataclasses and YAML loader for the realworld pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import yaml


@dataclass
class CameraConfig:
    """Configuration for a single RealSense camera."""

    serial_number: str  # RealSense device serial (e.g. "123456789012")
    name: str  # Human-readable name (e.g. "cam_0")
    channel: str  # LCM channel name (e.g. "CAMERA_0_RGBD")
    extrinsic: np.ndarray  # (4, 4) world-to-camera, OpenCV convention
    width: int | None = None  # Per-camera override (None = use global)
    height: int | None = None
    depth_scale_correction: float = 1.0  # Multiplicative depth correction factor
    dist_coeffs: np.ndarray = None  # (5,) lens distortion coefficients for color stream
    depth_sensor_options: dict = None  # rs2 depth sensor options {option_name: value}


@dataclass
class SystemConfig:
    """Top-level configuration for the multi-camera system."""

    cameras: List[CameraConfig] = field(default_factory=list)

    # Transport: "lcm" (multicast) or "zmq" (TCP unicast)
    transport: str = "zmq"

    # LCM network (default: udpm multicast, ttl=0 = loopback only)
    # For cross-machine: "udpm://239.255.76.67:7667?ttl=1"
    lcm_url: str = ""

    # ZMQ named endpoints (only used when transport="zmq")
    # Each is "tcp://<ip>:<port>". Processes resolve their own PUB/SUB from role.
    zmq_desktop: Optional[str] = None
    zmq_sensor_pc: Optional[str] = None
    zmq_robot_controller: Optional[str] = None
    zmq_grasp_server: Optional[str] = None

    # Capture settings
    width: int = 640
    height: int = 480
    capture_fps: int = 15  # Camera hardware capture rate (must be supported: 6/15/30/60)
    send_fps: int = 10  # Network send rate (can be any value <= capture_fps)

    @property
    def fps(self) -> int:
        """Backward compat: returns capture_fps for camera initialization."""
        return self.capture_fps

    # Depth filtering
    depth_min_m: float = 0.1
    depth_max_m: float = 2.0
    enable_spatial_filter: bool = True
    enable_temporal_filter: bool = True
    depth_edge_threshold_m: float = 0.0  # Zero out flying pixels at depth edges (0 = disabled)

    # MVTracker conventions
    scale_factor: float = 6.0
    window_len: int = 12  # Sliding window size (K)
    stride: int = 6  # New frames per tracking step

    # Inference timing
    inference_interval: float = 1.0  # Seconds between MVTracker inference calls.
    # Incoming frames are buffered and uniformly subsampled to `stride` frames
    # per inference, so the effective temporal coverage per window is
    # window_len / stride * inference_interval seconds.

    # Encoding
    jpeg_quality: int = 90


def load_config(yaml_path: str) -> SystemConfig:
    """Load SystemConfig from a YAML file.

    Args:
        yaml_path: Path to camera_config.yaml.

    Returns:
        Populated SystemConfig instance.
    """
    with open(yaml_path, "r") as f:
        raw = yaml.safe_load(f)

    cameras = []
    for cam_raw in raw.get("cameras", []):
        extrinsic = np.array(cam_raw["extrinsic"], dtype=np.float64)
        dc = cam_raw.get("dist_coeffs")
        dist_coeffs = np.array(dc, dtype=np.float64) if dc is not None else np.zeros(5)
        cameras.append(
            CameraConfig(
                serial_number=cam_raw["serial_number"],
                name=cam_raw["name"],
                channel=cam_raw["channel"],
                extrinsic=extrinsic,
                width=cam_raw.get("width"),
                height=cam_raw.get("height"),
                depth_scale_correction=cam_raw.get("depth_scale_correction", 1.0),
                dist_coeffs=dist_coeffs,
                depth_sensor_options=cam_raw.get("depth_sensor_options"),
            )
        )

    return SystemConfig(
        cameras=cameras,
        transport=raw.get("transport", "zmq"),
        lcm_url=raw.get("lcm_url", ""),
        zmq_desktop=raw.get("zmq_desktop"),
        zmq_sensor_pc=raw.get("zmq_sensor_pc"),
        zmq_robot_controller=raw.get("zmq_robot_controller"),
        zmq_grasp_server=raw.get("zmq_grasp_server"),
        width=raw.get("width", 640),
        height=raw.get("height", 480),
        capture_fps=raw.get("capture_fps", raw.get("fps", 15)),
        send_fps=raw.get("send_fps", raw.get("fps", 10)),
        depth_min_m=raw.get("depth_min_m", 0.1),
        depth_max_m=raw.get("depth_max_m", 2.0),
        enable_spatial_filter=raw.get("enable_spatial_filter", True),
        enable_temporal_filter=raw.get("enable_temporal_filter", True),
        depth_edge_threshold_m=raw.get("depth_edge_threshold_m", 0.0),
        scale_factor=raw.get("scale_factor", 6.0),
        window_len=raw.get("window_len", 12),
        stride=raw.get("stride", 6),
        jpeg_quality=raw.get("jpeg_quality", 90),
        inference_interval=raw.get("inference_interval", 1.0),
    )
