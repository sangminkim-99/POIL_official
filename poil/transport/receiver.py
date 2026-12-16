"""Subscribe to RGBD channels and buffer frames for MVTracker.

Supports both LCM (multicast) and ZMQ (TCP unicast) transports.
"""

import threading
import time
import zlib
from collections import deque
from typing import Optional

import cv2
import numpy as np

from poil.transport.config import SystemConfig
from poil.transport.transport import create_transport
from poil.transport.messages import camera_info_t, rgbd_frame_t


class RealWorldReceiver:
    """Subscribes to RGBD channels and maintains per-camera sliding-window buffers.

    Provides get_tracking_data() returning arrays shaped for MVTrackerOnline.
    """

    def __init__(self, config: SystemConfig, transport=None):
        self.config = config
        self.num_cameras = len(config.cameras)
        self.window_len = config.window_len
        self.stride = config.stride

        self.rgb_images: list[deque] = [
            deque(maxlen=self.window_len) for _ in range(self.num_cameras)
        ]
        self.depth_images: list[deque] = [
            deque(maxlen=self.window_len) for _ in range(self.num_cameras)
        ]

        self._staged_rgb: list[list] = [[] for _ in range(self.num_cameras)]
        self._staged_depth: list[list] = [[] for _ in range(self.num_cameras)]
        self.latest_rgb: list[Optional[np.ndarray]] = [None] * self.num_cameras
        self.latest_depth: list[Optional[np.ndarray]] = [None] * self.num_cameras

        # Per-camera frame stashed while the robot is still static (pre-grasp),
        # used to prime the tracker's first window (see mark_warmup_frame /
        # seed_warmup_window).
        self._warmup_rgb: Optional[list] = None
        self._warmup_depth: Optional[list] = None
        # Fold the frames since the warm-up mark into the first window.  False
        # restores the old prime — window_len copies of one static frame — which
        # is only useful for measuring what that cost.
        self.warmup_include_motion = True

        self.intrinsics: list[Optional[np.ndarray]] = [None] * self.num_cameras
        self.extrinsics: list[np.ndarray] = [
            cam.extrinsic.copy() for cam in config.cameras
        ]

        self._num_new_img = 0
        self._flush_count = 0
        self._lock = threading.Lock()
        self._shared_transport = transport is not None
        self._transport = transport if transport is not None else create_transport(config, role="desktop")
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Message callbacks
    # ------------------------------------------------------------------

    def _on_rgbd_frame(self, channel: str, data: bytes) -> None:
        msg = rgbd_frame_t.decode(data)
        cam_id = msg.camera_id

        if cam_id < 0 or cam_id >= self.num_cameras:
            return

        rgb_arr = np.frombuffer(bytes(msg.rgb_data), dtype=np.uint8)
        rgb_bgr = cv2.imdecode(rgb_arr, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

        target_h, target_w = self.config.height, self.config.width
        if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
            rgb = cv2.resize(rgb, (target_w, target_h)).astype(np.float32)

        depth_raw = zlib.decompress(bytes(msg.depth_data))
        depth = np.frombuffer(depth_raw, dtype=np.float32).reshape(
            msg.depth_height, msg.depth_width
        )

        if depth.shape[0] != target_h or depth.shape[1] != target_w:
            depth = cv2.resize(depth, (target_w, target_h))

        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth[depth < 0] = 0.0
        depth[depth > self.config.depth_max_m] = 0.0
        depth = depth * self.config.cameras[cam_id].depth_scale_correction
        depth = depth * self.config.scale_factor

        with self._lock:
            self.latest_rgb[cam_id] = rgb
            self.latest_depth[cam_id] = depth
            self._staged_rgb[cam_id].append(rgb)
            self._staged_depth[cam_id].append(depth)
            # Cap staged buffers to prevent unbounded growth when flush is infrequent
            max_staged = self.window_len * 2
            if len(self._staged_rgb[cam_id]) > max_staged:
                self._staged_rgb[cam_id] = self._staged_rgb[cam_id][-max_staged:]
                self._staged_depth[cam_id] = self._staged_depth[cam_id][-max_staged:]

    def _on_camera_info(self, channel: str, data: bytes) -> None:
        msg = camera_info_t.decode(data)
        cam_id = msg.camera_id

        if cam_id < 0 or cam_id >= self.num_cameras:
            return

        K = np.array(msg.intrinsic, dtype=np.float64).reshape(3, 3)
        E = np.array(msg.extrinsic, dtype=np.float64).reshape(4, 4)

        with self._lock:
            self.intrinsics[cam_id] = K
            self.extrinsics[cam_id] = E

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _handler_loop(self) -> None:
        while self._running:
            self._transport.handle_timeout(100)

    def start(self) -> None:
        for i in range(self.num_cameras):
            rgbd_channel = self.config.cameras[i].channel
            info_channel = f"CAMERA_{i}_INFO"
            self._transport.subscribe(rgbd_channel, self._on_rgbd_frame)
            self._transport.subscribe(info_channel, self._on_camera_info)

        self._running = True
        # Skip handler thread if transport is shared (caller manages the loop)
        if not self._shared_transport:
            self._thread = threading.Thread(target=self._handler_loop, daemon=True)
            self._thread.start()
        print(f"[Receiver] Listening on {self.num_cameras} camera channels "
              f"(transport: {self.config.transport})")

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._shared_transport:
            self._transport.close()

    def has_camera_info(self) -> bool:
        """True once intrinsics have been received for all cameras."""
        with self._lock:
            return all(k is not None for k in self.intrinsics)

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def flush_staged_frames(self) -> int:
        with self._lock:
            min_staged = min(len(self._staged_rgb[i]) for i in range(self.num_cameras))
            if min_staged == 0:
                return 0

            n_pick = min(self.stride, min_staged)
            if n_pick >= min_staged:
                # Fewer staged than requested — take them all, in order.
                indices = np.arange(min_staged)
            else:
                # Uniform subsample that STAYS uniform across flush boundaries.
                # linspace(0, N-1, k) makes each flush's k frames uniform but puts
                # both endpoints (0 and N-1) in every flush, so concatenating two
                # flushes leaves the junction (prev newest -> this oldest) tighter
                # than the intra spacing. Instead place k+1 points from -1 to N-1
                # and drop the first: the dropped "-1" IS the previous flush's
                # newest frame (staging is cleared each flush), so the gap from it
                # to this flush's first pick equals the intra spacing -> the full
                # window is time-uniform. Endpoint N-1 (newest) is always kept.
                raw = np.linspace(-1, min_staged - 1, n_pick + 1)[1:]
                indices = np.unique(
                    np.clip(np.round(raw), 0, min_staged - 1).astype(int)
                )  # sorted ascending (chronological); may shrink if rounds collide

            for cam_id in range(self.num_cameras):
                for idx in indices:
                    self.rgb_images[cam_id].append(self._staged_rgb[cam_id][idx])
                    self.depth_images[cam_id].append(self._staged_depth[cam_id][idx])
                self._staged_rgb[cam_id].clear()
                self._staged_depth[cam_id].clear()

            self._num_new_img = len(indices)
            self._flush_count += 1
            return len(indices)

    def has_full_window(self) -> bool:
        if not all(
            len(self.rgb_images[i]) >= self.window_len
            for i in range(self.num_cameras)
        ):
            self.flush_staged_frames()
        return all(
            len(self.rgb_images[i]) >= self.window_len
            for i in range(self.num_cameras)
        )

    def mark_warmup_frame(self) -> bool:
        """Stash the current latest frame per camera as the tracker warm-up frame.

        Call while the robot is still static (e.g. right before executing the
        grasp) so the tracker's first inference starts from the same view the
        query points were placed on, before any robot motion or occlusion.

        Reads the STAGED buffer when the window is still empty, which at the
        moment this is called it always is: the window is only ever filled by
        `flush_staged_frames`, and that runs from `track_step` — which does not
        happen until after the grasp.  Reading the window alone meant this
        returned False every time on the real system, `seed_warmup_window` then
        returned False too, and the tracker primed on a live post-grasp flush:
        exactly what the warm-up frame exists to avoid.  Silently, because no
        caller checks the return value.

        Returns False only if neither buffer has a frame on some camera.
        """
        with self._lock:
            src_rgb, src_depth, where = None, None, None
            if all(len(self.rgb_images[i]) > 0 for i in range(self.num_cameras)):
                src_rgb, src_depth, where = self.rgb_images, self.depth_images, "window"
            elif all(len(self._staged_rgb[i]) > 0 for i in range(self.num_cameras)):
                src_rgb, src_depth, where = self._staged_rgb, self._staged_depth, "staged"
            if src_rgb is None:
                print("[Receiver] mark_warmup_frame: no frame on some camera yet "
                      "— the tracker will prime on a live flush instead")
                return False
            self._warmup_rgb = [src_rgb[i][-1].copy() for i in range(self.num_cameras)]
            self._warmup_depth = [src_depth[i][-1].copy() for i in range(self.num_cameras)]
        print(f"[Receiver] warm-up frame marked (from the {where} buffer)")
        return True

    def seed_warmup_window(self) -> bool:
        """Prime the tracking window: the warm-up frame, then the motion since.

        The window is ``[warm-up] + [staged frames, uniformly subsampled]``,
        padded after the warm-up frame when there is not enough staged history.

        The warm-up frame has to be first: the query points were placed on it,
        so it is the only frame where t=0 is exactly right.  But it must not be
        the ONLY thing in the window, which is what this used to do — twelve
        copies of one static frame.  The grasp happens between that frame and
        the first inference, and closing the fingers MOVES the object; a window
        with no motion in it leaves the tracker to explain that whole
        displacement in one step, from nothing.  Folding in the staged frames
        gives it the motion to follow.

        Padding goes after the warm-up frame rather than at the end, so a short
        history reads as "static for a while, then moved" — which is what
        happened — instead of "moved, then froze".

        The staged buffer is consumed here, or the next flush would replay
        frames the window already holds.

        No-op returning False if :meth:`mark_warmup_frame` was never called.
        """
        with self._lock:
            if self._warmup_rgb is None:
                return False
            n_staged = min(len(self._staged_rgb[i])
                           for i in range(self.num_cameras))
            n_motion = (min(self.window_len - 1, n_staged)
                        if self.warmup_include_motion else 0)
            idx = (np.unique(np.round(np.linspace(
                       0, n_staged - 1, n_motion)).astype(int))
                   if n_motion > 0 else np.zeros(0, dtype=int))
            n_pad = self.window_len - 1 - len(idx)
            for i in range(self.num_cameras):
                self.rgb_images[i].clear()
                self.depth_images[i].clear()
                for _ in range(1 + n_pad):
                    self.rgb_images[i].append(self._warmup_rgb[i])
                    self.depth_images[i].append(self._warmup_depth[i])
                for j in idx:
                    self.rgb_images[i].append(self._staged_rgb[i][j])
                    self.depth_images[i].append(self._staged_depth[i][j])
                self._staged_rgb[i] = []
                self._staged_depth[i] = []
            self._num_new_img = self.window_len
        print(f"[Receiver] warm-up window: 1 static frame + {n_pad} pad + "
              f"{len(idx)} frames of the motion since (of {n_staged} staged)")
        return True

    @property
    def num_new_img(self) -> int:
        with self._lock:
            return self._num_new_img

    def get_tracking_data(self) -> dict:
        with self._lock:
            V = self.num_cameras
            K = self.window_len

            rgbs = np.array(
                [list(self.rgb_images[i]) for i in range(V)], dtype=np.float32
            )

            depths = np.array(
                [list(self.depth_images[i]) for i in range(V)], dtype=np.float32
            )[:, :, :, :, None]

            intrs = np.stack(
                [
                    np.broadcast_to(
                        self.intrinsics[i][None], (K, 3, 3)
                    ).copy()
                    for i in range(V)
                ]
            ).astype(np.float32)

            extrs_list = []
            for i in range(V):
                e = self.extrinsics[i].copy()
                e[:3, 3] *= self.config.scale_factor
                extrs_list.append(
                    np.broadcast_to(e[None], (K, 4, 4)).copy()
                )
            extrs = np.stack(extrs_list).astype(np.float32)

            num_new = self._num_new_img

        return {
            "rgbs": rgbs,
            "depths": depths,
            "intrs": intrs,
            "extrs": extrs,
            "num_new_img": num_new,
        }

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        return False
