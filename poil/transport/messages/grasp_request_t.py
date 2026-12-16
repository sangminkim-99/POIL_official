"""LCM type for grasp detection requests.

Carries multi-view RGBD + object masks + camera parameters as a
compressed numpy payload.  The server unpacks this, builds a merged
point cloud, and runs AnyGrasp.

Payload (numpy npz) keys:
    num_views           : int
    rgb_{i}             : (H, W, 3) uint8       per view
    depth_{i}           : (H, W)    float32      per view, meters
    mask_{i}            : (H, W)    uint8        per view, object mask
    intrinsic_{i}       : (3, 3)    float64      per view
    extrinsic_{i}       : (4, 4)    float64      per view, world-to-camera
    config              : float64[3]  [max_gripper_width, gripper_height, top_down]
"""

from io import BytesIO
import struct


class grasp_request_t(object):

    __slots__ = [
        "timestamp_us",
        "payload_size",
        "payload_data",
    ]

    def __init__(self):
        self.timestamp_us = 0
        self.payload_size = 0
        self.payload_data = b""

    # ── convenience builders ─────────────────────────────────────────────

    @staticmethod
    def from_views(
        views,
        object_masks,
        max_gripper_width=0.08,
        gripper_height=0.03,
        top_down_grasp=False,
    ):
        """Build a request from multi-view data + masks.

        Parameters
        ----------
        views : list of CameraView  (from semantic_transfer_3d.pointcloud)
        object_masks : list of (H, W) bool/uint8 arrays
        """
        import time
        import numpy as np

        arrays = {
            "num_views": np.array(len(views), dtype=np.int32),
            "config": np.array(
                [max_gripper_width, gripper_height, float(top_down_grasp)],
                dtype=np.float64,
            ),
        }
        for i, (view, mask) in enumerate(zip(views, object_masks)):
            arrays[f"rgb_{i}"] = np.asarray(view.rgb).astype(np.uint8)
            arrays[f"depth_{i}"] = view.depth.astype(np.float32)
            arrays[f"mask_{i}"] = mask.astype(np.uint8)
            arrays[f"intrinsic_{i}"] = np.asarray(view.intrinsic, dtype=np.float64)
            arrays[f"extrinsic_{i}"] = np.asarray(view.extrinsic, dtype=np.float64)

        buf = BytesIO()
        np.savez_compressed(buf, **arrays)
        payload = buf.getvalue()

        msg = grasp_request_t()
        msg.timestamp_us = int(time.time() * 1e6)
        msg.payload_size = len(payload)
        msg.payload_data = payload
        return msg

    def unpack(self):
        """Unpack the numpy payload.

        Returns
        -------
        views : list of dicts  [{rgb, depth, mask, intrinsic, extrinsic}, ...]
        config : dict  {max_gripper_width, gripper_height, top_down_grasp}
        """
        import numpy as np

        data = np.load(BytesIO(self.payload_data), allow_pickle=False)
        num_views = int(data["num_views"])
        cfg = data["config"]
        config = {
            "max_gripper_width": float(cfg[0]),
            "gripper_height": float(cfg[1]),
            "top_down_grasp": bool(cfg[2]),
        }
        views = []
        for i in range(num_views):
            views.append({
                "rgb": data[f"rgb_{i}"],
                "depth": data[f"depth_{i}"],
                "mask": data[f"mask_{i}"],
                "intrinsic": data[f"intrinsic_{i}"],
                "extrinsic": data[f"extrinsic_{i}"],
            })
        return views, config

    # ── LCM encode / decode ──────────────────────────────────────────────

    def encode(self):
        buf = BytesIO()
        buf.write(grasp_request_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">q", self.timestamp_us))
        buf.write(struct.pack(">i", self.payload_size))
        buf.write(self.payload_data[:self.payload_size])

    @staticmethod
    def decode(data):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != grasp_request_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return grasp_request_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = grasp_request_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        self.payload_size = struct.unpack(">i", buf.read(4))[0]
        self.payload_data = buf.read(self.payload_size)
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if grasp_request_t in parents:
            return 0
        tmphash = 0xB4E7A1D3C5F20896 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if grasp_request_t._packed_fingerprint is None:
            grasp_request_t._packed_fingerprint = struct.pack(
                ">Q", grasp_request_t._get_hash_recursive([])
            )
        return grasp_request_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", grasp_request_t._get_packed_fingerprint())[0]
