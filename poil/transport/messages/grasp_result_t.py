"""LCM type for grasp detection results.

Carries all detected grasp poses as a compressed numpy payload.

Payload (numpy npz) keys:
    num_grasps    : int
    translations  : (N, 3)    float64   grasp centers in world frame
    rotations     : (N, 3, 3) float64   grasp rotation matrices
    widths        : (N,)      float64   gripper opening widths (meters)
    scores        : (N,)      float64   grasp confidence scores
"""

from io import BytesIO
import struct


class grasp_result_t(object):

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
    def from_grasps(gg):
        """Build a result from a GraspGroup.

        Parameters
        ----------
        gg : graspnetAPI.GraspGroup
        """
        import time
        import numpy as np

        num = len(gg)
        if num > 0:
            translations = gg.translations.astype(np.float64)
            rotations = gg.rotation_matrices.astype(np.float64)
            widths = gg.widths.astype(np.float64)
            scores = gg.scores.astype(np.float64)
        else:
            translations = np.zeros((0, 3), dtype=np.float64)
            rotations = np.zeros((0, 3, 3), dtype=np.float64)
            widths = np.zeros((0,), dtype=np.float64)
            scores = np.zeros((0,), dtype=np.float64)

        buf = BytesIO()
        np.savez_compressed(
            buf,
            num_grasps=np.array(num, dtype=np.int32),
            translations=translations,
            rotations=rotations,
            widths=widths,
            scores=scores,
        )
        payload = buf.getvalue()

        msg = grasp_result_t()
        msg.timestamp_us = int(time.time() * 1e6)
        msg.payload_size = len(payload)
        msg.payload_data = payload
        return msg

    def unpack(self):
        """Unpack the numpy payload.

        Returns
        -------
        dict with keys: num_grasps, translations, rotations, widths, scores
        """
        import numpy as np

        data = np.load(BytesIO(self.payload_data), allow_pickle=False)
        return {
            "num_grasps": int(data["num_grasps"]),
            "translations": data["translations"],
            "rotations": data["rotations"],
            "widths": data["widths"],
            "scores": data["scores"],
        }

    # ── LCM encode / decode ──────────────────────────────────────────────

    def encode(self):
        buf = BytesIO()
        buf.write(grasp_result_t._get_packed_fingerprint())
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
        if buf.read(8) != grasp_result_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return grasp_result_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = grasp_result_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        self.payload_size = struct.unpack(">i", buf.read(4))[0]
        self.payload_data = buf.read(self.payload_size)
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if grasp_result_t in parents:
            return 0
        tmphash = 0xC8F2B6A4D1E30974 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if grasp_result_t._packed_fingerprint is None:
            grasp_result_t._packed_fingerprint = struct.pack(
                ">Q", grasp_result_t._get_hash_recursive([])
            )
        return grasp_result_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", grasp_result_t._get_packed_fingerprint())[0]
