"""LCM type for multiple grasp candidates (sorted by score, descending)."""

from io import BytesIO
import struct


class grasp_candidates_t(object):

    __slots__ = [
        "timestamp_us",
        "n_grasps",
        "positions",
        "rotations",
        "widths",
        "scores",
    ]

    def __init__(self):
        self.timestamp_us = 0
        self.n_grasps = 0
        self.positions = []    # n_grasps x 3  (meters, world frame)
        self.rotations = []    # n_grasps x 9  (row-major 3x3)
        self.widths = []       # n_grasps       (meters)
        self.scores = []       # n_grasps       (confidence)

    def encode(self):
        buf = BytesIO()
        buf.write(grasp_candidates_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">q", self.timestamp_us))
        buf.write(struct.pack(">i", self.n_grasps))
        for i in range(self.n_grasps):
            buf.write(struct.pack(">3d", *self.positions[i]))
        for i in range(self.n_grasps):
            buf.write(struct.pack(">9d", *self.rotations[i]))
        for i in range(self.n_grasps):
            buf.write(struct.pack(">d", self.widths[i]))
        for i in range(self.n_grasps):
            buf.write(struct.pack(">d", self.scores[i]))

    @staticmethod
    def decode(data: bytes):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != grasp_candidates_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return grasp_candidates_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = grasp_candidates_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        self.n_grasps = struct.unpack(">i", buf.read(4))[0]
        self.positions = [
            list(struct.unpack(">3d", buf.read(24)))
            for _ in range(self.n_grasps)
        ]
        self.rotations = [
            list(struct.unpack(">9d", buf.read(72)))
            for _ in range(self.n_grasps)
        ]
        self.widths = [
            struct.unpack(">d", buf.read(8))[0]
            for _ in range(self.n_grasps)
        ]
        self.scores = [
            struct.unpack(">d", buf.read(8))[0]
            for _ in range(self.n_grasps)
        ]
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if grasp_candidates_t in parents:
            return 0
        tmphash = 0xB4C8D1E5F7A20396 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if grasp_candidates_t._packed_fingerprint is None:
            grasp_candidates_t._packed_fingerprint = struct.pack(
                ">Q", grasp_candidates_t._get_hash_recursive([])
            )
        return grasp_candidates_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", grasp_candidates_t._get_packed_fingerprint())[0]
