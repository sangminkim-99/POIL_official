"""LCM type: grasp_done_t — robot reports grasp execution complete."""

from io import BytesIO
import struct


class grasp_done_t(object):

    __slots__ = [
        "timestamp_us",
        "success",
    ]

    def __init__(self):
        self.timestamp_us = 0
        self.success = False

    def encode(self):
        buf = BytesIO()
        buf.write(grasp_done_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">q", self.timestamp_us))
        buf.write(struct.pack(">b", int(self.success)))

    @staticmethod
    def decode(data: bytes):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != grasp_done_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return grasp_done_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = grasp_done_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        self.success = bool(struct.unpack(">b", buf.read(1))[0])
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if grasp_done_t in parents:
            return 0
        tmphash = 0xD3E7F1A2B5C84069 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if grasp_done_t._packed_fingerprint is None:
            grasp_done_t._packed_fingerprint = struct.pack(
                ">Q", grasp_done_t._get_hash_recursive([])
            )
        return grasp_done_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", grasp_done_t._get_packed_fingerprint())[0]
