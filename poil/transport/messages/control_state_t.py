"""LCM type: control_state_t — request FSM state transition on the robot."""

from io import BytesIO
import struct


class control_state_t(object):

    __slots__ = [
        "timestamp_us",
        "command",  # string: "IDLE", "STOP", etc.
    ]

    def __init__(self):
        self.timestamp_us = 0
        self.command = ""

    def encode(self):
        buf = BytesIO()
        buf.write(control_state_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">q", self.timestamp_us))
        _cmd = self.command.encode("utf-8")
        buf.write(struct.pack(">I", len(_cmd)))
        buf.write(_cmd)

    @staticmethod
    def decode(data: bytes):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != control_state_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return control_state_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = control_state_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        _cmd_len = struct.unpack(">I", buf.read(4))[0]
        self.command = buf.read(_cmd_len).decode("utf-8")
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if control_state_t in parents:
            return 0
        tmphash = 0xA1B2C3D4E5F60789 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if control_state_t._packed_fingerprint is None:
            control_state_t._packed_fingerprint = struct.pack(
                ">Q", control_state_t._get_hash_recursive([])
            )
        return control_state_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", control_state_t._get_packed_fingerprint())[0]
