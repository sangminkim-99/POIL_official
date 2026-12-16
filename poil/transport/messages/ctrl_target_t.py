"""LCM type definition for run_controller → run_env ctrl targets.

Carries the full actuator ctrl vector. Both processes load the same
scene XML so actuator indices align — the env just writes the payload
straight into `data.ctrl[:n_ctrl]` without needing to know the robot
topology.

Structure matches the hand-written format of joint_state_t /
gripper_command_t in this directory (keeps the decode path uniform).
"""

from io import BytesIO
import struct


class ctrl_target_t(object):

    __slots__ = [
        "timestamp_us",
        "n_ctrl",
        "ctrl",
    ]

    __typenames__ = [
        "int64_t",
        "int32_t",
        "double",
    ]

    __dimensions__ = [None, None, ["n_ctrl"]]

    def __init__(self):
        self.timestamp_us = 0
        self.n_ctrl = 0
        self.ctrl = []

    def encode(self):
        buf = BytesIO()
        buf.write(ctrl_target_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">qi", self.timestamp_us, self.n_ctrl))
        buf.write(struct.pack(">%dd" % self.n_ctrl, *self.ctrl[:self.n_ctrl]))

    @staticmethod
    def decode(data: bytes):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != ctrl_target_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return ctrl_target_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = ctrl_target_t()
        self.timestamp_us, self.n_ctrl = struct.unpack(">qi", buf.read(12))
        self.ctrl = list(struct.unpack(">%dd" % self.n_ctrl, buf.read(8 * self.n_ctrl)))
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if ctrl_target_t in parents:
            return 0
        tmphash = 0xC7F1A39D4E8B06F2 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if ctrl_target_t._packed_fingerprint is None:
            ctrl_target_t._packed_fingerprint = struct.pack(
                ">Q", ctrl_target_t._get_hash_recursive([])
            )
        return ctrl_target_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", ctrl_target_t._get_packed_fingerprint())[0]
