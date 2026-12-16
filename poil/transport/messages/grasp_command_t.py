"""LCM type: grasp_command_t — single selected grasp with pre-computed IK."""

from io import BytesIO
import struct


class grasp_command_t(object):

    __slots__ = [
        "timestamp_us",
        "position",
        "rotation",
        "width",
        "score",
        "n_arm_joints",
        "joint_angles_pregrasp",
        "joint_angles_grasp",
    ]

    def __init__(self):
        self.timestamp_us = 0
        self.position = [0.0] * 3      # grasp center in world frame (meters)
        self.rotation = [0.0] * 9      # 3x3 rotation matrix (row-major)
        self.width = 0.0               # gripper opening width (meters)
        self.score = 0.0               # grasp confidence score
        self.n_arm_joints = 6          # number of arm joints (6=Piper, 7=Panda)
        self.joint_angles_pregrasp = [0.0] * 6  # IK solution for pregrasp pose
        self.joint_angles_grasp = [0.0] * 6     # IK solution for grasp pose

    def encode(self):
        buf = BytesIO()
        buf.write(grasp_command_t._get_packed_fingerprint())
        self._encode_one(buf)
        return buf.getvalue()

    def _encode_one(self, buf):
        buf.write(struct.pack(">q", self.timestamp_us))
        buf.write(struct.pack(">3d", *self.position))
        buf.write(struct.pack(">9d", *self.rotation))
        buf.write(struct.pack(">d", self.width))
        buf.write(struct.pack(">d", self.score))
        n = self.n_arm_joints
        buf.write(struct.pack(">i", n))
        buf.write(struct.pack(f">{n}d", *self.joint_angles_pregrasp[:n]))
        buf.write(struct.pack(f">{n}d", *self.joint_angles_grasp[:n]))

    @staticmethod
    def decode(data: bytes):
        if hasattr(data, "read"):
            buf = data
        else:
            buf = BytesIO(data)
        if buf.read(8) != grasp_command_t._get_packed_fingerprint():
            raise ValueError("Decode error")
        return grasp_command_t._decode_one(buf)

    @staticmethod
    def _decode_one(buf):
        self = grasp_command_t()
        self.timestamp_us = struct.unpack(">q", buf.read(8))[0]
        self.position = list(struct.unpack(">3d", buf.read(24)))
        self.rotation = list(struct.unpack(">9d", buf.read(72)))
        self.width = struct.unpack(">d", buf.read(8))[0]
        self.score = struct.unpack(">d", buf.read(8))[0]
        n = struct.unpack(">i", buf.read(4))[0]
        self.n_arm_joints = n
        self.joint_angles_pregrasp = list(struct.unpack(f">{n}d", buf.read(n * 8)))
        self.joint_angles_grasp = list(struct.unpack(f">{n}d", buf.read(n * 8)))
        return self

    @staticmethod
    def _get_hash_recursive(parents):
        if grasp_command_t in parents:
            return 0
        tmphash = 0xB4C2D8E5F7A31962 & 0xFFFFFFFFFFFFFFFF
        tmphash = (((tmphash << 1) & 0xFFFFFFFFFFFFFFFF) + (tmphash >> 63)) & 0xFFFFFFFFFFFFFFFF
        return tmphash

    _packed_fingerprint = None

    @staticmethod
    def _get_packed_fingerprint():
        if grasp_command_t._packed_fingerprint is None:
            grasp_command_t._packed_fingerprint = struct.pack(
                ">Q", grasp_command_t._get_hash_recursive([])
            )
        return grasp_command_t._packed_fingerprint

    def get_hash(self):
        return struct.unpack(">Q", grasp_command_t._get_packed_fingerprint())[0]
