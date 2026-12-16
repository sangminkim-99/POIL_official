import numpy as np
import mujoco


def compute_intrinsics(model, width, height):
    """Compute camera intrinsic matrix K from MuJoCo fovy.

    Returns:
        K: Flattened 9-element intrinsic list [f_y, 0, cx, 0, f_y, cy, 0, 0, 1]
        f_y: Focal length in pixels
        cx: Principal point x
        cy: Principal point y
    """
    fovy = model.vis.global_.fovy
    f_y = 0.5 * height / np.tan(fovy * np.pi / 360.0)
    cx = width / 2.0
    cy = height / 2.0
    K = [f_y, 0, cx, 0, f_y, cy, 0, 0, 1]
    return K, f_y, cx, cy


def compute_extrinsics(model, data, cam_name):
    """Compute 4x4 extrinsic matrix (World -> OpenCV camera convention).

    MuJoCo convention: X-right, Y-up, Z-back
    OpenCV convention: X-right, Y-down, Z-forward
    Conversion: [[1, 0, 0], [0, -1, 0], [0, 0, -1]]

    Args:
        model: MuJoCo model
        data: MuJoCo data (after mj_forward)
        cam_name: Name of the camera in the MJCF model

    Returns:
        4x4 numpy array representing the world-to-camera extrinsic matrix
    """
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    R_mj = data.cam_xmat[cam_id].reshape(3, 3)
    pos_mj = data.cam_xpos[cam_id]

    R_world_to_mj = R_mj.T
    R_mj_to_cv = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    R_ext = R_mj_to_cv @ R_world_to_mj
    t_ext = -R_ext @ pos_mj

    extrinsic_mat = np.eye(4)
    extrinsic_mat[:3, :3] = R_ext
    extrinsic_mat[:3, 3] = t_ext
    return extrinsic_mat
