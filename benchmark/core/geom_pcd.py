"""
Sample surface points directly from MuJoCo geom definitions.

Reads geom type/size/pos/quat from the model and samples exact surface points,
so they align perfectly with the physics geometry and keypoints.
"""

import numpy as np
import mujoco


def _rotmat_from_quat(q):
    """Quaternion (w,x,y,z) to 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


def _sample_box_surface(half_extents, n_points):
    """Sample points on box surface. half_extents = (hx, hy, hz)."""
    hx, hy, hz = half_extents
    # Area of each face pair
    areas = np.array([hy*hz, hx*hz, hx*hy]) * 4  # 2 faces each
    total = areas.sum()
    n_per_face = (areas / total * n_points).astype(int)
    n_per_face[-1] = n_points - n_per_face[:-1].sum()

    pts = []
    for axis in range(3):
        n = n_per_face[axis]
        if n <= 0:
            continue
        dims = [0, 1, 2]
        dims.remove(axis)
        d0, d1 = dims
        h = [hx, hy, hz]
        u = np.random.uniform(-h[d0], h[d0], n)
        v = np.random.uniform(-h[d1], h[d1], n)
        sign = np.random.choice([-1, 1], n)
        p = np.zeros((n, 3))
        p[:, d0] = u
        p[:, d1] = v
        p[:, axis] = sign * h[axis]
        pts.append(p)
    return np.vstack(pts)


def _sample_cylinder_surface(radius, half_height, n_points):
    """Sample points on cylinder surface (wall + caps)."""
    # Cylinder axis is Z in MuJoCo
    wall_area = 2 * np.pi * radius * 2 * half_height
    cap_area = 2 * np.pi * radius ** 2
    total = wall_area + cap_area
    n_wall = int(n_points * wall_area / total)
    n_cap = n_points - n_wall

    pts = []
    # Wall
    if n_wall > 0:
        theta = np.random.uniform(0, 2 * np.pi, n_wall)
        z = np.random.uniform(-half_height, half_height, n_wall)
        pts.append(np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1))
    # Caps
    if n_cap > 0:
        n_top = n_cap // 2
        n_bot = n_cap - n_top
        for n_c, sign in [(n_top, 1), (n_bot, -1)]:
            if n_c <= 0:
                continue
            r = radius * np.sqrt(np.random.uniform(0, 1, n_c))
            theta = np.random.uniform(0, 2 * np.pi, n_c)
            pts.append(np.stack([r * np.cos(theta), r * np.sin(theta),
                                 np.full(n_c, sign * half_height)], axis=1))
    return np.vstack(pts)


def _sample_capsule_surface(radius, half_length, n_points):
    """Sample points on capsule surface. Axis is Z in MuJoCo."""
    cyl_area = 2 * np.pi * radius * 2 * half_length
    cap_area = 4 * np.pi * radius ** 2  # full sphere
    total = cyl_area + cap_area
    n_cyl = int(n_points * cyl_area / total)
    n_sphere = n_points - n_cyl

    pts = []
    # Cylinder part
    if n_cyl > 0:
        theta = np.random.uniform(0, 2 * np.pi, n_cyl)
        z = np.random.uniform(-half_length, half_length, n_cyl)
        pts.append(np.stack([radius * np.cos(theta), radius * np.sin(theta), z], axis=1))
    # Hemisphere caps
    if n_sphere > 0:
        n_top = n_sphere // 2
        n_bot = n_sphere - n_top
        for n_c, sign in [(n_top, 1), (n_bot, -1)]:
            if n_c <= 0:
                continue
            # Uniform on hemisphere
            phi = np.arccos(np.random.uniform(0, 1, n_c))  # [0, pi/2]
            theta = np.random.uniform(0, 2 * np.pi, n_c)
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.sin(phi) * np.sin(theta)
            z = sign * (half_length + radius * np.cos(phi))
            pts.append(np.stack([x, y, z], axis=1))
    return np.vstack(pts)


def _sample_sphere_surface(radius, n_points):
    """Sample points on sphere surface."""
    phi = np.arccos(2 * np.random.uniform(0, 1, n_points) - 1)
    theta = np.random.uniform(0, 2 * np.pi, n_points)
    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)
    return np.stack([x, y, z], axis=1)


def sample_geom_surface(model, geom_id, n_points):
    """Sample surface points for a single geom in its local frame."""
    gtype = model.geom_type[geom_id]
    size = model.geom_size[geom_id]

    if gtype == mujoco.mjtGeom.mjGEOM_BOX:
        return _sample_box_surface(size, n_points)
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return _sample_cylinder_surface(size[0], size[1], n_points)
    elif gtype == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return _sample_capsule_surface(size[0], size[1], n_points)
    elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
        return _sample_sphere_surface(size[0], n_points)
    else:
        return np.zeros((0, 3))


def sample_body_pcd(model, data, body_name, n_points_per_geom=50,
                    geom_names=None, exclude_geom_names=None):
    """Sample surface points from geoms of a body, in world frame.

    Parameters
    ----------
    model : MjModel
    data : MjData (must have mj_forward called)
    body_name : str
    n_points_per_geom : int
        Points per geom. Total = n_geoms * n_points_per_geom.
    geom_names : list of str, optional
        If given, only sample from these geoms.
    exclude_geom_names : list of str, optional
        If given, skip these geoms.

    Returns
    -------
    points : ndarray (N, 3) in world frame
    """
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    all_pts = []

    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] != body_id:
            continue
        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue

        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if geom_names is not None and geom_name not in geom_names:
            continue
        if exclude_geom_names is not None and geom_name in exclude_geom_names:
            continue

        local_pts = sample_geom_surface(model, geom_id, n_points_per_geom)
        if len(local_pts) == 0:
            continue

        geom_pos = data.geom_xpos[geom_id]
        geom_mat = data.geom_xmat[geom_id].reshape(3, 3)
        world_pts = (geom_mat @ local_pts.T).T + geom_pos
        all_pts.append(world_pts)

    if len(all_pts) == 0:
        return np.zeros((0, 3))
    return np.vstack(all_pts)


def sample_scene_pcd(model, data, body_names, n_points_per_geom=50):
    """Sample point clouds for multiple bodies.

    Returns dict of {body_name: ndarray (N, 3)}.
    """
    result = {}
    for name in body_names:
        result[name] = sample_body_pcd(model, data, name, n_points_per_geom)
    return result
