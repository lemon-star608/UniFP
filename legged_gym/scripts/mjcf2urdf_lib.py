"""MJCF -> URDF conversion helpers, driven by a loaded `mujoco.MjModel`.

Why mujoco instead of hand-parsing XML: MuJoCo resolves default-class
inheritance, childclass propagation, commented-out geoms, and quat/euler into
absolute numeric fields on the model. Reading those fields is far more reliable
than re-implementing MJCF semantics by hand.

This module provides primitives to emit URDF <link>/<joint> elements from
selected bodies of an MjModel. The per-robot build scripts (build_airbot_urdf,
build_go2_base_urdf) decide which bodies to include and how to name/mount them.

Run with a python that has mujoco (e.g. UniLab's venv):
    /root/code/UniLab/.venv/bin/python legged_gym/scripts/build_airbot_urdf.py
"""
import os
import re
import xml.etree.ElementTree as ET
import numpy as np
import mujoco


def parse_mesh_files(mjcf_path):
    """Map mujoco mesh asset-name -> original mesh filename (basename, keeps the
    real extension, e.g. .obj/.STL). MuJoCo internalizes mesh data and does not
    retain the source filename, and asset-name often differs from the file stem
    (e.g. name='base_link_base_link' file='new_base_link.STL'), so we read the
    name->file map from the raw XML."""
    xml = open(mjcf_path).read()
    out = {}
    for mm in re.finditer(r'<mesh\b[^>]*>', xml):
        tag = mm.group(0)
        nm = re.search(r'name="([^"]+)"', tag)
        fl = re.search(r'file="([^"]+)"', tag)
        if not fl:
            continue
        fname = os.path.basename(fl.group(1))
        name = nm.group(1) if nm else os.path.splitext(fname)[0]
        out[name] = fname
    return out

GEOM_TYPE = {
    mujoco.mjtGeom.mjGEOM_SPHERE: "sphere",
    mujoco.mjtGeom.mjGEOM_CAPSULE: "capsule",
    mujoco.mjtGeom.mjGEOM_CYLINDER: "cylinder",
    mujoco.mjtGeom.mjGEOM_BOX: "box",
    mujoco.mjtGeom.mjGEOM_MESH: "mesh",
    mujoco.mjtGeom.mjGEOM_PLANE: "plane",
}


# ----------------------------- math helpers ------------------------------ #
def quat_wxyz_to_rpy(q):
    """MuJoCo quat (w,x,y,z) -> URDF rpy (extrinsic xyz roll,pitch,yaw)."""
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        return (0.0, 0.0, 0.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = np.clip(2 * (w * y - z * x), -1.0, 1.0)
    pitch = np.arcsin(sinp)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return (float(roll), float(pitch), float(yaw))


def quat_wxyz_to_mat(q):
    """MuJoCo quat (w,x,y,z) -> 3x3 rotation matrix."""
    w, x, y, z = q
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n == 0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def fmt(vals):
    return " ".join("{:.8g}".format(float(v)) for v in np.atleast_1d(vals))


def quat_conjugate(q):
    """Conjugate (inverse for unit quat) of wxyz quat."""
    w, x, y, z = q
    return np.array([w, -x, -y, -z], dtype=float)


def quat_mul(a, b):
    """Hamilton product of two wxyz quats (a then b applied as a*b)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=float)


def quat_rotate(q, v):
    """Rotate 3-vector v by wxyz quat q."""
    w, x, y, z = q
    u = np.array([x, y, z], dtype=float)
    v = np.array(v, dtype=float)
    return 2.0 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2.0 * w * np.cross(u, v)


def name_of(m, objtype, i):
    return mujoco.mj_name2id and mujoco.mj_id2name(m, objtype, i)


# ----------------------------- model accessors --------------------------- #
def body_name(m, i):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)


def geom_name(m, i):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)


def mesh_name(m, i):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, i)


def joint_for_body(m, bid):
    """Return joint id of the (single) joint attached to body bid, or None."""
    jadr = m.body_jntadr[bid]
    jnum = m.body_jntnum[bid]
    if jnum == 0:
        return None
    return int(jadr)  # we assume <=1 actuated joint per body for this robot


def geoms_of_body(m, bid):
    gadr = m.body_geomadr[bid]
    gnum = m.body_geomnum[bid]
    return list(range(gadr, gadr + gnum))


def actuator_forcerange_for_joint(m, jid):
    """Find an actuator transmitting to joint jid; return |forcerange| or None."""
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_trnid[a, 0] == jid:
            fr = m.actuator_forcerange[a]
            if fr[0] == 0 and fr[1] == 0:
                # fall back to joint actuatorfrcrange
                afr = m.jnt_actfrcrange[jid] if hasattr(m, "jnt_actfrcrange") else None
                if afr is not None and not (afr[0] == 0 and afr[1] == 0):
                    return float(max(abs(afr[0]), abs(afr[1])))
                return None
            return float(max(abs(fr[0]), abs(fr[1])))
    # no actuator: try jnt_actfrcrange
    if hasattr(m, "jnt_actfrcrange"):
        afr = m.jnt_actfrcrange[jid]
        if not (afr[0] == 0 and afr[1] == 0):
            return float(max(abs(afr[0]), abs(afr[1])))
    return None


def passive_dynamics_for_joint(m, jid):
    """Return MuJoCo passive dynamics for a hinge joint as URDF-compatible values."""
    dofadr = int(m.jnt_dofadr[jid])
    damping = float(m.dof_damping[dofadr])
    friction = float(m.dof_frictionloss[dofadr])
    return damping, friction


# ----------------------------- URDF emitters ----------------------------- #
def add_inertial(link_el, m, bid):
    mass = float(m.body_mass[bid])
    if mass <= 0:
        # massless intermediate link: give a tiny inertial so URDF is valid
        inr = ET.SubElement(link_el, "inertial")
        ET.SubElement(inr, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(inr, "mass", {"value": "1e-6"})
        ET.SubElement(inr, "inertia", {"ixx": "1e-9", "ixy": "0", "ixz": "0",
                                       "iyy": "1e-9", "iyz": "0", "izz": "1e-9"})
        return
    ipos = m.body_ipos[bid]
    iquat = m.body_iquat[bid]
    diag = m.body_inertia[bid]  # principal moments, in the ipos/iquat frame
    inr = ET.SubElement(link_el, "inertial")
    # Isaac Gym's URDF importer ignores <inertial><origin rpy=...> for inertia.
    # Bake MuJoCo's principal-axis inertia into the link/body frame and emit the
    # full tensor with rpy=0 so Isaac Gym and URDF/MJCF agree on dynamics.
    R = quat_wxyz_to_mat(iquat)
    inertia = R @ np.diag(diag) @ R.T
    ET.SubElement(inr, "origin", {"xyz": fmt(ipos), "rpy": "0 0 0"})
    ET.SubElement(inr, "mass", {"value": f"{mass:.8g}"})
    ET.SubElement(inr, "inertia", {"ixx": f"{inertia[0, 0]:.8g}",
                                   "ixy": f"{inertia[0, 1]:.8g}",
                                   "ixz": f"{inertia[0, 2]:.8g}",
                                   "iyy": f"{inertia[1, 1]:.8g}",
                                   "iyz": f"{inertia[1, 2]:.8g}",
                                   "izz": f"{inertia[2, 2]:.8g}"})


def add_geom(link_el, m, gid, mesh_path_fn, want_collision):
    """Emit a <visual> or <collision> for geom gid. want_collision selects which."""
    is_col = m.geom_contype[gid] != 0 or m.geom_conaffinity[gid] != 0
    if want_collision != is_col:
        return
    raw = m.geom_type[gid]
    sz = m.geom_size[gid]
    if raw == mujoco.mjtGeom.mjGEOM_PLANE:
        return
    tag = "collision" if want_collision else "visual"
    el = ET.SubElement(link_el, tag)
    pos = np.array(m.geom_pos[gid], dtype=float)
    quat = np.array(m.geom_quat[gid], dtype=float)
    if raw == mujoco.mjtGeom.mjGEOM_MESH:
        # MuJoCo recenters each loaded mesh to its inertial/geometric frame and
        # stores that compensation in mesh_pos/mesh_quat; it ALSO bakes the same
        # offset into geom_pos/geom_quat. URDF instead uses the mesh file's own
        # coordinates, so we must SUBTRACT the mesh compensation to recover the
        # geom's true offset relative to the body (== 0 when the MJCF geom had no
        # explicit pos/quat, which is the case for all arm/leg meshes here).
        did = m.geom_dataid[gid]
        mpos = np.array(m.mesh_pos[did], dtype=float)
        mquat = np.array(m.mesh_quat[did], dtype=float)
        # true = geom ∘ mesh_compensation^{-1}
        inv_mquat = quat_conjugate(mquat)
        quat = quat_mul(quat, inv_mquat)
        pos = pos - quat_rotate(quat, mpos)
        rpy = quat_wxyz_to_rpy(quat)
        ET.SubElement(el, "origin", {"xyz": fmt(pos), "rpy": fmt(rpy)})
        geo = ET.SubElement(el, "geometry")
        mn = mesh_name(m, did)
        ET.SubElement(geo, "mesh", {"filename": mesh_path_fn(mn)})
        return
    rpy = quat_wxyz_to_rpy(quat)
    ET.SubElement(el, "origin", {"xyz": fmt(pos), "rpy": fmt(rpy)})
    geo = ET.SubElement(el, "geometry")
    # Primitive shape: MuJoCo stores geoms without an explicit `type=` as the
    # default mjGEOM_SPHERE even when the MJCF used size-count to imply box/
    # cylinder. The size array still carries all values, so we resolve the
    # shape from the number of non-zero size entries (verified against every
    # collision geom in the source MJCF: 1->sphere, 2->cylinder, 3->box).
    if raw == mujoco.mjtGeom.mjGEOM_CYLINDER or raw == mujoco.mjtGeom.mjGEOM_CAPSULE:
        nnz = 2  # explicit cylinder/capsule type
    elif raw == mujoco.mjtGeom.mjGEOM_BOX:
        nnz = 3
    else:  # default sphere -> infer from size-count
        nnz = int(np.count_nonzero(sz))
    if nnz >= 3:
        # MJCF box size = half-extents -> URDF full extents
        ET.SubElement(geo, "box", {"size": fmt(2 * sz[:3])})
    elif nnz == 2:
        # MJCF cylinder/capsule size = (radius, half-length)
        ET.SubElement(geo, "cylinder", {"radius": f"{sz[0]:.8g}", "length": f"{2*sz[1]:.8g}"})
    else:
        ET.SubElement(geo, "sphere", {"radius": f"{sz[0]:.8g}"})


def make_link(robot_el, m, bid, mesh_path_fn, link_name=None,
              include_visual=True, include_collision=True, exclude_geoms=()):
    """Create a <link> for body bid with its inertial + geoms.
    exclude_geoms: geom names to skip (e.g. a foot sphere that is promoted to
    its own dont_collapse link, to avoid a duplicated overlapping collision)."""
    nm = link_name or body_name(m, bid)
    link = ET.SubElement(robot_el, "link", {"name": nm})
    add_inertial(link, m, bid)
    for gid in geoms_of_body(m, bid):
        if geom_name(m, gid) in exclude_geoms:
            continue
        if include_visual:
            add_geom(link, m, gid, mesh_path_fn, want_collision=False)
        if include_collision:
            add_geom(link, m, gid, mesh_path_fn, want_collision=True)
    return link


def make_joint(robot_el, m, bid, parent_name, child_name, jtype_default="revolute"):
    """Create the joint connecting parent_name -> child_name for body bid.
    Uses the body's mujoco joint (if any) for axis/limit/effort; else fixed."""
    jid = joint_for_body(m, bid)
    pos = m.body_pos[bid]
    rpy = quat_wxyz_to_rpy(m.body_quat[bid])
    if jid is None or m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
        j = ET.SubElement(robot_el, "joint",
                          {"name": f"{child_name}_fixed", "type": "fixed"})
        ET.SubElement(j, "origin", {"xyz": fmt(pos), "rpy": fmt(rpy)})
        ET.SubElement(j, "parent", {"link": parent_name})
        ET.SubElement(j, "child", {"link": child_name})
        return None
    jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    lo, hi = m.jnt_range[jid]
    axis = m.jnt_axis[jid]
    effort = actuator_forcerange_for_joint(m, jid) or 24.0
    j = ET.SubElement(robot_el, "joint", {"name": jname, "type": "revolute"})
    ET.SubElement(j, "origin", {"xyz": fmt(pos), "rpy": fmt(rpy)})
    ET.SubElement(j, "parent", {"link": parent_name})
    ET.SubElement(j, "child", {"link": child_name})
    ET.SubElement(j, "axis", {"xyz": fmt(axis)})
    ET.SubElement(j, "limit", {"lower": f"{lo:.8g}", "upper": f"{hi:.8g}",
                               "effort": f"{effort:.8g}", "velocity": "20"})
    damping, friction = passive_dynamics_for_joint(m, jid)
    ET.SubElement(j, "dynamics", {"damping": f"{damping:.8g}", "friction": f"{friction:.8g}"})
    return jname


def write_urdf(robot_el, out_path):
    indent_xml(robot_el)
    ET.ElementTree(robot_el).write(out_path, encoding="utf-8", xml_declaration=True)


def indent_xml(root, space="  "):
    if hasattr(ET, "indent"):
        ET.indent(root, space=space)
        return

    def _indent(elem, level=0):
        children = list(elem)
        if not children:
            return
        i = "\n" + level * space
        if not elem.text or not elem.text.strip():
            elem.text = i + space
        for child in children:
            _indent(child, level + 1)
            if not child.tail or not child.tail.strip():
                child.tail = i + space
        if not children[-1].tail or not children[-1].tail.strip():
            children[-1].tail = i

    _indent(root)
