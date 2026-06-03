"""Process the official Unitree aliengo.urdf into a clean leg-only base URDF for
Isaac Gym (resources/robots/aliengoarm/aliengo_base.urdf).

AlienGo has no UniLab MJCF, so (unlike go2) we adapt the official URDF directly
(URDF->URDF, no mujoco needed). Transformations:
  1. trunk becomes root: drop virtual `base` + `floating_base` fixed joint,
     rename `trunk` -> `base_link` (env's robot_base_idx looks up "base_link").
  2. strip ROS/Gazebo-only bodies: 12 *_rotor links (+joints) and imu_link.
  3. strip <gazebo>/<transmission> blocks.
  4. mesh paths package://aliengo_description/meshes/X -> meshes/aliengo/X (and
     copy the .dae files).
  5. foot joints get dont_collapse="true" so the 4 foot links survive Isaac's
     fixed-joint collapse (feet_indices looks up bodies containing "foot").
     The official URDF lacks this -> feet would otherwise merge into the calf.
  6. thigh joints are `continuous` (no limits) -> convert to `revolute` with
     explicit limits so dof_pos_limits reward is well-defined and Isaac clamps.

Real motor torque limits are already in the official URDF (hip/thigh 35.278,
calf 44.4) and are kept verbatim -- do NOT replace with engine-specific values.

Run: python legged_gym/scripts/build_aliengo_base.py
"""
import os
import re
import shutil
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "aliengo_description")
SRC_URDF = os.path.join(SRC, "urdf", "aliengo.urdf")
SRC_MESH = os.path.join(SRC, "meshes")
DST_DIR = os.path.join(ROOT, "resources", "robots", "aliengoarm")
DST_URDF = os.path.join(DST_DIR, "aliengo_base.urdf")
DST_MESH = os.path.join(DST_DIR, "meshes", "aliengo")
MESH_REL = "meshes/aliengo"

# thigh continuous -> revolute limits (rad). Wide enough for gaits, bounded so
# dof_pos_limits is defined. Matches typical AlienGo thigh travel.
THIGH_LIMIT = (-1.5708, 3.4907)


def is_strip_link(name):
    return name.endswith("_rotor") or name == "imu_link"


def main():
    tree = ET.parse(SRC_URDF)
    root = tree.getroot()

    # 1. drop virtual base + floating_base, rename trunk -> base_link
    for l in list(root.findall("link")):
        if l.get("name") == "base":
            root.remove(l)
    for j in list(root.findall("joint")):
        if j.get("name") == "floating_base":
            root.remove(j)
    for l in root.findall("link"):
        if l.get("name") == "trunk":
            l.set("name", "base_link")
    for j in root.findall("joint"):
        for end in ("parent", "child"):
            e = j.find(end)
            if e is not None and e.get("link") == "trunk":
                e.set("link", "base_link")

    # 2. strip rotor + imu links and their joints
    for l in list(root.findall("link")):
        if is_strip_link(l.get("name")):
            root.remove(l)
    for j in list(root.findall("joint")):
        child = j.find("child")
        cn = child.get("link") if child is not None else None
        if (cn is not None and is_strip_link(cn)) or j.get("name") == "imu_joint":
            root.remove(j)

    # 3. strip gazebo / transmission
    for tag in ("gazebo", "transmission"):
        for el in list(root.findall(tag)):
            root.remove(el)

    # 4. mesh paths relative + collect
    used = set()
    for mesh in root.iter("mesh"):
        fn = mesh.get("filename", "")
        m = re.match(r"package://aliengo_description/meshes/(.+)$", fn)
        if m:
            base = m.group(1)
            mesh.set("filename", f"{MESH_REL}/{base}")
            used.add(base)

    # 5. foot joints -> dont_collapse
    for j in root.findall("joint"):
        child = j.find("child")
        if (j.get("type") == "fixed" and child is not None
                and "foot" in child.get("link", "")):
            j.set("dont_collapse", "true")

    # 6. thigh continuous -> revolute with limits
    for j in root.findall("joint"):
        if j.get("name", "").endswith("thigh_joint") and j.get("type") == "continuous":
            j.set("type", "revolute")
            lim = j.find("limit")
            if lim is None:
                lim = ET.SubElement(j, "limit")
            lim.set("lower", f"{THIGH_LIMIT[0]:.6g}")
            lim.set("upper", f"{THIGH_LIMIT[1]:.6g}")
            lim.set("effort", lim.get("effort", "35.278"))
            lim.set("velocity", lim.get("velocity", "20"))

    # copy meshes
    os.makedirs(DST_MESH, exist_ok=True)
    for base in sorted(used):
        src = os.path.join(SRC_MESH, base)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(DST_MESH, base))
        else:
            print(f"  !! WARN mesh not found: {src}")

    os.makedirs(DST_DIR, exist_ok=True)
    root.set("name", "aliengo")
    ET.indent(root, space="  ")
    tree.write(DST_URDF, encoding="utf-8", xml_declaration=True)

    links = [l.get("name") for l in root.findall("link")]
    rev = [j.get("name") for j in root.findall("joint") if j.get("type") == "revolute"]
    children = {j.find("child").get("link") for j in root.findall("joint")}
    roots = [l for l in links if l not in children]
    feet = [l for l in links if "foot" in l]
    print(f"wrote {DST_URDF}")
    print(f"copied meshes: {sorted(used)}")
    print(f"root: {roots} (expect ['base_link'])")
    print(f"links ({len(links)}), revolute ({len(rev)}): {rev}")
    print(f"foot links: {feet}")


if __name__ == "__main__":
    main()
