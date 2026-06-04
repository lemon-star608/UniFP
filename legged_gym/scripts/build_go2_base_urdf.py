"""Build the go2 leg-only base URDF (with slider mount) from UniLab's go2_arm
MJCF. Root link renamed base -> base_link. Each foot becomes an independent
dont_collapse link so Isaac Gym's feet_indices (lookup by body name "foot")
resolves.

Run with mujoco-capable python:
    /root/code/UniLab/.venv/bin/python legged_gym/scripts/build_go2_base_urdf.py
"""
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(__file__))
import mjcf2urdf_lib as L

MJCF = "/root/code/UniLab/src/unilab/assets/robots/go2_arm/go2_with_arm_mjx_full_collision.xml"
OUT = "/root/code/UniFP/resources/robots/go2arm/go2_base.urdf"
MESH_REL = "meshes/go2"

LEGS = ["FL", "FR", "RL", "RR"]
# go2 leg subtree bodies (in order). base is renamed base_link.
LEG_BODIES = [f"{p}_{seg}" for p in LEGS for seg in ("hip", "thigh", "calf")]


def main():
    m = mujoco.MjModel.from_xml_path(MJCF)
    bid = {L.body_name(m, i): i for i in range(m.nbody) if L.body_name(m, i)}
    mesh_files = L.parse_mesh_files(MJCF)  # asset-name -> real filename (keeps ext)

    def mesh_path(mesh_name):
        return f"{MESH_REL}/{mesh_files[mesh_name]}"

    robot = ET.Element("robot", {"name": "go2"})

    # --- base (renamed base_link) ---------------------------------------- #
    L.make_link(robot, m, bid["base"], mesh_path, link_name="base_link")

    # --- slider_base_link (fixed mount on base, kept as on the real robot) - #
    L.make_link(robot, m, bid["slider_base_link"], mesh_path)
    L.make_joint(robot, m, bid["slider_base_link"], "base_link", "slider_base_link")

    # --- 4 legs: hip/thigh/calf revolute --------------------------------- #
    # go2 real motor torque limits. The UniLab MJCF clamps all leg actuators to
    # forcerange=24, which loses the knee's true 45.4 N.m. The knee carries the
    # robot's weight against gravity, so a 24 N.m clip makes the legs collapse
    # at spawn (calf torque starved). Use the official go2 values instead.
    LEG_EFFORT = {"hip": 23.7, "thigh": 23.7, "calf": 45.43}
    for nm in LEG_BODIES:
        b = bid[nm]
        parent = L.body_name(m, m.body_parentid[b])
        parent = "base_link" if parent == "base" else parent
        # On the calf, exclude the foot-sphere geom (named after the leg prefix,
        # e.g. "FL"); it is promoted to its own {LEG}_foot dont_collapse link
        # below. Leaving it on the calf AND on the foot link creates two
        # overlapping foot collisions -> doubled contact stiffness that blows the
        # robot over once force perturbations kick in.
        excl = ()
        if nm.endswith("_calf"):
            excl = (nm.split("_")[0],)   # "FL_calf" -> exclude geom "FL"
        L.make_link(robot, m, b, mesh_path, exclude_geoms=excl)
        jname = L.make_joint(robot, m, b, parent, nm)
        # override effort with the real go2 motor limit
        seg = "calf" if "calf" in nm else ("thigh" if "thigh" in nm else "hip")
        for j in robot.findall("joint"):
            if j.get("name") == jname:
                j.find("limit").set("effort", f"{LEG_EFFORT[seg]}")

    # --- foot links (the MJCF foot is a calf geom, not a body) ----------- #
    # Each foot: dont_collapse fixed link under {LEG}_calf. Collision sphere
    # taken from the MJCF foot geom (name == leg prefix, e.g. "FL").
    for p in LEGS:
        calf = f"{p}_calf"
        foot = f"{p}_foot"
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, p)  # foot sphere geom
        fr = float(m.geom_size[gid][0])
        fpos = m.geom_pos[gid]
        link = ET.SubElement(robot, "link", {"name": foot})
        inr = ET.SubElement(link, "inertial")
        ET.SubElement(inr, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        ET.SubElement(inr, "mass", {"value": "0.04"})
        ET.SubElement(inr, "inertia", {"ixx": "6.4e-6", "ixy": "0", "ixz": "0",
                                       "iyy": "6.4e-6", "iyz": "0", "izz": "6.4e-6"})
        col = ET.SubElement(link, "collision")
        ET.SubElement(col, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        cgeo = ET.SubElement(col, "geometry")
        ET.SubElement(cgeo, "sphere", {"radius": f"{fr:.8g}"})
        j = ET.SubElement(robot, "joint",
                          {"name": f"{p}_foot_fixed", "type": "fixed", "dont_collapse": "true"})
        ET.SubElement(j, "origin", {"xyz": L.fmt(fpos), "rpy": "0 0 0"})
        ET.SubElement(j, "parent", {"link": calf})
        ET.SubElement(j, "child", {"link": foot})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    L.write_urdf(robot, OUT)

    rev = [j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"]
    links = [l.get("name") for l in robot.findall("link")]
    feet = [l for l in links if "foot" in l]
    print(f"wrote {OUT}")
    print(f"links ({len(links)}): {links}")
    print(f"revolute joints ({len(rev)}): {rev}")
    print(f"foot links: {feet}")


if __name__ == "__main__":
    main()
