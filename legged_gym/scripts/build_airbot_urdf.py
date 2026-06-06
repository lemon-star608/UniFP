"""Build the standalone, reusable AirBot-Play arm URDF from UniLab's go2_arm
MJCF (obj-native frames). Reusable across go2arm and aliengoarm.

Run with mujoco-capable python:
    python legged_gym/scripts/build_airbot_urdf.py
"""
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(__file__))
import mjcf2urdf_lib as L

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MJCF = "/root/gpufree-data/benchmark/UniLab/src/unilab/assets/robots/go2_arm/go2_with_arm_mjx_full_collision.xml"
OUT = os.path.join(ROOT, "resources", "robots", "go2arm", "airbot.urdf")
MESH_REL = "meshes/airbot"  # relative to the URDF location

# Arm subtree chain (parent -> child). arm_base is the root link of this URDF.
# Names are mujoco body names; eef chain is fixed (no DOF).
ARM_CHAIN = ["arm_base", "link1", "link2", "link3", "link4", "link5", "link6",
             "eef_connect_base_link", "g2_base_link", "g2_left_link", "g2_right_link"]
KEEP_FIXED_BODIES = {"eef_connect_base_link", "g2_base_link", "g2_left_link", "g2_right_link"}


def main():
    m = mujoco.MjModel.from_xml_path(MJCF)
    bid = {L.body_name(m, i): i for i in range(m.nbody) if L.body_name(m, i)}
    mesh_files = L.parse_mesh_files(MJCF)  # asset-name -> real filename (keeps ext)

    def mesh_path(mesh_name):
        return f"{MESH_REL}/{mesh_files[mesh_name]}"

    robot = ET.Element("robot", {"name": "airbot"})

    # links
    for nm in ARM_CHAIN:
        L.make_link(robot, m, bid[nm], mesh_path)

    # joints: arm_base is root (no joint above it within this URDF); the rest
    # connect to their mujoco parent. arm_base's mujoco parent is arm_base_on_go2
    # which we skip here (the mount is added by the graft script).
    # MJCF actuator profile used for sim2sim with position targets.
    ARM_EFFORT = {"joint1": 24, "joint2": 24, "joint3": 24,
                  "joint4": 8, "joint5": 8, "joint6": 8}
    for nm in ARM_CHAIN:
        if nm == "arm_base":
            continue
        b = bid[nm]
        parent = L.body_name(m, m.body_parentid[b])
        jname = L.make_joint(robot, m, b, parent, nm)
        if nm in KEEP_FIXED_BODIES:
            for j in robot.findall("joint"):
                if j.get("name") == f"{nm}_fixed":
                    j.set("dont_collapse", "true")
        if jname in ARM_EFFORT:
            for j in robot.findall("joint"):
                if j.get("name") == jname:
                    j.find("limit").set("effort", f"{ARM_EFFORT[jname]}")

    # ee_gripper_link at the MJCF `endpoint` site (on link6). Read its pose.
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "endpoint")
    spos = m.site_pos[sid]
    srpy = L.quat_wxyz_to_rpy(m.site_quat[sid])
    ee = ET.SubElement(robot, "link", {"name": "ee_gripper_link"})
    inr = ET.SubElement(ee, "inertial")
    ET.SubElement(inr, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inr, "mass", {"value": "0.001"})
    ET.SubElement(inr, "inertia", {"ixx": "1e-6", "ixy": "0", "ixz": "0",
                                   "iyy": "1e-6", "iyz": "0", "izz": "1e-6"})
    eej = ET.SubElement(robot, "joint",
                        {"name": "ee_gripper_joint", "type": "fixed", "dont_collapse": "true"})
    ET.SubElement(eej, "origin", {"xyz": L.fmt(spos), "rpy": L.fmt(srpy)})
    ET.SubElement(eej, "parent", {"link": "link6"})
    ET.SubElement(eej, "child", {"link": "ee_gripper_link"})

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    L.write_urdf(robot, OUT)

    rev = [j.get("name") for j in robot.findall("joint") if j.get("type") == "revolute"]
    links = [l.get("name") for l in robot.findall("link")]
    print(f"wrote {OUT}")
    print(f"links ({len(links)}): {links}")
    print(f"revolute joints ({len(rev)}): {rev}")
    print(f"endpoint site pose: pos={L.fmt(spos)} rpy={L.fmt(srpy)}")


if __name__ == "__main__":
    main()
