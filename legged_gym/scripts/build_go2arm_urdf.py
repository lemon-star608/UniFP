"""Assemble the final go2 + AirBot-Play URDF for Isaac Gym training, by grafting
the standalone airbot.urdf onto go2_base.urdf at the MJCF arm mount offset.

Mirror of how UniLab nests arm_base under base via arm_base_on_go2
(pos 0.0045 0 0.0945). Legs are written before the arm so Isaac Gym's DOF order
is [12 leg | 6 arm].

Pure-XML merge (no mujoco needed). Run after build_airbot_urdf.py and
build_go2_base_urdf.py:
    python legged_gym/scripts/build_go2arm_urdf.py
"""
import os
import copy
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GO2ARM = os.path.join(ROOT, "resources", "robots", "go2arm")
BASE_URDF = os.path.join(GO2ARM, "go2_base.urdf")
ARM_URDF = os.path.join(GO2ARM, "airbot.urdf")
OUT_URDF = os.path.join(GO2ARM, "go2arm.urdf")

# arm_base mount on base_link: arm_base_on_go2 pos (UniLab MJCF).
ARM_MOUNT_XYZ = "0.0045 0 0.0945"
ARM_MOUNT_RPY = "0 0 0"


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


def main():
    base = ET.parse(BASE_URDF).getroot()
    arm = ET.parse(ARM_URDF).getroot()

    # append arm links + joints (legs already in base, written first)
    for link in arm.findall("link"):
        base.append(copy.deepcopy(link))
    # mount joint: base_link -> arm_base (fixed, dont_collapse keeps arm_base)
    mount = ET.SubElement(base, "joint",
                          {"name": "arm_mount_joint", "type": "fixed", "dont_collapse": "true"})
    ET.SubElement(mount, "origin", {"xyz": ARM_MOUNT_XYZ, "rpy": ARM_MOUNT_RPY})
    ET.SubElement(mount, "parent", {"link": "base_link"})
    ET.SubElement(mount, "child", {"link": "arm_base"})
    for joint in arm.findall("joint"):
        base.append(copy.deepcopy(joint))

    base.set("name", "go2arm")
    indent_xml(base)
    ET.ElementTree(base).write(OUT_URDF, encoding="utf-8", xml_declaration=True)

    # --- sanity ---------------------------------------------------------- #
    links = [l.get("name") for l in base.findall("link")]
    dof = [j.get("name") for j in base.findall("joint") if j.get("type") == "revolute"]
    children = {j.find("child").get("link") for j in base.findall("joint")}
    roots = [l for l in links if l not in children]
    feet = [l for l in links if "foot" in l]
    print(f"wrote {OUT_URDF}")
    print(f"root link(s): {roots}  (expect ['base_link'])")
    print(f"links ({len(links)})")
    print(f"revolute DOF ({len(dof)}): {dof}")
    print(f"foot links: {feet}")
    assert roots == ["base_link"], f"bad root: {roots}"
    assert len(dof) == 18, f"expected 18 DOF, got {len(dof)}"
    assert dof[:12] == [j for j in dof if any(k in j for k in ("hip", "thigh", "calf"))], "legs not first 12"
    assert dof[12:] == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"], "arm not last 6"
    assert len(feet) == 4, f"expected 4 feet, got {feet}"
    assert "ee_gripper_link" in links, "ee_gripper_link missing"
    print("OK: base_link root, DOF order [12 leg | 6 arm], 4 feet, ee_gripper_link present")


if __name__ == "__main__":
    main()
