"""Assemble AlienGo + AirBot-Play URDF for Isaac Gym, grafting the reusable
airbot.urdf (already built for go2arm, from UniLab's obj-native arm) onto the
processed AlienGo leg base.

Reuses resources/robots/go2arm/airbot.urdf verbatim (the arm is identical;
only the quadruped changes). Legs written before the arm so DOF order is
[12 leg | 6 arm]. Pure-XML merge.

Arm mount: AlienGo trunk collision box is 0.647 x 0.15 x 0.112, so the top face
is at z = 0.112/2 = 0.056. Mount the arm at trunk-top center. GEOMETRIC
ESTIMATE -- re-measure on the real robot before sim2real.

Run after build_aliengo_base.py (airbot.urdf already exists from go2arm):
    python legged_gym/scripts/build_aliengoarm_urdf.py
"""
import os
import copy
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ALIENGOARM = os.path.join(ROOT, "resources", "robots", "aliengoarm")
BASE_URDF = os.path.join(ALIENGOARM, "aliengo_base.urdf")
# reuse the arm built for go2arm (identical AirBot Play)
ARM_URDF = os.path.join(ROOT, "resources", "robots", "go2arm", "airbot.urdf")
OUT_URDF = os.path.join(ALIENGOARM, "aliengoarm.urdf")

ARM_MOUNT_XYZ = "0 0 0.056"   # trunk-top center (geometric estimate)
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

    # airbot.urdf references meshes as meshes/airbot/<f>; aliengoarm reuses the
    # same arm meshes, so we point them at ../go2arm/meshes/airbot via copy in
    # the mesh-copy step. Here we keep the filenames as-is (meshes/airbot/...).
    for link in arm.findall("link"):
        base.append(copy.deepcopy(link))
    mount = ET.SubElement(base, "joint",
                          {"name": "arm_mount_joint", "type": "fixed", "dont_collapse": "true"})
    ET.SubElement(mount, "origin", {"xyz": ARM_MOUNT_XYZ, "rpy": ARM_MOUNT_RPY})
    ET.SubElement(mount, "parent", {"link": "base_link"})
    ET.SubElement(mount, "child", {"link": "arm_base"})
    for joint in arm.findall("joint"):
        base.append(copy.deepcopy(joint))

    base.set("name", "aliengoarm")
    indent_xml(base)
    ET.ElementTree(base).write(OUT_URDF, encoding="utf-8", xml_declaration=True)

    links = [l.get("name") for l in base.findall("link")]
    dof = [j.get("name") for j in base.findall("joint") if j.get("type") == "revolute"]
    children = {j.find("child").get("link") for j in base.findall("joint")}
    roots = [l for l in links if l not in children]
    feet = [l for l in links if "foot" in l]
    print(f"wrote {OUT_URDF}")
    print(f"root: {roots}  links: {len(links)}  revolute: {len(dof)}")
    print(f"DOF: {dof}")
    print(f"feet: {feet}")
    assert roots == ["base_link"], roots
    assert len(dof) == 18, len(dof)
    assert dof[:12] == [j for j in dof if any(k in j for k in ("hip", "thigh", "calf"))]
    assert dof[12:] == ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    assert len(feet) == 4 and "ee_gripper_link" in links
    print("OK: base_link root, [12 leg | 6 arm], 4 feet, ee_gripper_link")


if __name__ == "__main__":
    main()
