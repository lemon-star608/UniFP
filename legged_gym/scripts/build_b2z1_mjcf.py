import argparse
import copy
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_B2_MJCF = ROOT / "resources/robots/b2z1/mujoco/b2_unitree.xml"
DEFAULT_B2Z1_URDF = ROOT / "resources/robots/b2z1/b2z1.urdf"
DEFAULT_OUTPUT = ROOT / "resources/robots/b2z1/mujoco/b2z1_mujoco.xml"


def parse_args():
    parser = argparse.ArgumentParser(description="Build a B2+Z1 MJCF from Unitree B2 MJCF and B2Z1 URDF arm section.")
    parser.add_argument("--b2-mjcf", type=Path, default=DEFAULT_B2_MJCF)
    parser.add_argument("--b2z1-urdf", type=Path, default=DEFAULT_B2Z1_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def floats(text, default):
    if not text:
        return list(default)
    return [float(x) for x in text.split()]


def fmt(values):
    return " ".join(f"{value:.10g}" for value in values)


def origin_attrs(origin):
    if origin is None:
        return {"pos": "0 0 0"}
    attrs = {"pos": fmt(floats(origin.attrib.get("xyz"), [0.0, 0.0, 0.0]))}
    rpy = floats(origin.attrib.get("rpy"), [0.0, 0.0, 0.0])
    if any(abs(value) > 1e-12 for value in rpy):
        attrs["euler"] = fmt(rpy)
    return attrs


def child_text(element, path, default=None):
    child = element.find(path)
    if child is None:
        return default
    return child.text if child.text is not None else default


def make_maps(urdf_root):
    links = {link.attrib["name"]: link for link in urdf_root.findall("link")}
    child_joints = {}
    for joint in urdf_root.findall("joint"):
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.attrib["link"]
        child = child_el.attrib["link"]
        child_joints.setdefault(parent, []).append((joint, child))
    return links, child_joints


def mesh_asset_name(filename):
    return Path(filename).stem


def add_z1_mesh_asset(asset_el, mesh_filename, known_assets, output_dir):
    name = mesh_asset_name(mesh_filename)
    if name in known_assets:
        return name
    stl_asset = output_dir / "assets" / f"{name}.STL"
    if stl_asset.exists():
        mesh_file = f"assets/{name}.STL"
    else:
        mesh_file = f"../meshes/{Path(mesh_filename).name}"
    ET.SubElement(asset_el, "mesh", {"name": name, "file": mesh_file})
    known_assets.add(name)
    return name


def add_inertial(body_el, link_el):
    inertial = link_el.find("inertial")
    if inertial is None:
        return
    mass_el = inertial.find("mass")
    inertia_el = inertial.find("inertia")
    if mass_el is None or inertia_el is None:
        return
    origin = inertial.find("origin")
    attrs = origin_attrs(origin)
    attrs["mass"] = mass_el.attrib["value"]
    attrs["fullinertia"] = fmt(
        [
            float(inertia_el.attrib.get("ixx", "0")),
            float(inertia_el.attrib.get("iyy", "0")),
            float(inertia_el.attrib.get("izz", "0")),
            float(inertia_el.attrib.get("ixy", "0")),
            float(inertia_el.attrib.get("ixz", "0")),
            float(inertia_el.attrib.get("iyz", "0")),
        ]
    )
    ET.SubElement(body_el, "inertial", attrs)


def geometry_to_mjcf_attrs(geometry_el, asset_el, known_assets, output_dir):
    mesh = geometry_el.find("mesh")
    if mesh is not None:
        mesh_name = add_z1_mesh_asset(asset_el, mesh.attrib["filename"], known_assets, output_dir)
        return {"type": "mesh", "mesh": mesh_name}

    cylinder = geometry_el.find("cylinder")
    if cylinder is not None:
        radius = float(cylinder.attrib["radius"])
        half_length = 0.5 * float(cylinder.attrib["length"])
        return {"type": "cylinder", "size": fmt([radius, half_length])}

    sphere = geometry_el.find("sphere")
    if sphere is not None:
        return {"type": "sphere", "size": sphere.attrib["radius"]}

    box = geometry_el.find("box")
    if box is not None:
        half_sizes = [0.5 * value for value in floats(box.attrib["size"], [0.0, 0.0, 0.0])]
        return {"type": "box", "size": fmt(half_sizes)}

    raise ValueError(f"Unsupported geometry: {ET.tostring(geometry_el, encoding='unicode')}")


def add_visuals(body_el, link_el, asset_el, known_assets, output_dir):
    for visual in link_el.findall("visual"):
        geometry = visual.find("geometry")
        if geometry is None:
            continue
        attrs = geometry_to_mjcf_attrs(geometry, asset_el, known_assets, output_dir)
        attrs.update(origin_attrs(visual.find("origin")))
        attrs.update({"contype": "0", "conaffinity": "0", "group": "1", "density": "0", "rgba": "0.7 0.7 0.7 1"})
        ET.SubElement(body_el, "geom", attrs)


def add_collisions(body_el, link_el, asset_el, known_assets, output_dir):
    for collision in link_el.findall("collision"):
        geometry = collision.find("geometry")
        if geometry is None:
            continue
        attrs = geometry_to_mjcf_attrs(geometry, asset_el, known_assets, output_dir)
        attrs.update(origin_attrs(collision.find("origin")))
        attrs.update({"class": "collision", "rgba": "0.3 0.3 0.3 1"})
        ET.SubElement(body_el, "geom", attrs)


def add_link(body_el, link_el, asset_el, known_assets, output_dir):
    add_inertial(body_el, link_el)
    add_visuals(body_el, link_el, asset_el, known_assets, output_dir)
    add_collisions(body_el, link_el, asset_el, known_assets, output_dir)


def add_joint(body_el, joint_el):
    limit = joint_el.find("limit")
    axis = joint_el.find("axis")
    dynamics = joint_el.find("dynamics")
    attrs = {
        "name": joint_el.attrib["name"],
        "type": "hinge",
        "axis": axis.attrib.get("xyz", "0 0 1") if axis is not None else "0 0 1",
        "damping": dynamics.attrib.get("damping", "0") if dynamics is not None else "0",
        "armature": "0",
    }
    if limit is not None and "lower" in limit.attrib and "upper" in limit.attrib:
        attrs["range"] = fmt([float(limit.attrib["lower"]), float(limit.attrib["upper"])])
    ET.SubElement(body_el, "joint", attrs)


def build_subtree(parent_body_el, parent_link, links, child_joints, asset_el, known_assets, output_dir):
    for joint_el, child_link in child_joints.get(parent_link, []):
        attrs = {"name": child_link}
        attrs.update(origin_attrs(joint_el.find("origin")))
        child_body = ET.SubElement(parent_body_el, "body", attrs)
        if joint_el.attrib.get("type") in {"revolute", "continuous"}:
            add_joint(child_body, joint_el)
        add_link(child_body, links[child_link], asset_el, known_assets, output_dir)
        build_subtree(child_body, child_link, links, child_joints, asset_el, known_assets, output_dir)


def rewrite_b2_asset_paths(asset_el):
    known_assets = set()
    for mesh in asset_el.findall("mesh"):
        known_assets.add(mesh.attrib["name"])
        file_name = mesh.attrib.get("file")
        if file_name and "/" not in file_name:
            mesh.set("file", f"assets/{file_name}")
    return known_assets


def remove_keyframes(root):
    for keyframe in root.findall("keyframe"):
        root.remove(keyframe)


def append_z1_actuators(root, urdf_root):
    actuator_el = root.find("actuator")
    if actuator_el is None:
        actuator_el = ET.SubElement(root, "actuator")
    for joint in urdf_root.findall("joint"):
        name = joint.attrib.get("name")
        if not name or not name.startswith("z1_"):
            continue
        limit = joint.find("limit")
        effort = float(limit.attrib.get("effort", "30")) if limit is not None else 30.0
        ET.SubElement(
            actuator_el,
            "motor",
            {
                "class": "b2",
                "name": name,
                "joint": name,
                "ctrlrange": fmt([-effort, effort]),
            },
        )


def build_b2z1_mjcf(b2_mjcf, b2z1_urdf, output_dir):
    b2_tree = ET.parse(b2_mjcf)
    root = b2_tree.getroot()
    root.set("model", "b2z1")
    root.insert(0, ET.Comment("Generated from Unitree official B2 MJCF plus the Z1 section of resources/robots/b2z1/b2z1.urdf."))

    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", ".")

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    known_assets = rewrite_b2_asset_paths(asset_el)

    urdf_root = ET.parse(b2z1_urdf).getroot()
    links, child_joints = make_maps(urdf_root)

    base_joint = next(joint for joint in urdf_root.findall("joint") if joint.attrib.get("name") == "base_static_joint")
    base_child = base_joint.find("child").attrib["link"]
    base_body = root.find("./worldbody/body[@name='base_link']")
    if base_body is None:
        raise RuntimeError("Could not find B2 base_link body in MJCF.")

    z1_body_attrs = {"name": base_child}
    z1_body_attrs.update(origin_attrs(base_joint.find("origin")))
    z1_body = ET.SubElement(base_body, "body", z1_body_attrs)
    add_link(z1_body, links[base_child], asset_el, known_assets, output_dir)
    build_subtree(z1_body, base_child, links, child_joints, asset_el, known_assets, output_dir)

    append_z1_actuators(root, urdf_root)
    remove_keyframes(root)
    return root


def write_xml(root, output_path):
    rough = ET.tostring(root, encoding="utf-8")
    pretty = minidom.parseString(rough).toprettyxml(indent="  ")
    lines = [line for line in pretty.splitlines() if line.strip()]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    root = build_b2z1_mjcf(args.b2_mjcf, args.b2z1_urdf, args.output.parent)
    write_xml(root, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
