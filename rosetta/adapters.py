from dataclasses import dataclass
from pathlib import Path
import re
import tempfile
from typing import List, Optional
import mujoco
from robot_descriptions.loaders.mujoco import load_robot_description

@dataclass
class RobotSpec:
    name: str
    ee_body_name: str
    joint_names: List[str]
    workspace_radius: float
    home_qpos: List[float]
    ee_tip_offset_z: float = -0.05
    description_name: Optional[str] = None
    xml_path: Optional[str] = None

SUPPORTED_ROBOTS = {
    "franka_panda": RobotSpec(
        name="franka_panda",
        description_name="panda_mj_description",
        ee_body_name="hand",
        joint_names=[f"joint{i}" for i in range(1, 8)],
        workspace_radius=0.855,
        home_qpos=[0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785],
        ee_tip_offset_z=-0.085,
    ),
    "ur5e": RobotSpec(
        name="ur5e",
        description_name="ur5e_mj_description",
        ee_body_name="wrist_3_link",
        joint_names=[
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ],
        workspace_radius=0.850,
        home_qpos=[0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
        ee_tip_offset_z=-0.045,
    ),
    "so100": RobotSpec(
        name="so100",
        description_name="so_arm100_mj_description",
        ee_body_name="Fixed_Jaw",
        joint_names=["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"],
        workspace_radius=0.320,
        home_qpos=[0.0, -0.8, 1.0, 0.4, 0.0],
        ee_tip_offset_z=-0.035,
    ),
    "widowx": RobotSpec(
        name="widowx",
        description_name="aloha_mj_description",
        ee_body_name="gripper_link",
        joint_names=["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"],
        workspace_radius=0.650,
        home_qpos=[0.0, -0.6, 0.6, 0.0, 0.5, 0.0],
        ee_tip_offset_z=-0.035,
    ),
    "kuka_iiwa": RobotSpec(
        name="kuka_iiwa",
        description_name="iiwa14_mj_description",
        ee_body_name="link7",
        joint_names=[f"joint{i}" for i in range(1, 8)],
        workspace_radius=0.820,
        home_qpos=[0.0, 0.35, 0.0, -1.40, 0.0, 1.05, 0.0],
        ee_tip_offset_z=-0.045,
    ),
    "kinova_gen3": RobotSpec(
        name="kinova_gen3",
        description_name="gen3_mj_description",
        ee_body_name="bracelet_link",
        joint_names=[f"joint_{i}" for i in range(1, 8)],
        workspace_radius=0.902,
        home_qpos=[0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57],
        ee_tip_offset_z=-0.055,
    ),
    "sawyer": RobotSpec(
        name="sawyer",
        description_name="sawyer_mj_description",
        ee_body_name="right_hand",
        joint_names=[f"right_j{i}" for i in range(7)],
        workspace_radius=1.260,
        home_qpos=[0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.31],
        ee_tip_offset_z=-0.055,
    ),
}

def _resolve_ee_body(model: mujoco.MjModel, preferred_name: str) -> str:
    all_bodies = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b_id) or ""
        for b_id in range(model.nbody)
    ]
    if preferred_name and preferred_name in all_bodies:
        return preferred_name

    short = preferred_name.split("/")[-1] if preferred_name else ""
    if short:
        for b_name in all_bodies:
            if b_name.endswith(short):
                return b_name

    # Prioritize gripper/wrist bodies over individual moving finger tips
    for kw in ("ee_gripper", "gripper_link", "gripper_bar", "hand", "wrist_3", "bracelet", "link7", "l6"):
        for b_name in all_bodies:
            if kw in b_name.lower() and "finger" not in b_name.lower():
                return b_name

    # Fallback to last non-world body
    for b_name in reversed(all_bodies):
        if b_name and b_name != "world":
            return b_name
    return all_bodies[-1]

def _resolve_joint_names(model: mujoco.MjModel, preferred_joints: List[str]) -> List[str]:
    # Only select 1-DOF hinge/slide joints (strictly skip 6-DOF freejoints)
    all_jnts = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id) or ""
        for j_id in range(model.njnt)
        if model.jnt_type[j_id] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
    ]

    matched = []
    for pref in preferred_joints:
        exact = [j for j in all_jnts if j == pref or j.endswith("/" + pref)]
        if exact:
            matched.append(exact[0])
    if len(matched) >= 4:
        return matched

    # Filter out gripper fingers/jaws/carriages so only main arm DOFs are returned
    arm_jnts = [
        j for j in all_jnts
        if j and not any(k in j.lower() for k in ("finger", "gripper", "jaw", "knuckle", "head", "carriage", "cube"))
    ]
    return arm_jnts if arm_jnts else all_jnts

def load_robot_model(
    robot_key: str,
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, RobotSpec]:
    if custom_xml is not None:
        model_file = Path(custom_xml)
        if not model_file.exists():
            raise FileNotFoundError(f"Custom robot file not found: {model_file}")

        try:
            model = mujoco.MjModel.from_xml_path(str(model_file))
        except ValueError:
            raw_xml = model_file.read_text(encoding="utf-8", errors="ignore")
            cleaned_xml = re.sub(r"<mesh\b[^>]*/>", "", raw_xml)
            cleaned_xml = re.sub(r"<mesh\b[^>]*>.*?</mesh>", "", cleaned_xml, flags=re.DOTALL)
            cleaned_xml = re.sub(
                r'type="mesh"\s+mesh="[^"]*"',
                'type="capsule" size="0.03 0.08"',
                cleaned_xml,
            )
            tmp_xml = Path(tempfile.mkdtemp(prefix="rosetta_urdf_")) / model_file.name
            tmp_xml.write_text(cleaned_xml, encoding="utf-8")
            model = mujoco.MjModel.from_xml_path(str(tmp_xml))

        data = mujoco.MjData(model)
        joint_names = _resolve_joint_names(model, [])
        ee_body = custom_ee_body or _resolve_ee_body(model, "")
        spec = RobotSpec(
            name=model_file.stem,
            xml_path=str(model_file),
            ee_body_name=ee_body,
            joint_names=joint_names,
            workspace_radius=0.75,
            home_qpos=[0.0] * len(joint_names),
        )
        return model, data, spec

    if robot_key not in SUPPORTED_ROBOTS:
        raise ValueError(f"Unsupported robot '{robot_key}'. Built-in options: {list(SUPPORTED_ROBOTS.keys())}")

    base_spec = SUPPORTED_ROBOTS[robot_key]
    model = load_robot_description(base_spec.description_name)
    data = mujoco.MjData(model)
    resolved_ee = _resolve_ee_body(model, base_spec.ee_body_name)
    resolved_joints = _resolve_joint_names(model, base_spec.joint_names)
    home = base_spec.home_qpos if len(base_spec.home_qpos) == len(resolved_joints) else [0.0] * len(resolved_joints)

    spec = RobotSpec(
        name=base_spec.name,
        description_name=base_spec.description_name,
        ee_body_name=resolved_ee,
        joint_names=resolved_joints,
        workspace_radius=base_spec.workspace_radius,
        home_qpos=home,
        ee_tip_offset_z=base_spec.ee_tip_offset_z,
    )
    return model, data, spec