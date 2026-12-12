from dataclasses import dataclass
from pathlib import Path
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
    ),
    "so100": RobotSpec(
        name="so100",
        description_name="so_arm100_mj_description",
        ee_body_name="Fixed_Jaw",
        joint_names=[
            "Rotation",
            "Pitch",
            "Elbow",
            "Wrist_Pitch",
            "Wrist_Roll",
        ],
        workspace_radius=0.320,
        home_qpos=[0.0, -0.8, 1.0, 0.4, 0.0],
    ),
    "widowx": RobotSpec(
        name="widowx",
        description_name="wx250s_mj_description",
        ee_body_name="wx250s/gripper_link",
        joint_names=[
            "waist",
            "shoulder",
            "elbow",
            "forearm_roll",
            "wrist_angle",
            "wrist_rotate",
        ],
        workspace_radius=0.650,
        home_qpos=[0.0, -0.6, 0.6, 0.0, 0.5, 0.0],
    ),
    "kuka_iiwa": RobotSpec(
        name="kuka_iiwa",
        description_name="iiwa14_mj_description",
        ee_body_name="link7",
        joint_names=[f"joint{i}" for i in range(1, 8)],
        workspace_radius=0.820,
        home_qpos=[0.0, 0.35, 0.0, -1.40, 0.0, 1.05, 0.0],
    ),
    "kinova_gen3": RobotSpec(
        name="kinova_gen3",
        description_name="gen3_mj_description",
        ee_body_name="bracelet_link",
        joint_names=[f"joint_{i}" for i in range(1, 8)],
        workspace_radius=0.902,
        home_qpos=[0.0, 0.26, 3.14, -2.27, 0.0, 0.96, 1.57],
    ),
    "sawyer": RobotSpec(
        name="sawyer",
        description_name="sawyer_mj_description",
        ee_body_name="right_hand",
        joint_names=[f"right_j{i}" for i in range(7)],
        workspace_radius=1.260,
        home_qpos=[0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.31],
    ),
}

def load_robot_model(
    robot_key: str,
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
) -> tuple[mujoco.MjModel, mujoco.MjData, RobotSpec]:
    """Loads either a built-in robot model or a custom MJCF XML blueprint."""
    if custom_xml is not None:
        xml_file = Path(custom_xml)
        if not xml_file.exists():
            raise FileNotFoundError(f"Custom robot XML not found: {xml_file}")
        model = mujoco.MjModel.from_xml_path(str(xml_file))
        data = mujoco.MjData(model)

        joint_names = []
        for j_id in range(model.njnt):
            if model.jnt_type[j_id] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id)
                if name and "finger" not in name.lower() and "gripper" not in name.lower() and "jaw" not in name.lower():
                    joint_names.append(name)

        ee_body = custom_ee_body or mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody - 1)
        spec = RobotSpec(
            name=xml_file.stem,
            xml_path=str(xml_file),
            ee_body_name=ee_body,
            joint_names=joint_names,
            workspace_radius=0.75,
            home_qpos=[0.0] * len(joint_names),
        )
        return model, data, spec

    if robot_key not in SUPPORTED_ROBOTS:
        raise ValueError(
            f"Unsupported robot '{robot_key}'. Built-in options: {list(SUPPORTED_ROBOTS.keys())} "
            "or pass --custom-target-xml"
        )

    spec = SUPPORTED_ROBOTS[robot_key]
    model = load_robot_description(spec.description_name)
    data = mujoco.MjData(model)
    return model, data, spec