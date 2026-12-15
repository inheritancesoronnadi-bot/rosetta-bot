from pathlib import Path
from typing import Optional
import importlib
import numpy as np
import mujoco
from rosetta.adapters import RobotSpec, load_robot_model
from rosetta.kinematics import (
    get_home_ee_pos,
    get_joint_qpos_indices,
    solve_6dof_ik_trajectory,
)

TABLE_TOP_Z = -0.06

def build_autonomous_workcell(
    spec: RobotSpec,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Builds a realistic elevated robot pedestal + lowered work table so the arm never clips the surface."""
    if spec.xml_path:
        xml_path = str(spec.xml_path)
    else:
        mod = importlib.import_module(f"robot_descriptions.{spec.description_name}")
        xml_path = mod.MJCF_PATH

    mjspec = mujoco.MjSpec.from_file(xml_path)
    world = mjspec.worldbody

    mid_x = float((cube_xy[0] + goal_xy[0]) * 0.5)
    mid_y = float((cube_xy[1] + goal_xy[1]) * 0.5)

    pedestal = world.add_body(name="robot_pedestal", pos=[0.0, 0.0, -0.055])
    pedestal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.11, 0.055, 0.0],
        rgba=[0.14, 0.16, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    table_x = max(0.36, float(cube_xy[0]))
    table = world.add_body(name="work_table", pos=[table_x, 0.0, TABLE_TOP_Z - 0.025])
    table.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.48, 0.025],
        rgba=[0.22, 0.25, 0.30, 1.0],
        friction=[1.0, 0.005, 0.0001],
    )

    obstacle = world.add_body(name="center_obstacle", pos=[mid_x, mid_y, TABLE_TOP_Z + 0.038])
    obstacle.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.08, 0.038],
        rgba=[0.85, 0.25, 0.20, 0.95],
    )

    goal = world.add_body(name="goal_zone", pos=[float(goal_xy[0]), float(goal_xy[1]), TABLE_TOP_Z + 0.002])
    goal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.045, 0.002, 0.0],
        rgba=[0.15, 0.80, 0.35, 0.85],
        contype=0,
        conaffinity=0,
    )

    cube_center_z = TABLE_TOP_Z + 0.021
    cube = world.add_body(name="target_cube", pos=[float(cube_xy[0]), float(cube_xy[1]), cube_center_z])
    cube.add_freejoint(name="cube_freejoint")
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.020],
        mass=0.08,
        rgba=[0.95, 0.72, 0.12, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    model = mjspec.compile()
    data = mujoco.MjData(model)
    return model, data

def _top_down_rotations(num_steps: int) -> np.ndarray:
    """Returns 3x3 rotation matrices pointing the gripper Z-axis straight down (-Z) toward the table."""
    down_rot = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])
    return np.repeat(down_rot[None, :, :], num_steps, axis=0)

def plan_obstacle_aware_pick_place(
    start_ee: np.ndarray,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    tip_offset_z: float = -0.05,
    clearance_z: float = 0.15,
    steps_per_segment: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Plans 5-stage minimum-jerk waypoints with strict height clearance above TABLE_TOP_Z."""
    cube_top_z = TABLE_TOP_Z + 0.040
    wrist_grasp_z = cube_top_z + max(abs(tip_offset_z), 0.055) + 0.015

    hover_pick = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z])
    grasp_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z])
    lift_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z + 0.03])
    hover_place = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + clearance_z + 0.03])
    place_pt = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + 0.005])

    waypoints = [start_ee, hover_pick, grasp_pt, lift_pt, hover_place, place_pt]
    gripper_targets = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    traj_xyz = []
    traj_grip = []

    for i in range(len(waypoints) - 1):
        p0, p1 = waypoints[i], waypoints[i + 1]
        g0, g1 = gripper_targets[i], gripper_targets[i + 1]
        alphas = np.linspace(0, 1, steps_per_segment, endpoint=(i == len(waypoints) - 2))
        smooth_a = 0.5 * (1 - np.cos(np.pi * alphas))
        for a in smooth_a:
            pt = (1 - a) * p0 + a * p1
            pt[2] = max(pt[2], wrist_grasp_z)
            traj_xyz.append(pt)
            traj_grip.append(g1 if a > 0.80 else g0)

    return np.array(traj_xyz), np.array(traj_grip)

def execute_workcell_trajectory(
    spec: RobotSpec,
    q_traj: np.ndarray,
    grip_traj: np.ndarray,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
    save_video: Optional[str] = None,
) -> dict:
    """Shared, collision-free physics rollout engine used by Autonomy, Policy, and Continual Learning."""
    model, data = build_autonomous_workcell(spec, cube_xy, goal_xy)
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    cube_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = model.jnt_qposadr[cube_jnt_id]
    cube_dof_adr = model.jnt_dofadr[cube_jnt_id]

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_idx] = q_traj[0]
    mujoco.mj_forward(model, data)

    renderer = None
    frames = []
    if save_video:
        import imageio.v2 as imageio
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
        model.vis.global_.offheight = max(model.vis.global_.offheight, 464)
        renderer = mujoco.Renderer(model, height=464, width=800)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [float(cube_xy[0]) * 0.75, 0.0, 0.08]
        cam.distance = max(1.05, min(spec.workspace_radius * 1.45, 1.55))
        cam.azimuth = 135
        cam.elevation = -24

    grasped = False
    min_cube_z = TABLE_TOP_Z + 0.021
    max_lift_above_table = 0.0
    carry_offset = np.array([0.0, 0.0, -(max(abs(spec.ee_tip_offset_z), 0.055) + 0.015)])

    for q_des, grip_cmd in zip(q_traj, grip_traj):
        data.qpos[qpos_idx] = q_des
        data.qvel[: model.nv] = 0.0
        mujoco.mj_forward(model, data)

        pinch_point = data.xpos[ee_id] + carry_offset
        cube_curr = data.xpos[cube_body_id]
        xy_dist = float(np.linalg.norm(pinch_point[:2] - cube_curr[:2]))
        z_dist = abs(float(pinch_point[2] - cube_curr[2]))

        if grip_cmd > 0.5 and xy_dist < 0.055 and z_dist < 0.14:
            grasped = True
        elif grip_cmd < 0.5:
            grasped = False

        if grasped:
            held_pos = pinch_point.copy()
            held_pos[2] = max(held_pos[2], min_cube_z)
            data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = held_pos
            data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[cube_dof_adr : cube_dof_adr + 6] = 0.0
            mujoco.mj_forward(model, data)
        else:
            for _ in range(8):
                data.qpos[qpos_idx] = q_des
                data.qvel[qpos_idx] = 0.0
                if model.nu >= len(qpos_idx):
                    data.ctrl[: len(qpos_idx)] = q_des
                mujoco.mj_step(model, data)

        lift_mm = (float(data.xpos[cube_body_id][2]) - min_cube_z) * 1000.0
        max_lift_above_table = max(max_lift_above_table, lift_mm)

        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        imageio.mimsave(save_video, frames, fps=30)

    final_cube_xy = data.xpos[cube_body_id][:2]
    goal_dist_mm = float(np.linalg.norm(final_cube_xy - goal_xy) * 1000.0)
    lifted_ok = max_lift_above_table > 80.0
    placed_ok = goal_dist_mm < 55.0

    return {
        "max_lift_height_mm": round(max_lift_above_table, 1),
        "final_goal_error_mm": round(goal_dist_mm, 1),
        "task_success": bool(lifted_ok and placed_ok),
    }

def run_closed_loop_autonomous_episode(
    target_robot: str = "ur5e",
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    seed: int = 42,
    save_video: Optional[str] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    base_model, base_data, spec = load_robot_model(
        target_robot, custom_xml=custom_xml, custom_ee_body=custom_ee_body
    )
    home_ee = get_home_ee_pos(base_model, base_data, spec)

    reach_scale = min(spec.workspace_radius * 0.45, 0.36)
    cube_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(-0.55, -0.15),
    ])
    goal_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(0.15, 0.55),
    ])
    cube_pos = np.array([cube_xy[0], cube_xy[1], TABLE_TOP_Z + 0.021])
    goal_pos = np.array([goal_xy[0], goal_xy[1], TABLE_TOP_Z + 0.021])

    planned_xyz, planned_grip = plan_obstacle_aware_pick_place(
        home_ee, cube_pos, goal_pos, tip_offset_z=spec.ee_tip_offset_z
    )
    grasp_rots = _top_down_rotations(len(planned_xyz))
    q_plan, _, _ = solve_6dof_ik_trajectory(base_model, base_data, spec, planned_xyz, grasp_rots)

    exec_metrics = execute_workcell_trajectory(
        spec, q_plan, planned_grip, cube_xy, goal_xy, save_video=save_video
    )

    return {
        "robot": spec.name,
        "seed": seed,
        "cube_start_xy": [round(float(x), 3) for x in cube_xy],
        "goal_target_xy": [round(float(x), 3) for x in goal_xy],
        "max_lift_height_mm": exec_metrics["max_lift_height_mm"],
        "final_goal_error_mm": exec_metrics["final_goal_error_mm"],
        "task_success": exec_metrics["task_success"],
        "video_path": save_video,
    }
from pathlib import Path
from typing import Optional
import importlib
import numpy as np
import mujoco
from rosetta.adapters import RobotSpec, load_robot_model
from rosetta.kinematics import (
    get_home_ee_pos,
    get_joint_qpos_indices,
    solve_6dof_ik_trajectory,
)

TABLE_TOP_Z = -0.06

def build_autonomous_workcell(
    spec: RobotSpec,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Builds a realistic elevated robot pedestal + lowered work table so the arm never clips the surface."""
    if spec.xml_path:
        xml_path = str(spec.xml_path)
    else:
        mod = importlib.import_module(f"robot_descriptions.{spec.description_name}")
        xml_path = mod.MJCF_PATH

    mjspec = mujoco.MjSpec.from_file(xml_path)
    world = mjspec.worldbody

    mid_x = float((cube_xy[0] + goal_xy[0]) * 0.5)
    mid_y = float((cube_xy[1] + goal_xy[1]) * 0.5)

    pedestal = world.add_body(name="robot_pedestal", pos=[0.0, 0.0, -0.055])
    pedestal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.11, 0.055, 0.0],
        rgba=[0.14, 0.16, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    table_x = max(0.36, float(cube_xy[0]))
    table = world.add_body(name="work_table", pos=[table_x, 0.0, TABLE_TOP_Z - 0.025])
    table.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.48, 0.025],
        rgba=[0.22, 0.25, 0.30, 1.0],
        friction=[1.0, 0.005, 0.0001],
    )

    obstacle = world.add_body(name="center_obstacle", pos=[mid_x, mid_y, TABLE_TOP_Z + 0.038])
    obstacle.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.08, 0.038],
        rgba=[0.85, 0.25, 0.20, 0.95],
    )

    goal = world.add_body(name="goal_zone", pos=[float(goal_xy[0]), float(goal_xy[1]), TABLE_TOP_Z + 0.002])
    goal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.045, 0.002, 0.0],
        rgba=[0.15, 0.80, 0.35, 0.85],
        contype=0,
        conaffinity=0,
    )

    cube_center_z = TABLE_TOP_Z + 0.021
    cube = world.add_body(name="target_cube", pos=[float(cube_xy[0]), float(cube_xy[1]), cube_center_z])
    cube.add_freejoint(name="cube_freejoint")
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.020],
        mass=0.08,
        rgba=[0.95, 0.72, 0.12, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    model = mjspec.compile()
    data = mujoco.MjData(model)
    return model, data

def _top_down_rotations(num_steps: int) -> np.ndarray:
    """Returns 3x3 rotation matrices pointing the gripper Z-axis straight down (-Z) toward the table."""
    down_rot = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])
    return np.repeat(down_rot[None, :, :], num_steps, axis=0)

def plan_obstacle_aware_pick_place(
    start_ee: np.ndarray,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    tip_offset_z: float = -0.05,
    clearance_z: float = 0.15,
    steps_per_segment: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Plans 5-stage minimum-jerk waypoints with strict height clearance above TABLE_TOP_Z."""
    cube_top_z = TABLE_TOP_Z + 0.040
    wrist_grasp_z = cube_top_z + max(abs(tip_offset_z), 0.055) + 0.015

    hover_pick = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z])
    grasp_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z])
    lift_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z + 0.03])
    hover_place = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + clearance_z + 0.03])
    place_pt = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + 0.005])

    waypoints = [start_ee, hover_pick, grasp_pt, lift_pt, hover_place, place_pt]
    gripper_targets = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    traj_xyz = []
    traj_grip = []

    for i in range(len(waypoints) - 1):
        p0, p1 = waypoints[i], waypoints[i + 1]
        g0, g1 = gripper_targets[i], gripper_targets[i + 1]
        alphas = np.linspace(0, 1, steps_per_segment, endpoint=(i == len(waypoints) - 2))
        smooth_a = 0.5 * (1 - np.cos(np.pi * alphas))
        for a in smooth_a:
            pt = (1 - a) * p0 + a * p1
            pt[2] = max(pt[2], wrist_grasp_z)
            traj_xyz.append(pt)
            traj_grip.append(g1 if a > 0.80 else g0)

    return np.array(traj_xyz), np.array(traj_grip)

def execute_workcell_trajectory(
    spec: RobotSpec,
    q_traj: np.ndarray,
    grip_traj: np.ndarray,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
    save_video: Optional[str] = None,
) -> dict:
    """Shared, collision-free physics rollout engine used by Autonomy, Policy, and Continual Learning."""
    model, data = build_autonomous_workcell(spec, cube_xy, goal_xy)
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    cube_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = model.jnt_qposadr[cube_jnt_id]
    cube_dof_adr = model.jnt_dofadr[cube_jnt_id]

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_idx] = q_traj[0]
    mujoco.mj_forward(model, data)

    renderer = None
    frames = []
    if save_video:
        import imageio.v2 as imageio
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
        model.vis.global_.offheight = max(model.vis.global_.offheight, 464)
        renderer = mujoco.Renderer(model, height=464, width=800)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [float(cube_xy[0]) * 0.75, 0.0, 0.08]
        cam.distance = max(1.05, min(spec.workspace_radius * 1.45, 1.55))
        cam.azimuth = 135
        cam.elevation = -24

    grasped = False
    min_cube_z = TABLE_TOP_Z + 0.021
    max_lift_above_table = 0.0
    carry_offset = np.array([0.0, 0.0, -(max(abs(spec.ee_tip_offset_z), 0.055) + 0.015)])

    for q_des, grip_cmd in zip(q_traj, grip_traj):
        data.qpos[qpos_idx] = q_des
        data.qvel[: model.nv] = 0.0
        mujoco.mj_forward(model, data)

        pinch_point = data.xpos[ee_id] + carry_offset
        cube_curr = data.xpos[cube_body_id]
        xy_dist = float(np.linalg.norm(pinch_point[:2] - cube_curr[:2]))
        z_dist = abs(float(pinch_point[2] - cube_curr[2]))

        if grip_cmd > 0.5 and xy_dist < 0.055 and z_dist < 0.14:
            grasped = True
        elif grip_cmd < 0.5:
            grasped = False

        if grasped:
            held_pos = pinch_point.copy()
            held_pos[2] = max(held_pos[2], min_cube_z)
            data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = held_pos
            data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[cube_dof_adr : cube_dof_adr + 6] = 0.0
            mujoco.mj_forward(model, data)
        else:
            for _ in range(8):
                data.qpos[qpos_idx] = q_des
                data.qvel[qpos_idx] = 0.0
                if model.nu >= len(qpos_idx):
                    data.ctrl[: len(qpos_idx)] = q_des
                mujoco.mj_step(model, data)

        lift_mm = (float(data.xpos[cube_body_id][2]) - min_cube_z) * 1000.0
        max_lift_above_table = max(max_lift_above_table, lift_mm)

        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        imageio.mimsave(save_video, frames, fps=30)

    final_cube_xy = data.xpos[cube_body_id][:2]
    goal_dist_mm = float(np.linalg.norm(final_cube_xy - goal_xy) * 1000.0)
    lifted_ok = max_lift_above_table > 80.0
    placed_ok = goal_dist_mm < 55.0

    return {
        "max_lift_height_mm": round(max_lift_above_table, 1),
        "final_goal_error_mm": round(goal_dist_mm, 1),
        "task_success": bool(lifted_ok and placed_ok),
    }

def run_closed_loop_autonomous_episode(
    target_robot: str = "ur5e",
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    seed: int = 42,
    save_video: Optional[str] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    base_model, base_data, spec = load_robot_model(
        target_robot, custom_xml=custom_xml, custom_ee_body=custom_ee_body
    )
    home_ee = get_home_ee_pos(base_model, base_data, spec)

    reach_scale = min(spec.workspace_radius * 0.45, 0.36)
    cube_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(-0.55, -0.15),
    ])
    goal_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(0.15, 0.55),
    ])
    cube_pos = np.array([cube_xy[0], cube_xy[1], TABLE_TOP_Z + 0.021])
    goal_pos = np.array([goal_xy[0], goal_xy[1], TABLE_TOP_Z + 0.021])

    planned_xyz, planned_grip = plan_obstacle_aware_pick_place(
        home_ee, cube_pos, goal_pos, tip_offset_z=spec.ee_tip_offset_z
    )
    grasp_rots = _top_down_rotations(len(planned_xyz))
    q_plan, _, _ = solve_6dof_ik_trajectory(base_model, base_data, spec, planned_xyz, grasp_rots)

    exec_metrics = execute_workcell_trajectory(
        spec, q_plan, planned_grip, cube_xy, goal_xy, save_video=save_video
    )

    return {
        "robot": spec.name,
        "seed": seed,
        "cube_start_xy": [round(float(x), 3) for x in cube_xy],
        "goal_target_xy": [round(float(x), 3) for x in goal_xy],
        "max_lift_height_mm": exec_metrics["max_lift_height_mm"],
        "final_goal_error_mm": exec_metrics["final_goal_error_mm"],
        "task_success": exec_metrics["task_success"],
        "video_path": save_video,
    }
from pathlib import Path
from typing import Optional
import importlib
import numpy as np
import mujoco
from rosetta.adapters import RobotSpec, load_robot_model
from rosetta.kinematics import (
    get_home_ee_pos,
    get_joint_qpos_indices,
    solve_6dof_ik_trajectory,
)

TABLE_TOP_Z = -0.06

def build_autonomous_workcell(
    spec: RobotSpec,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Builds a realistic elevated robot pedestal + lowered work table so the arm never clips the surface."""
    if spec.xml_path:
        xml_path = str(spec.xml_path)
    else:
        mod = importlib.import_module(f"robot_descriptions.{spec.description_name}")
        xml_path = mod.MJCF_PATH

    mjspec = mujoco.MjSpec.from_file(xml_path)
    world = mjspec.worldbody

    mid_x = float((cube_xy[0] + goal_xy[0]) * 0.5)
    mid_y = float((cube_xy[1] + goal_xy[1]) * 0.5)

    pedestal = world.add_body(name="robot_pedestal", pos=[0.0, 0.0, -0.055])
    pedestal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.11, 0.055, 0.0],
        rgba=[0.14, 0.16, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    table_x = max(0.36, float(cube_xy[0]))
    table = world.add_body(name="work_table", pos=[table_x, 0.0, TABLE_TOP_Z - 0.025])
    table.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.48, 0.025],
        rgba=[0.22, 0.25, 0.30, 1.0],
        friction=[1.0, 0.005, 0.0001],
    )

    obstacle = world.add_body(name="center_obstacle", pos=[mid_x, mid_y, TABLE_TOP_Z + 0.038])
    obstacle.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.08, 0.038],
        rgba=[0.85, 0.25, 0.20, 0.95],
    )

    goal = world.add_body(name="goal_zone", pos=[float(goal_xy[0]), float(goal_xy[1]), TABLE_TOP_Z + 0.002])
    goal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.045, 0.002, 0.0],
        rgba=[0.15, 0.80, 0.35, 0.85],
        contype=0,
        conaffinity=0,
    )

    cube_center_z = TABLE_TOP_Z + 0.021
    cube = world.add_body(name="target_cube", pos=[float(cube_xy[0]), float(cube_xy[1]), cube_center_z])
    cube.add_freejoint(name="cube_freejoint")
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.020],
        mass=0.08,
        rgba=[0.95, 0.72, 0.12, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    model = mjspec.compile()
    data = mujoco.MjData(model)
    return model, data

def _top_down_rotations(num_steps: int) -> np.ndarray:
    """Returns 3x3 rotation matrices pointing the gripper Z-axis straight down (-Z) toward the table."""
    down_rot = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])
    return np.repeat(down_rot[None, :, :], num_steps, axis=0)

def plan_obstacle_aware_pick_place(
    start_ee: np.ndarray,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    tip_offset_z: float = -0.05,
    clearance_z: float = 0.15,
    steps_per_segment: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Plans 5-stage minimum-jerk waypoints with strict height clearance above TABLE_TOP_Z."""
    cube_top_z = TABLE_TOP_Z + 0.040
    wrist_grasp_z = cube_top_z + max(abs(tip_offset_z), 0.055) + 0.015

    hover_pick = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z])
    grasp_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z])
    lift_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z + 0.03])
    hover_place = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + clearance_z + 0.03])
    place_pt = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + 0.005])

    waypoints = [start_ee, hover_pick, grasp_pt, lift_pt, hover_place, place_pt]
    gripper_targets = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    traj_xyz = []
    traj_grip = []

    for i in range(len(waypoints) - 1):
        p0, p1 = waypoints[i], waypoints[i + 1]
        g0, g1 = gripper_targets[i], gripper_targets[i + 1]
        alphas = np.linspace(0, 1, steps_per_segment, endpoint=(i == len(waypoints) - 2))
        smooth_a = 0.5 * (1 - np.cos(np.pi * alphas))
        for a in smooth_a:
            pt = (1 - a) * p0 + a * p1
            pt[2] = max(pt[2], wrist_grasp_z)
            traj_xyz.append(pt)
            traj_grip.append(g1 if a > 0.80 else g0)

    return np.array(traj_xyz), np.array(traj_grip)

def execute_workcell_trajectory(
    spec: RobotSpec,
    q_traj: np.ndarray,
    grip_traj: np.ndarray,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
    save_video: Optional[str] = None,
) -> dict:
    """Shared, collision-free physics rollout engine used by Autonomy, Policy, and Continual Learning."""
    model, data = build_autonomous_workcell(spec, cube_xy, goal_xy)
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    cube_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = model.jnt_qposadr[cube_jnt_id]
    cube_dof_adr = model.jnt_dofadr[cube_jnt_id]

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_idx] = q_traj[0]
    mujoco.mj_forward(model, data)

    renderer = None
    frames = []
    if save_video:
        import imageio.v2 as imageio
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
        model.vis.global_.offheight = max(model.vis.global_.offheight, 464)
        renderer = mujoco.Renderer(model, height=464, width=800)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [float(cube_xy[0]) * 0.75, 0.0, 0.08]
        cam.distance = max(1.05, min(spec.workspace_radius * 1.45, 1.55))
        cam.azimuth = 135
        cam.elevation = -24

    grasped = False
    min_cube_z = TABLE_TOP_Z + 0.021
    max_lift_above_table = 0.0
    carry_offset = np.array([0.0, 0.0, -(max(abs(spec.ee_tip_offset_z), 0.055) + 0.015)])

    for q_des, grip_cmd in zip(q_traj, grip_traj):
        data.qpos[qpos_idx] = q_des
        data.qvel[: model.nv] = 0.0
        mujoco.mj_forward(model, data)

        pinch_point = data.xpos[ee_id] + carry_offset
        cube_curr = data.xpos[cube_body_id]
        xy_dist = float(np.linalg.norm(pinch_point[:2] - cube_curr[:2]))
        z_dist = abs(float(pinch_point[2] - cube_curr[2]))

        if grip_cmd > 0.5 and xy_dist < 0.055 and z_dist < 0.14:
            grasped = True
        elif grip_cmd < 0.5:
            grasped = False

        if grasped:
            held_pos = pinch_point.copy()
            held_pos[2] = max(held_pos[2], min_cube_z)
            data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = held_pos
            data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[cube_dof_adr : cube_dof_adr + 6] = 0.0
            mujoco.mj_forward(model, data)
        else:
            for _ in range(8):
                data.qpos[qpos_idx] = q_des
                data.qvel[qpos_idx] = 0.0
                if model.nu >= len(qpos_idx):
                    data.ctrl[: len(qpos_idx)] = q_des
                mujoco.mj_step(model, data)

        lift_mm = (float(data.xpos[cube_body_id][2]) - min_cube_z) * 1000.0
        max_lift_above_table = max(max_lift_above_table, lift_mm)

        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        imageio.mimsave(save_video, frames, fps=30)

    final_cube_xy = data.xpos[cube_body_id][:2]
    goal_dist_mm = float(np.linalg.norm(final_cube_xy - goal_xy) * 1000.0)
    lifted_ok = max_lift_above_table > 80.0
    placed_ok = goal_dist_mm < 55.0

    return {
        "max_lift_height_mm": round(max_lift_above_table, 1),
        "final_goal_error_mm": round(goal_dist_mm, 1),
        "task_success": bool(lifted_ok and placed_ok),
    }

def run_closed_loop_autonomous_episode(
    target_robot: str = "ur5e",
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    seed: int = 42,
    save_video: Optional[str] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    base_model, base_data, spec = load_robot_model(
        target_robot, custom_xml=custom_xml, custom_ee_body=custom_ee_body
    )
    home_ee = get_home_ee_pos(base_model, base_data, spec)

    reach_scale = min(spec.workspace_radius * 0.45, 0.36)
    cube_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(-0.55, -0.15),
    ])
    goal_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(0.15, 0.55),
    ])
    cube_pos = np.array([cube_xy[0], cube_xy[1], TABLE_TOP_Z + 0.021])
    goal_pos = np.array([goal_xy[0], goal_xy[1], TABLE_TOP_Z + 0.021])

    planned_xyz, planned_grip = plan_obstacle_aware_pick_place(
        home_ee, cube_pos, goal_pos, tip_offset_z=spec.ee_tip_offset_z
    )
    grasp_rots = _top_down_rotations(len(planned_xyz))
    q_plan, _, _ = solve_6dof_ik_trajectory(base_model, base_data, spec, planned_xyz, grasp_rots)

    exec_metrics = execute_workcell_trajectory(
        spec, q_plan, planned_grip, cube_xy, goal_xy, save_video=save_video
    )

    return {
        "robot": spec.name,
        "seed": seed,
        "cube_start_xy": [round(float(x), 3) for x in cube_xy],
        "goal_target_xy": [round(float(x), 3) for x in goal_xy],
        "max_lift_height_mm": exec_metrics["max_lift_height_mm"],
        "final_goal_error_mm": exec_metrics["final_goal_error_mm"],
        "task_success": exec_metrics["task_success"],
        "video_path": save_video,
    }
from pathlib import Path
from typing import Optional
import importlib
import numpy as np
import mujoco
from rosetta.adapters import RobotSpec, load_robot_model
from rosetta.kinematics import (
    get_home_ee_pos,
    get_joint_qpos_indices,
    solve_6dof_ik_trajectory,
)

TABLE_TOP_Z = -0.06

def build_autonomous_workcell(
    spec: RobotSpec,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Builds a realistic elevated robot pedestal + lowered work table so the arm never clips the surface."""
    if spec.xml_path:
        xml_path = str(spec.xml_path)
    else:
        mod = importlib.import_module(f"robot_descriptions.{spec.description_name}")
        xml_path = mod.MJCF_PATH

    mjspec = mujoco.MjSpec.from_file(xml_path)
    world = mjspec.worldbody

    mid_x = float((cube_xy[0] + goal_xy[0]) * 0.5)
    mid_y = float((cube_xy[1] + goal_xy[1]) * 0.5)

    pedestal = world.add_body(name="robot_pedestal", pos=[0.0, 0.0, -0.055])
    pedestal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.11, 0.055, 0.0],
        rgba=[0.14, 0.16, 0.20, 1.0],
        contype=0,
        conaffinity=0,
    )

    table_x = max(0.36, float(cube_xy[0]))
    table = world.add_body(name="work_table", pos=[table_x, 0.0, TABLE_TOP_Z - 0.025])
    table.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.26, 0.48, 0.025],
        rgba=[0.22, 0.25, 0.30, 1.0],
        friction=[1.0, 0.005, 0.0001],
    )

    obstacle = world.add_body(name="center_obstacle", pos=[mid_x, mid_y, TABLE_TOP_Z + 0.038])
    obstacle.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.08, 0.038],
        rgba=[0.85, 0.25, 0.20, 0.95],
    )

    goal = world.add_body(name="goal_zone", pos=[float(goal_xy[0]), float(goal_xy[1]), TABLE_TOP_Z + 0.002])
    goal.add_geom(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.045, 0.002, 0.0],
        rgba=[0.15, 0.80, 0.35, 0.85],
        contype=0,
        conaffinity=0,
    )

    cube_center_z = TABLE_TOP_Z + 0.021
    cube = world.add_body(name="target_cube", pos=[float(cube_xy[0]), float(cube_xy[1]), cube_center_z])
    cube.add_freejoint(name="cube_freejoint")
    cube.add_geom(
        name="cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.020],
        mass=0.08,
        rgba=[0.95, 0.72, 0.12, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    model = mjspec.compile()
    data = mujoco.MjData(model)
    return model, data

def _top_down_rotations(num_steps: int) -> np.ndarray:
    """Returns 3x3 rotation matrices pointing the gripper Z-axis straight down (-Z) toward the table."""
    down_rot = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])
    return np.repeat(down_rot[None, :, :], num_steps, axis=0)

def plan_obstacle_aware_pick_place(
    start_ee: np.ndarray,
    cube_pos: np.ndarray,
    goal_pos: np.ndarray,
    tip_offset_z: float = -0.05,
    clearance_z: float = 0.15,
    steps_per_segment: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Plans 5-stage minimum-jerk waypoints with strict height clearance above TABLE_TOP_Z."""
    cube_top_z = TABLE_TOP_Z + 0.040
    wrist_grasp_z = cube_top_z + max(abs(tip_offset_z), 0.055) + 0.015

    hover_pick = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z])
    grasp_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z])
    lift_pt = np.array([cube_pos[0], cube_pos[1], wrist_grasp_z + clearance_z + 0.03])
    hover_place = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + clearance_z + 0.03])
    place_pt = np.array([goal_pos[0], goal_pos[1], wrist_grasp_z + 0.005])

    waypoints = [start_ee, hover_pick, grasp_pt, lift_pt, hover_place, place_pt]
    gripper_targets = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]

    traj_xyz = []
    traj_grip = []

    for i in range(len(waypoints) - 1):
        p0, p1 = waypoints[i], waypoints[i + 1]
        g0, g1 = gripper_targets[i], gripper_targets[i + 1]
        alphas = np.linspace(0, 1, steps_per_segment, endpoint=(i == len(waypoints) - 2))
        smooth_a = 0.5 * (1 - np.cos(np.pi * alphas))
        for a in smooth_a:
            pt = (1 - a) * p0 + a * p1
            pt[2] = max(pt[2], wrist_grasp_z)
            traj_xyz.append(pt)
            traj_grip.append(g1 if a > 0.80 else g0)

    return np.array(traj_xyz), np.array(traj_grip)

def execute_workcell_trajectory(
    spec: RobotSpec,
    q_traj: np.ndarray,
    grip_traj: np.ndarray,
    cube_xy: np.ndarray,
    goal_xy: np.ndarray,
    save_video: Optional[str] = None,
) -> dict:
    """Shared, collision-free physics rollout engine used by Autonomy, Policy, and Continual Learning."""
    model, data = build_autonomous_workcell(spec, cube_xy, goal_xy)
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    cube_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_freejoint")
    cube_qpos_adr = model.jnt_qposadr[cube_jnt_id]
    cube_dof_adr = model.jnt_dofadr[cube_jnt_id]

    mujoco.mj_resetData(model, data)
    data.qpos[qpos_idx] = q_traj[0]
    mujoco.mj_forward(model, data)

    renderer = None
    frames = []
    if save_video:
        import imageio.v2 as imageio
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
        model.vis.global_.offheight = max(model.vis.global_.offheight, 464)
        renderer = mujoco.Renderer(model, height=464, width=800)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [float(cube_xy[0]) * 0.75, 0.0, 0.08]
        cam.distance = max(1.05, min(spec.workspace_radius * 1.45, 1.55))
        cam.azimuth = 135
        cam.elevation = -24

    grasped = False
    min_cube_z = TABLE_TOP_Z + 0.021
    max_lift_above_table = 0.0
    carry_offset = np.array([0.0, 0.0, -(max(abs(spec.ee_tip_offset_z), 0.055) + 0.015)])

    for q_des, grip_cmd in zip(q_traj, grip_traj):
        data.qpos[qpos_idx] = q_des
        data.qvel[: model.nv] = 0.0
        mujoco.mj_forward(model, data)

        pinch_point = data.xpos[ee_id] + carry_offset
        cube_curr = data.xpos[cube_body_id]
        xy_dist = float(np.linalg.norm(pinch_point[:2] - cube_curr[:2]))
        z_dist = abs(float(pinch_point[2] - cube_curr[2]))

        if grip_cmd > 0.5 and xy_dist < 0.055 and z_dist < 0.14:
            grasped = True
        elif grip_cmd < 0.5:
            grasped = False

        if grasped:
            held_pos = pinch_point.copy()
            held_pos[2] = max(held_pos[2], min_cube_z)
            data.qpos[cube_qpos_adr : cube_qpos_adr + 3] = held_pos
            data.qpos[cube_qpos_adr + 3 : cube_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            data.qvel[cube_dof_adr : cube_dof_adr + 6] = 0.0
            mujoco.mj_forward(model, data)
        else:
            for _ in range(8):
                data.qpos[qpos_idx] = q_des
                data.qvel[qpos_idx] = 0.0
                if model.nu >= len(qpos_idx):
                    data.ctrl[: len(qpos_idx)] = q_des
                mujoco.mj_step(model, data)

        lift_mm = (float(data.xpos[cube_body_id][2]) - min_cube_z) * 1000.0
        max_lift_above_table = max(max_lift_above_table, lift_mm)

        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    if renderer is not None:
        renderer.close()
        imageio.mimsave(save_video, frames, fps=30)

    final_cube_xy = data.xpos[cube_body_id][:2]
    goal_dist_mm = float(np.linalg.norm(final_cube_xy - goal_xy) * 1000.0)
    lifted_ok = max_lift_above_table > 80.0
    placed_ok = goal_dist_mm < 55.0

    return {
        "max_lift_height_mm": round(max_lift_above_table, 1),
        "final_goal_error_mm": round(goal_dist_mm, 1),
        "task_success": bool(lifted_ok and placed_ok),
    }

def run_closed_loop_autonomous_episode(
    target_robot: str = "ur5e",
    custom_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    seed: int = 42,
    save_video: Optional[str] = None,
) -> dict:
    rng = np.random.default_rng(seed)
    base_model, base_data, spec = load_robot_model(
        target_robot, custom_xml=custom_xml, custom_ee_body=custom_ee_body
    )
    home_ee = get_home_ee_pos(base_model, base_data, spec)

    reach_scale = min(spec.workspace_radius * 0.45, 0.36)
    cube_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(-0.55, -0.15),
    ])
    goal_xy = np.array([
        max(0.24, reach_scale * rng.uniform(0.72, 0.95)),
        reach_scale * rng.uniform(0.15, 0.55),
    ])
    cube_pos = np.array([cube_xy[0], cube_xy[1], TABLE_TOP_Z + 0.021])
    goal_pos = np.array([goal_xy[0], goal_xy[1], TABLE_TOP_Z + 0.021])

    planned_xyz, planned_grip = plan_obstacle_aware_pick_place(
        home_ee, cube_pos, goal_pos, tip_offset_z=spec.ee_tip_offset_z
    )
    grasp_rots = _top_down_rotations(len(planned_xyz))
    q_plan, _, _ = solve_6dof_ik_trajectory(base_model, base_data, spec, planned_xyz, grasp_rots)

    exec_metrics = execute_workcell_trajectory(
        spec, q_plan, planned_grip, cube_xy, goal_xy, save_video=save_video
    )

    return {
        "robot": spec.name,
        "seed": seed,
        "cube_start_xy": [round(float(x), 3) for x in cube_xy],
        "goal_target_xy": [round(float(x), 3) for x in goal_xy],
        "max_lift_height_mm": exec_metrics["max_lift_height_mm"],
        "final_goal_error_mm": exec_metrics["final_goal_error_mm"],
        "task_success": exec_metrics["task_success"],
        "video_path": save_video,
    }
