import io
from pathlib import Path
import time
import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image
from rosetta.adapters import RobotSpec, load_robot_model
from rosetta.kinematics import get_joint_qpos_indices

def verify_trajectory_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
    pos_errors: np.ndarray,
    rot_errors: np.ndarray,
    fps: float = 30.0,
    max_pos_err_mm: float = 25.0,
    max_joint_vel_rad_s: float = 6.0,
) -> dict:
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    self_collisions = 0

    for q in joint_trajectory:
        if len(qpos_idx) > 0 and joint_trajectory.shape[1] == len(qpos_idx):
            data.qpos[qpos_idx] = q
        mujoco.mj_forward(model, data)
        mujoco.mj_kinematics(model, data)
        for c_idx in range(data.ncon):
            contact = data.contact[c_idx]
            g1, g2 = contact.geom1, contact.geom2
            b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
            if b1 > 0 and b2 > 0 and abs(b1 - b2) > 1:
                if contact.dist < -0.005:
                    self_collisions += 1

    if len(joint_trajectory) > 2 and joint_trajectory.shape[1] > 0:
        dt = 1.0 / fps
        velocities = np.abs(np.diff(joint_trajectory[1:], axis=0)) / dt
        peak_vel = float(np.max(velocities)) if velocities.size > 0 else 0.0
    else:
        peak_vel = 0.0

    mean_pos_mm = float(np.mean(pos_errors) * 1000.0) if len(pos_errors) > 0 else 0.0
    mean_rot_deg = float(np.mean(rot_errors)) if len(rot_errors) > 0 else 0.0

    reasons = []
    if mean_pos_mm > max_pos_err_mm:
        reasons.append(f"Pos err {mean_pos_mm:.1f}mm > {max_pos_err_mm}mm")
    if peak_vel > max_joint_vel_rad_s:
        reasons.append(f"Peak vel {peak_vel:.1f} > {max_joint_vel_rad_s} rad/s")
    if self_collisions > 0:
        reasons.append(f"{self_collisions} self-collisions")

    return {
        "mean_pos_error_mm": round(mean_pos_mm, 2),
        "mean_rot_error_deg": round(mean_rot_deg, 2),
        "peak_joint_vel_rad_s": round(peak_vel, 2),
        "self_collisions": self_collisions,
        "passed": len(reasons) == 0,
        "failure_reasons": reasons,
    }

def _encode_png_bytes(rgb_array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format="PNG")
    return buf.getvalue()

def render_dataset_camera_views(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
    width: int = 320,
    height: int = 240,
) -> tuple[list[bytes], list[bytes]]:
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(model, height=height, width=width)

    top_cam = mujoco.MjvCamera()
    top_cam.lookat[:] = [0.25, 0.0, 0.15]
    top_cam.distance = max(0.85, spec.workspace_radius * 1.3)
    top_cam.azimuth = 90
    top_cam.elevation = -75

    side_cam = mujoco.MjvCamera()
    side_cam.lookat[:] = [0.25, 0.0, 0.25]
    side_cam.distance = max(0.95, spec.workspace_radius * 1.4)
    side_cam.azimuth = 135
    side_cam.elevation = -20

    top_frames, side_frames = [], []
    for q in joint_trajectory:
        data.qpos[qpos_idx] = q
        mujoco.mj_forward(model, data)
        mujoco.mj_kinematics(model, data)
        renderer.update_scene(data, camera=top_cam)
        top_frames.append(_encode_png_bytes(renderer.render()))
        renderer.update_scene(data, camera=side_cam)
        side_frames.append(_encode_png_bytes(renderer.render()))

    renderer.close()
    return top_frames, side_frames

def render_side_by_side_video(
    src_spec: RobotSpec,
    tgt_spec: RobotSpec,
    src_traj: np.ndarray,
    tgt_traj: np.ndarray,
    output_path: str,
    fps: int = 30,
) -> str:
    src_model, src_data, _ = load_robot_model(src_spec.name)
    tgt_model, tgt_data, _ = load_robot_model(
        tgt_spec.name,
        custom_xml=Path(tgt_spec.xml_path) if tgt_spec.xml_path else None,
        custom_ee_body=tgt_spec.ee_body_name,
    )

    src_idx = get_joint_qpos_indices(src_model, src_spec.joint_names)
    tgt_idx = get_joint_qpos_indices(tgt_model, tgt_spec.joint_names)

    w, h = 640, 480
    src_model.vis.global_.offwidth = max(src_model.vis.global_.offwidth, w)
    src_model.vis.global_.offheight = max(src_model.vis.global_.offheight, h)
    tgt_model.vis.global_.offwidth = max(tgt_model.vis.global_.offwidth, w)
    tgt_model.vis.global_.offheight = max(tgt_model.vis.global_.offheight, h)

    src_ren = mujoco.Renderer(src_model, height=h, width=w)
    tgt_ren = mujoco.Renderer(tgt_model, height=h, width=w)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.25, 0.0, 0.25]
    cam.distance = 1.4
    cam.azimuth = 135
    cam.elevation = -22

    frames = []
    steps = min(len(src_traj), len(tgt_traj))
    for i in range(steps):
        src_data.qpos[src_idx] = src_traj[i]
        mujoco.mj_forward(src_model, src_data)
        mujoco.mj_kinematics(src_model, src_data)
        src_ren.update_scene(src_data, camera=cam)
        img_l = src_ren.render()

        tgt_data.qpos[tgt_idx] = tgt_traj[i]
        mujoco.mj_forward(tgt_model, tgt_data)
        mujoco.mj_kinematics(tgt_model, tgt_data)
        tgt_ren.update_scene(tgt_data, camera=cam)
        img_r = tgt_ren.render()

        frames.append(np.hstack([img_l, img_r]))

    src_ren.close()
    tgt_ren.close()
    imageio.mimsave(output_path, frames, fps=fps)
    return output_path

def launch_side_by_side_replay(
    src_spec: RobotSpec,
    tgt_spec: RobotSpec,
    src_traj: np.ndarray,
    tgt_traj: np.ndarray,
    fps: int = 30,
) -> None:
    import mujoco.viewer
    tgt_model, tgt_data, _ = load_robot_model(
        tgt_spec.name,
        custom_xml=Path(tgt_spec.xml_path) if tgt_spec.xml_path else None,
        custom_ee_body=tgt_spec.ee_body_name,
    )
    tgt_idx = get_joint_qpos_indices(tgt_model, tgt_spec.joint_names)
    with mujoco.viewer.launch_passive(tgt_model, tgt_data) as viewer:
        while viewer.is_running():
            for q in tgt_traj:
                if not viewer.is_running():
                    break
                tgt_data.qpos[tgt_idx] = q
                mujoco.mj_forward(tgt_model, tgt_data)
                mujoco.mj_kinematics(tgt_model, tgt_data)
                viewer.sync()
                time.sleep(1.0 / fps)
