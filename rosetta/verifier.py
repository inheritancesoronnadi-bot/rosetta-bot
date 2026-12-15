import importlib
import time
import numpy as np
import mujoco
import mujoco.viewer
from rosetta.adapters import RobotSpec
from rosetta.kinematics import get_joint_qpos_indices

def verify_trajectory_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
    pos_errors: np.ndarray,
    rot_errors: np.ndarray,
    fps: float = 30.0,
    max_mean_pos_err_m: float = 0.015,
    max_peak_pos_err_m: float = 0.035,
    max_joint_vel_rad_s: float = 5.0,
) -> dict:
    """Audits tracking accuracy, true non-adjacent self-collisions, and motor velocity safety limits."""
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    self_collisions = 0

    for q in joint_trajectory:
        data.qpos[qpos_idx] = q
        mujoco.mj_step1(model, data)
        for c_idx in range(data.ncon):
            contact = data.contact[c_idx]
            body1 = model.geom_bodyid[contact.geom1]
            body2 = model.geom_bodyid[contact.geom2]
            if body1 > 1 and body2 > 1 and abs(body1 - body2) > 2:
                self_collisions += 1

    if len(joint_trajectory) > 2 and joint_trajectory.shape[1] > 0:
        dt = 1.0 / fps
        velocities = np.abs(np.diff(joint_trajectory[1:], axis=0)) / dt
        peak_vel = float(np.max(velocities)) if velocities.size > 0 else 0.0
    else:
        peak_vel = 0.0


    mean_pos_err = float(np.mean(pos_errors))
    peak_pos_err = float(np.max(pos_errors))
    mean_rot_err = float(np.mean(rot_errors))

    failure_reasons = []
    if mean_pos_err > max_mean_pos_err_m:
        failure_reasons.append(f"Mean pos error {mean_pos_err*1000:.1f}mm > {max_mean_pos_err_m*1000:.1f}mm")
    if peak_pos_err > max_peak_pos_err_m:
        failure_reasons.append(f"Peak pos error {peak_pos_err*1000:.1f}mm > {max_peak_pos_err_m*1000:.1f}mm")
    if self_collisions > 0:
        failure_reasons.append(f"Detected {self_collisions} self-collision frames")
    if peak_vel > max_joint_vel_rad_s:
        failure_reasons.append(f"Unsafe joint jump ({peak_vel:.2f} rad/s > {max_joint_vel_rad_s} rad/s)")

    return {
        "passed": len(failure_reasons) == 0,
        "mean_pos_error_mm": round(mean_pos_err * 1000, 2),
        "peak_pos_error_mm": round(peak_pos_err * 1000, 2),
        "mean_rot_error_deg": round(np.degrees(mean_rot_err), 2),
        "peak_joint_vel_rad_s": round(peak_vel, 2),
        "self_collisions": self_collisions,
        "failure_reasons": failure_reasons,
    }

def _get_mjcf_path(spec: RobotSpec) -> str:
    if spec.xml_path:
        return spec.xml_path
    mod = importlib.import_module(f"robot_descriptions.{spec.description_name}")
    return str(mod.MJCF_PATH)

def _build_side_by_side_scene(src_spec: RobotSpec, tgt_spec: RobotSpec) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Attaches Source Robot (Left) and Target Robot (Right) into one MuJoCo world."""
    src_xml = _get_mjcf_path(src_spec)
    tgt_xml = _get_mjcf_path(tgt_spec)

    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, -9.81]

    floor = spec.worldbody.add_geom()
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3, 3, 0.1]
    floor.rgba = [0.22, 0.24, 0.28, 1.0]

    light = spec.worldbody.add_light()
    light.pos = [0, -1.5, 2.5]
    light.dir = [0, 0.5, -1]

    src_child = mujoco.MjSpec.from_file(src_xml)
    src_frame = spec.worldbody.add_frame()
    src_frame.pos = [0.0, -0.65, 0.0]
    spec.attach(src_child, prefix="src_", frame=src_frame)

    tgt_child = mujoco.MjSpec.from_file(tgt_xml)
    tgt_frame = spec.worldbody.add_frame()
    tgt_frame.pos = [0.0, 0.65, 0.0]
    spec.attach(tgt_child, prefix="tgt_", frame=tgt_frame)

    model = spec.compile()
    data = mujoco.MjData(model)
    return model, data

def launch_side_by_side_replay(
    src_spec: RobotSpec,
    tgt_spec: RobotSpec,
    src_trajectory: np.ndarray,
    tgt_trajectory: np.ndarray,
    fps: int = 30,
) -> None:
    """Opens a 3D MuJoCo window showing Source Robot (Left) and Target Robot (Right) moving in sync."""
    model, data = _build_side_by_side_scene(src_spec, tgt_spec)

    src_qpos_idx = get_joint_qpos_indices(model, [f"src_{j}" for j in src_spec.joint_names])
    tgt_qpos_idx = get_joint_qpos_indices(model, [f"tgt_{j}" for j in tgt_spec.joint_names])

    dt = 1.0 / fps
    num_frames = min(len(src_trajectory), len(tgt_trajectory))

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.15, 0.0, 0.45]
        viewer.cam.distance = 2.6
        viewer.cam.azimuth = 180
        viewer.cam.elevation = -20

        while viewer.is_running():
            for i in range(num_frames):
                if not viewer.is_running():
                    break
                step_start = time.time()
                data.qpos[src_qpos_idx] = src_trajectory[i, : len(src_qpos_idx)]
                data.qpos[tgt_qpos_idx] = tgt_trajectory[i, : len(tgt_qpos_idx)]
                mujoco.mj_fwdPosition(model, data)
                viewer.sync()

                elapsed = time.time() - step_start
                if elapsed < dt:
                    time.sleep(dt - elapsed)
            time.sleep(0.5)
def render_side_by_side_video(
    src_spec: RobotSpec,
    tgt_spec: RobotSpec,
    src_trajectory: np.ndarray,
    tgt_trajectory: np.ndarray,
    output_mp4: str = "rosetta_demo.mp4",
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
) -> str:
    """Renders a clean HD side-by-side MP4 video directly from MuJoCo (no screen recorder needed)."""
    import imageio.v2 as imageio

    model, data = _build_side_by_side_scene(src_spec, tgt_spec)
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height

    src_qpos_idx = get_joint_qpos_indices(model, [f"src_{j}" for j in src_spec.joint_names])
    tgt_qpos_idx = get_joint_qpos_indices(model, [f"tgt_{j}" for j in tgt_spec.joint_names])

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.10, 0.0, 0.42]
    cam.distance = 2.45
    cam.azimuth = 180
    cam.elevation = -18

    renderer = mujoco.Renderer(model, height=height, width=width)
    frames = []
    num_frames = min(len(src_trajectory), len(tgt_trajectory))

    # Loop trajectory twice so the clip is ~8 seconds of smooth motion
    for _ in range(2):
        for i in range(num_frames):
            data.qpos[src_qpos_idx] = src_trajectory[i, : len(src_qpos_idx)]
            data.qpos[tgt_qpos_idx] = tgt_trajectory[i, : len(tgt_qpos_idx)]
            mujoco.mj_fwdPosition(model, data)
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render())

    renderer.close()
    imageio.mimsave(output_mp4, frames, fps=fps)
    return output_mp4

def render_dataset_camera_views(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
    img_size: int = 224,
) -> tuple[list[bytes], list[bytes]]:
    """Renders synced overhead & side camera PNG bytes for VLA model training."""
    import io
    import imageio.v2 as imageio

    model.vis.global_.offwidth = max(model.vis.global_.offwidth, img_size)
    model.vis.global_.offheight = max(model.vis.global_.offheight, img_size)

    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    renderer = mujoco.Renderer(model, height=img_size, width=img_size)

    # Camera 1: Overhead workspace view
    cam_top = mujoco.MjvCamera()
    cam_top.lookat[:] = [0.25, 0.0, 0.25]
    cam_top.distance = spec.workspace_radius * 1.8
    cam_top.azimuth = 180
    cam_top.elevation = -65

    # Camera 2: Angled side view
    cam_side = mujoco.MjvCamera()
    cam_side.lookat[:] = [0.25, 0.0, 0.30]
    cam_side.distance = spec.workspace_radius * 1.7
    cam_side.azimuth = 135
    cam_side.elevation = -25

    top_pngs = []
    side_pngs = []

    for q in joint_trajectory:
        data.qpos[qpos_idx] = q[: len(qpos_idx)]
        mujoco.mj_fwdPosition(model, data)

        # Render Top View
        renderer.update_scene(data, camera=cam_top)
        buf_top = io.BytesIO()
        imageio.imwrite(buf_top, renderer.render(), format="png")
        top_pngs.append(buf_top.getvalue())

        # Render Side View
        renderer.update_scene(data, camera=cam_side)
        buf_side = io.BytesIO()
        imageio.imwrite(buf_side, renderer.render(), format="png")
        side_pngs.append(buf_side.getvalue())

    renderer.close()
    return top_pngs, side_pngs