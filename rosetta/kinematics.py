import numpy as np
import mujoco
from rosetta.adapters import RobotSpec

def get_joint_qpos_indices(model: mujoco.MjModel, joint_names: List[str]) -> np.ndarray:
    all_jnts = {
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j_id) or ""): j_id
        for j_id in range(model.njnt)
    }
    indices = []
    for name in joint_names:
        j_id = all_jnts.get(name, -1)
        if j_id == -1:
            matches = [jid for jname, jid in all_jnts.items() if jname.endswith("/" + name)]
            j_id = matches[0] if matches else -1
        if j_id == -1:
            raise ValueError(f"Joint '{name}' not found in MuJoCo model.")
        indices.append(model.jnt_qposadr[j_id])
    return np.array(indices, dtype=int)


def get_joint_dof_indices(model: mujoco.MjModel, joint_names: list[str]) -> list[int]:
    indices = []
    for name in joint_names:
        j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        indices.append(model.jnt_dofadr[j_id])
    return indices

def get_home_ee_pos(model: mujoco.MjModel, data: mujoco.MjData, spec: RobotSpec) -> np.ndarray:
    """Computes the 3D end-effector position when the robot is in its neutral home posture."""
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    mujoco.mj_resetData(model, data)
    if len(spec.home_qpos) == len(qpos_idx):
        data.qpos[qpos_idx] = np.array(spec.home_qpos)
    mujoco.mj_fwdPosition(model, data)
    return data.xpos[ee_id].copy()

def retarget_workspace_positions(
    src_positions: np.ndarray,
    src_home_pos: np.ndarray,
    tgt_home_pos: np.ndarray,
    source_radius: float,
    target_radius: float,
) -> np.ndarray:
    """Maps 3D motion relative to each robot's home posture so base mounts & axes never clash."""
    scale = target_radius / max(source_radius, 1e-6)
    deltas = (src_positions - src_home_pos) * scale
    return tgt_home_pos + deltas

def extract_ee_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward Kinematics: Extracts 3D positions (T, 3) and relative rotation matrices (T, 3, 3)."""
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    if ee_id == -1:
        raise ValueError(f"End-effector body '{spec.ee_body_name}' not found.")

    positions = []
    rot_matrices = []
    R_init_inv = None

    for i, q in enumerate(joint_trajectory):
        q_arm = q[: len(qpos_idx)]
        data.qpos[qpos_idx] = q_arm
        mujoco.mj_fwdPosition(model, data)
        pos = data.xpos[ee_id].copy()
        rot = data.xmat[ee_id].reshape(3, 3).copy()

        if i == 0:
            R_init_inv = rot.T
        rel_rot = rot @ R_init_inv

        positions.append(pos)
        rot_matrices.append(rel_rot)

    return np.array(positions), np.array(rot_matrices)

def _orientation_error(current_mat: np.ndarray, target_mat: np.ndarray) -> np.ndarray:
    """Computes 3D axis-angle rotation error vector between current and target orientation."""
    R_err = target_mat @ current_mat.T
    quat_err = np.zeros(4)
    mujoco.mju_mat2Quat(quat_err, R_err.flatten())
    vel_err = np.zeros(3)
    mujoco.mju_quat2Vel(vel_err, quat_err, 1.0)
    return vel_err

def _smooth_joint_trajectory(q_traj: np.ndarray) -> np.ndarray:
    """Applies a gentle 3-frame temporal smoothing pass to eliminate micro-jitter."""
    if len(q_traj) < 3:
        return q_traj
    smoothed = q_traj.copy()
    smoothed[1:-1] = 0.25 * q_traj[:-2] + 0.50 * q_traj[1:-1] + 0.25 * q_traj[2:]
    return smoothed

def solve_6dof_ik_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    target_positions: np.ndarray,
    target_rotations: np.ndarray,
    orientation_weight: float = 0.25,
    damping: float = 2.0e-2,
    max_iters: int = 80,
    tol: float = 5e-4,
    max_frame_delta: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adaptive 6-DOF / 5-DOF IK with servo-safe velocity clamping & temporal smoothing."""
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    dof_idx = get_joint_dof_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)

    effective_rot_weight = 0.01 if len(spec.joint_names) < 6 else orientation_weight

    mujoco.mj_resetData(model, data)
    if len(spec.home_qpos) == len(qpos_idx):
        data.qpos[qpos_idx] = np.array(spec.home_qpos)
    mujoco.mj_fwdPosition(model, data)

    R_home = data.xmat[ee_id].reshape(3, 3).copy()
    q_prev_frame = data.qpos[qpos_idx].copy()

    raw_qpos = []

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for frame_idx, (target_pos, rel_rot) in enumerate(zip(target_positions, target_rotations)):
        desired_rot = rel_rot @ R_home

        for _ in range(max_iters):
            mujoco.mj_fwdPosition(model, data)
            curr_pos = data.xpos[ee_id]
            curr_rot = data.xmat[ee_id].reshape(3, 3)

            err_pos = target_pos - curr_pos
            err_rot = _orientation_error(curr_rot, desired_rot) * effective_rot_weight
            err_6d = np.concatenate([err_pos, err_rot])

            if np.linalg.norm(err_pos) < tol:
                break

            mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)
            J = np.vstack([jacp[:, dof_idx], jacr[:, dof_idx] * effective_rot_weight])

            JJT = J @ J.T + (damping**2) * np.eye(6)
            dq = J.T @ np.linalg.solve(JJT, err_6d)

            dq = np.clip(dq, -0.20, 0.20)
            q_next = data.qpos[qpos_idx] + 0.70 * dq

            for i, j_name in enumerate(spec.joint_names):
                j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j_name)
                if model.jnt_limited[j_id]:
                    low, high = model.jnt_range[j_id]
                    q_next[i] = np.clip(q_next[i], low + 1e-3, high - 1e-3)

            data.qpos[qpos_idx] = q_next

        # Enforce servo-safe maximum joint jump between consecutive frames (after frame 0 alignment)
        q_solved = data.qpos[qpos_idx].copy()
        if frame_idx > 0:
            delta = np.clip(q_solved - q_prev_frame, -max_frame_delta, max_frame_delta)
            q_solved = q_prev_frame + delta

        data.qpos[qpos_idx] = q_solved
        q_prev_frame = q_solved.copy()
        raw_qpos.append(q_solved)

    solved_qpos = _smooth_joint_trajectory(np.array(raw_qpos))

    # Re-evaluate final smoothed tracking accuracy
    pos_errors = []
    rot_errors = []
    for q_final, target_pos, rel_rot in zip(solved_qpos, target_positions, target_rotations):
        data.qpos[qpos_idx] = q_final
        mujoco.mj_fwdPosition(model, data)
        pos_errors.append(float(np.linalg.norm(target_pos - data.xpos[ee_id])))
        rot_errors.append(float(np.linalg.norm(_orientation_error(data.xmat[ee_id].reshape(3, 3), rel_rot @ R_home))))

    return solved_qpos, np.array(pos_errors), np.array(rot_errors)