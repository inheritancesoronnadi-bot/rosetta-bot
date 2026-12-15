from typing import List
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

def get_joint_dof_indices(model: mujoco.MjModel, joint_names: List[str]) -> np.ndarray:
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
        indices.append(model.jnt_dofadr[j_id])
    return np.array(indices, dtype=int)

def get_home_ee_pos(model: mujoco.MjModel, data: mujoco.MjData, spec: RobotSpec) -> np.ndarray:
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    mujoco.mj_resetData(model, data)
    data.qpos[qpos_idx] = np.array(spec.home_qpos[: len(qpos_idx)])
    mujoco.mj_fwdPosition(model, data)
    return data.xpos[ee_id].copy()

def extract_ee_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    joint_trajectory: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)
    steps = len(joint_trajectory)
    ee_positions = np.zeros((steps, 3))
    ee_rotations = np.zeros((steps, 3, 3))

    for t in range(steps):
        data.qpos[qpos_idx] = joint_trajectory[t]
        mujoco.mj_fwdPosition(model, data)
        ee_positions[t] = data.xpos[ee_id].copy()
        ee_rotations[t] = data.xmat[ee_id].reshape(3, 3).copy()

    return ee_positions, ee_rotations

def retarget_workspace_positions(
    src_positions: np.ndarray,
    src_home_pos: np.ndarray,
    tgt_home_pos: np.ndarray,
    src_radius: float,
    tgt_radius: float,
) -> np.ndarray:
    scale = min(tgt_radius / max(src_radius, 1e-6), 1.05)
    deltas = (src_positions - src_home_pos) * scale
    return tgt_home_pos + deltas

def solve_6dof_ik_trajectory(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    spec: RobotSpec,
    target_positions: np.ndarray,
    target_rotations: np.ndarray,
    max_iters: int = 80,
    tol: float = 1e-3,
    damping: float = 1e-2,
    rot_weight: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qpos_idx = get_joint_qpos_indices(model, spec.joint_names)
    dof_idx = get_joint_dof_indices(model, spec.joint_names)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec.ee_body_name)

    n_dof = len(qpos_idx)
    q_min = np.array([model.jnt_range[model.jnt_dofadr[d], 0] if model.jnt_limited[model.jnt_dofadr[d]] else -np.pi for d in dof_idx])
    q_max = np.array([model.jnt_range[model.jnt_dofadr[d], 1] if model.jnt_limited[model.jnt_dofadr[d]] else np.pi for d in dof_idx])

    steps = len(target_positions)
    solved_q = np.zeros((steps, n_dof))
    pos_errors = np.zeros(steps)
    rot_errors = np.zeros(steps)

    mujoco.mj_resetData(model, data)
    q_curr = np.clip(np.array(spec.home_qpos[:n_dof], dtype=float), q_min, q_max)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for t in range(steps):
        p_des = target_positions[t]
        r_des = target_rotations[t]

        for _ in range(max_iters):
            data.qpos[qpos_idx] = q_curr
            mujoco.mj_fwdPosition(model, data)

            p_cur = data.xpos[ee_id]
            r_cur = data.xmat[ee_id].reshape(3, 3)

            err_p = p_des - p_cur
            r_err_mat = r_des @ r_cur.T
            err_r = 0.5 * np.array([
                r_err_mat[2, 1] - r_err_mat[1, 2],
                r_err_mat[0, 2] - r_err_mat[2, 0],
                r_err_mat[1, 0] - r_err_mat[0, 1],
            ])

            if np.linalg.norm(err_p) < tol and np.linalg.norm(err_r) < tol * 2:
                break

            mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)
            J = np.vstack([jacp[:, dof_idx], rot_weight * jacr[:, dof_idx]])
            err = np.concatenate([err_p, rot_weight * err_r])

            dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(6), err)
            q_curr = np.clip(q_curr + np.clip(dq, -0.25, 0.25), q_min, q_max)

        data.qpos[qpos_idx] = q_curr
        mujoco.mj_fwdPosition(model, data)
        solved_q[t] = q_curr
        pos_errors[t] = float(np.linalg.norm(target_positions[t] - data.xpos[ee_id]))
        r_cur = data.xmat[ee_id].reshape(3, 3)
        trace_val = np.clip((np.trace(target_rotations[t] @ r_cur.T) - 1.0) * 0.5, -1.0, 1.0)
        rot_errors[t] = float(np.degrees(np.arccos(trace_val)))

    return solved_q, pos_errors, rot_errors
