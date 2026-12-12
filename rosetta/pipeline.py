from pathlib import Path
import json
from typing import Optional
import numpy as np
import pandas as pd
from rosetta.adapters import load_robot_model
from rosetta.kinematics import (
    extract_ee_trajectory,
    get_home_ee_pos,
    retarget_workspace_positions,
    solve_6dof_ik_trajectory,
)
from rosetta.loaders import load_source_dataframe
from rosetta.verifier import render_dataset_camera_views, verify_trajectory_physics
from rosetta.video_extractor import extract_human_hand_trajectory

def generate_sample_source_dataset(output_path: Path, num_episodes: int = 5, steps: int = 120) -> Path:
    """Generates a realistic multi-episode Franka Panda pick-and-place Parquet dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = []

    for ep in range(num_episodes):
        t = np.linspace(0, 2 * np.pi, steps)
        phase = ep * 0.12
        q = np.column_stack([
            0.35 * np.sin(t + phase),
            -0.785 + 0.20 * np.cos(t),
            0.12 * np.sin(t),
            -2.356 + 0.25 * np.sin(t),
            0.05 * np.cos(t),
            1.571 + 0.20 * np.cos(t),
            0.785 * np.ones_like(t),
        ])
        gripper = (np.sin(t) > 0).astype(float)

        for step_idx in range(steps):
            records.append({
                "episode_index": ep,
                "frame_index": step_idx,
                "timestamp": round(step_idx / 30.0, 4),
                "observation.state": q[step_idx].tolist(),
                "action.gripper": float(gripper[step_idx]),
            })

    df = pd.DataFrame(records)
    df.to_parquet(output_path, index=False)
    return output_path

def run_translation_pipeline(
    input_uri: str,
    source_robot: str,
    target_robot: str,
    output_dir: Path,
    custom_target_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    max_episodes: Optional[int] = None,
    render_cameras: bool = False,
) -> tuple[dict, Optional[tuple[np.ndarray, np.ndarray]]]:
    """Executes Cross-Embodiment 6-DOF Translation + Physics Verification + Parquet Export."""
    output_dir.mkdir(parents=True, exist_ok=True)

    src_model, src_data, src_spec = load_robot_model(source_robot)
    tgt_model, tgt_data, tgt_spec = load_robot_model(
        target_robot, custom_xml=custom_target_xml, custom_ee_body=custom_ee_body
    )

    src_home_pos = get_home_ee_pos(src_model, src_data, src_spec)
    tgt_home_pos = get_home_ee_pos(tgt_model, tgt_data, tgt_spec)

    df = load_source_dataframe(input_uri, max_episodes=max_episodes)

    translated_rows = []
    episode_reports = []
    sample_pair = None

    for ep_id, ep_df in df.groupby("episode_index"):
        src_q = np.vstack(ep_df["observation.state"].values)

        ee_pos, ee_rot = extract_ee_trajectory(src_model, src_data, src_spec, src_q)
        mapped_pos = retarget_workspace_positions(
            ee_pos,
            src_home_pos,
            tgt_home_pos,
            src_spec.workspace_radius,
            tgt_spec.workspace_radius,
        )
        tgt_q, pos_errors, rot_errors = solve_6dof_ik_trajectory(
            tgt_model, tgt_data, tgt_spec, mapped_pos, ee_rot
        )

        metrics = verify_trajectory_physics(
            tgt_model, tgt_data, tgt_spec, tgt_q, pos_errors, rot_errors
        )
        metrics["episode_index"] = int(ep_id)
        episode_reports.append(metrics)

        if metrics["passed"]:
            if sample_pair is None:
                sample_pair = (src_q, tgt_q)
            has_gripper = "action.gripper" in ep_df.columns
            gripper_vals = ep_df["action.gripper"].values if has_gripper else np.zeros(len(ep_df))

            if render_cameras:
                top_imgs, side_imgs = render_dataset_camera_views(
                    tgt_model, tgt_data, tgt_spec, tgt_q
                )
            else:
                top_imgs, side_imgs = [None] * len(ep_df), [None] * len(ep_df)

            for i in range(len(ep_df)):
                row_data = {
                    "episode_index": int(ep_id),
                    "frame_index": int(ep_df.iloc[i]["frame_index"]),
                    "timestamp": float(ep_df.iloc[i]["timestamp"]),
                    "observation.state": tgt_q[i].tolist(),
                    "action": tgt_q[i].tolist(),
                    "action.gripper": float(gripper_vals[i]),
                    "ee_target_xyz": mapped_pos[i].tolist(),
                }
                if render_cameras:
                    row_data["observation.images.top"] = top_imgs[i]
                    row_data["observation.images.side"] = side_imgs[i]

                translated_rows.append(row_data)

    out_name = tgt_spec.name
    out_parquet = output_dir / f"{out_name}_translated.parquet"
    if translated_rows:
        pd.DataFrame(translated_rows).to_parquet(out_parquet, index=False)

    passed_count = sum(1 for r in episode_reports if r["passed"])
    total_count = len(episode_reports)

    summary = {
        "source_robot": src_spec.name,
        "target_robot": tgt_spec.name,
        "total_episodes": total_count,
        "verified_episodes": passed_count,
        "yield_percent": round((passed_count / max(total_count, 1)) * 100, 1),
        "cameras_rendered": render_cameras,
        "output_dataset": str(out_parquet) if translated_rows else None,
        "episodes": episode_reports,
    }

    report_path = output_dir / "verification_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    return summary, sample_pair

def run_video_to_robot_pipeline(
    video_path: Path,
    target_robot: str,
    output_dir: Path,
    custom_target_xml: Optional[Path] = None,
    custom_ee_body: Optional[str] = None,
    render_cameras: bool = False,
) -> tuple[dict, Optional[np.ndarray]]:
    """Converts a human hand MP4 video directly into a physics-verified robot dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)

    tgt_model, tgt_data, tgt_spec = load_robot_model(
        target_robot, custom_xml=custom_target_xml, custom_ee_body=custom_ee_body
    )
    tgt_home_pos = get_home_ee_pos(tgt_model, tgt_data, tgt_spec)

    # Keep human hand motion cleanly within an 18cm safe radius around neutral home pose
    deltas, gripper_vals, fps = extract_human_hand_trajectory(
        video_path, workspace_scale_m=0.18
    )
    mapped_pos = tgt_home_pos + deltas

    identity_rots = np.repeat(np.eye(3)[None, :, :], len(mapped_pos), axis=0)

    tgt_q, pos_errors, rot_errors = solve_6dof_ik_trajectory(
        tgt_model, tgt_data, tgt_spec, mapped_pos, identity_rots
    )

    metrics = verify_trajectory_physics(
        tgt_model, tgt_data, tgt_spec, tgt_q, pos_errors, rot_errors, fps=fps
    )
    metrics["episode_index"] = 0

    out_parquet = output_dir / f"{tgt_spec.name}_from_video.parquet"
    if metrics["passed"]:
        if render_cameras:
            top_imgs, side_imgs = render_dataset_camera_views(tgt_model, tgt_data, tgt_spec, tgt_q)

        rows = []
        for i in range(len(tgt_q)):
            row = {
                "episode_index": 0,
                "frame_index": i,
                "timestamp": round(i / fps, 4),
                "observation.state": tgt_q[i].tolist(),
                "action": tgt_q[i].tolist(),
                "action.gripper": float(gripper_vals[i]),
                "ee_target_xyz": mapped_pos[i].tolist(),
            }
            if render_cameras:
                row["observation.images.top"] = top_imgs[i]
                row["observation.images.side"] = side_imgs[i]
            rows.append(row)

        pd.DataFrame(rows).to_parquet(out_parquet, index=False)

    summary = {
        "source_video": str(video_path),
        "target_robot": tgt_spec.name,
        "total_frames": len(tgt_q),
        "verified_episodes": 1 if metrics["passed"] else 0,
        "output_dataset": str(out_parquet) if metrics["passed"] else None,
        "episodes": [metrics],
    }
    (output_dir / "video_verification_report.json").write_text(json.dumps(summary, indent=2))
    return summary, (tgt_q if metrics["passed"] else None)