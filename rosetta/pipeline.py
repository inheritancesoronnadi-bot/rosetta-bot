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
from rosetta.verifier import verify_trajectory_physics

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

            for i in range(len(ep_df)):
                translated_rows.append({
                    "episode_index": int(ep_id),
                    "frame_index": int(ep_df.iloc[i]["frame_index"]),
                    "timestamp": float(ep_df.iloc[i]["timestamp"]),
                    "observation.state": tgt_q[i].tolist(),
                    "action": tgt_q[i].tolist(),
                    "action.gripper": float(gripper_vals[i]),
                    "ee_target_xyz": mapped_pos[i].tolist(),
                })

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
        "output_dataset": str(out_parquet) if translated_rows else None,
        "episodes": episode_reports,
    }

    report_path = output_dir / "verification_report.json"
    report_path.write_text(json.dumps(summary, indent=2))
    return summary, sample_pair