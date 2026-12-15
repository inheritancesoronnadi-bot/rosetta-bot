import io
from pathlib import Path
import time
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image
from rosetta.adapters import SUPPORTED_ROBOTS, load_robot_model
from rosetta.autonomy import run_closed_loop_autonomous_episode
from rosetta.pipeline import (
    generate_sample_source_dataset,
    run_translation_pipeline,
    run_video_to_robot_pipeline,
)
from rosetta.policy import train_and_evaluate_autonomous_policy
from rosetta.verifier import render_side_by_side_video

ROBOT_CHOICES = list(SUPPORTED_ROBOTS.keys())
EXPORT_ROOT = Path("output/studio_exports")
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

def _new_run_dir(prefix: str) -> Path:
    run_dir = EXPORT_ROOT / f"{prefix}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir

def get_robot_badge(robot_key: str) -> str:
    spec = SUPPORTED_ROBOTS[robot_key]
    return f"**{spec.name.upper()}** | **DOF:** `{len(spec.joint_names)}` | **EE Link:** `{spec.ee_body_name}` | **Max Reach:** `{spec.workspace_radius:.2f}m`"

def _create_synthetic_hand_mp4(out_path: Path) -> Path:
    import cv2
    w, h, fps, frames = 480, 360, 30, 90
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(frames):
        t = (i / frames) * 2 * np.pi
        frame = np.full((h, w, 3), 24, dtype=np.uint8)
        cx = int(240 + 90 * np.sin(t))
        cy = int(180 - 60 * np.cos(t))
        pinch_gap = 8 if np.sin(t) > 0 else 32
        cv2.circle(frame, (cx, cy + 40), 22, (180, 140, 110), -1)
        cv2.circle(frame, (cx - pinch_gap, cy - 20), 12, (220, 180, 150), -1)
        cv2.circle(frame, (cx + pinch_gap, cy - 20), 12, (220, 180, 150), -1)
        cv2.putText(frame, "Synthetic Hand Demo", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 230, 160), 2)
        writer.write(frame)
    writer.release()
    return out_path

def ui_cross_embodiment(source_robot: str, target_robot: str, custom_urdf, render_cams: bool):
    work_dir = _new_run_dir("translate")
    demo_parquet = work_dir / "source_demo.parquet"
    generate_sample_source_dataset(demo_parquet, num_episodes=2, source_robot=source_robot)

    custom_path = None
    if custom_urdf is not None:
        custom_path = Path(custom_urdf.name if hasattr(custom_urdf, "name") else str(custom_urdf))

    summary, sample_pair = run_translation_pipeline(
        input_uri=str(demo_parquet),
        source_robot=source_robot,
        target_robot=target_robot,
        output_dir=work_dir,
        custom_target_xml=custom_path,
        render_cameras=render_cams,
    )

    video_out = None
    if sample_pair is not None:
        _, _, src_spec = load_robot_model(source_robot)
        _, _, tgt_spec = load_robot_model(target_robot, custom_xml=custom_path)
        video_path = work_dir / "twin_replay.mp4"
        render_side_by_side_video(src_spec, tgt_spec, sample_pair[0], sample_pair[1], str(video_path))
        video_out = str(video_path.resolve())

    audit_df = pd.DataFrame(summary["episodes"])
    status_msg = f"Verified Yield: {summary['verified_episodes']}/{summary['total_episodes']} ({summary['yield_percent']}%)"
    parquet_file = str(Path(summary["output_dataset"]).resolve()) if summary["output_dataset"] else None
    return video_out, status_msg, audit_df, parquet_file

def ui_autonomous_task(target_robot: str, seed: int):
    work_dir = _new_run_dir("autonomy")
    vid_path = work_dir / "autonomous.mp4"
    res = run_closed_loop_autonomous_episode(
        target_robot=target_robot,
        seed=int(seed),
        save_video=str(vid_path),
    )
    status = "SUCCESS" if res["task_success"] else "FAILED"
    summary_text = (
        f"Status: {status} | Max Lift: {res['max_lift_height_mm']}mm | "
        f"Goal Error: {res['final_goal_error_mm']}mm | Start: {res['cube_start_xy']} -> Goal: {res['goal_target_xy']}"
    )
    return str(vid_path.resolve()), summary_text

def ui_train_policy(target_robot: str, train_eps: int):
    work_dir = _new_run_dir("policy")
    vid_path = work_dir / "policy_rollout.mp4"
    rep = train_and_evaluate_autonomous_policy(
        target_robot=target_robot,
        num_train_episodes=int(train_eps),
        num_eval_trials=3,
        save_eval_video=str(vid_path),
    )
    trials_df = pd.DataFrame(rep["trials"])
    header = (
        f"Autonomous AI Success Rate: {rep['autonomous_success_rate_percent']}% | "
        f"Training MSE: {rep['train_mse']}"
    )
    return str(vid_path.resolve()), header, trials_df

def ui_human_video(video_file, target_robot: str, render_cams: bool):
    work_dir = _new_run_dir("human_vid")
    if video_file is None:
        vid_path = _create_synthetic_hand_mp4(work_dir / "sample_hand.mp4")
    else:
        vid_path = Path(video_file)

    summary, _ = run_video_to_robot_pipeline(
        video_path=vid_path,
        target_robot=target_robot,
        output_dir=work_dir,
        render_cameras=render_cams,
    )
    ep = summary["episodes"][0]
    status = "PASS" if ep["passed"] else f"FAIL ({'; '.join(ep['failure_reasons'])})"
    msg = f"Frames Tracked: {summary['total_frames']} | Mean Pos Error: {ep['mean_pos_error_mm']}mm | Audit: {status}"
    parquet_file = str(Path(summary["output_dataset"]).resolve()) if summary["output_dataset"] else None
    return msg, parquet_file

def ui_inspect_parquet(parquet_file):
    if parquet_file is None:
        return "Upload any exported .parquet file above to inspect its tensors and camera views.", None, None
    pq_path = parquet_file.name if hasattr(parquet_file, "name") else str(parquet_file)
    df = pd.read_parquet(pq_path)
    info = (
        f"Total Frames: {len(df)} | Episodes: {df['episode_index'].nunique() if 'episode_index' in df else 1} | "
        f"Columns: {list(df.columns)}"
    )
    preview_cols = [c for c in df.columns if "images" not in c]
    sample_img = None
    if "observation.images.top" in df.columns and df["observation.images.top"].iloc[0] is not None:
        img_bytes = df["observation.images.top"].iloc[0]
        if isinstance(img_bytes, dict) and "bytes" in img_bytes:
            img_bytes = img_bytes["bytes"]
        sample_img = Image.open(io.BytesIO(img_bytes))
    return info, df[preview_cols].head(12), sample_img

theme = gr.themes.Base(primary_hue="emerald", neutral_hue="slate").set(
    body_background_fill="*neutral_950",
    body_background_fill_dark="*neutral_950",
    block_background_fill="*neutral_900",
    block_background_fill_dark="*neutral_900",
)

with gr.Blocks(title="RosettaBot Autonomous Studio", theme=theme) as demo:
    gr.Markdown(
        "# RosettaBot v1.2 — Cross-Embodiment & Autonomous Physical AI Studio\n"
        "**Compile manipulation trajectories across 7 robot arms, execute closed-loop dynamic physics tasks, train goal-conditioned imitation policies, and convert smartphone videos into verified multimodal datasets.**"
    )

    with gr.Tab("1. Cross-Embodiment Compiler"):
        with gr.Row():
            src_dd = gr.Dropdown(ROBOT_CHOICES, value="franka_panda", label="Source Robot Hardware")
            tgt_dd = gr.Dropdown(ROBOT_CHOICES, value="ur5e", label="Target Robot Hardware")
            urdf_file = gr.File(label="Optional Custom Target (.urdf / .xml)")
            cam_chk = gr.Checkbox(label="Render Synced VLA Cameras", value=False)
        with gr.Row():
            src_badge = gr.Markdown(get_robot_badge("franka_panda"))
            tgt_badge = gr.Markdown(get_robot_badge("ur5e"))
        src_dd.change(get_robot_badge, inputs=[src_dd], outputs=[src_badge])
        tgt_dd.change(get_robot_badge, inputs=[tgt_dd], outputs=[tgt_badge])

        run_trans_btn = gr.Button("Compile & Audit in MuJoCo Physics", variant="primary")
        trans_status = gr.Textbox(label="Physics Verification Summary")
        with gr.Row():
            trans_vid = gr.Video(label="Side-by-Side 3D Digital Twin")
            trans_table = gr.Dataframe(label="Episode Audit Metrics")
        trans_dl = gr.File(label="Download Verified LeRobot Parquet Dataset")
        run_trans_btn.click(
            ui_cross_embodiment,
            inputs=[src_dd, tgt_dd, urdf_file, cam_chk],
            outputs=[trans_vid, trans_status, trans_table, trans_dl],
        )

    with gr.Tab("2. Closed-Loop Autonomy & Policy Lab"):
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Dynamic Obstacle-Aware Task Planner")
                auto_robot = gr.Dropdown(ROBOT_CHOICES, value="ur5e", label="Target Robot")
                auto_seed = gr.Number(value=42, label="Randomized Scene Seed")
                auto_btn = gr.Button("Execute Closed-Loop Pick & Place", variant="primary")
                auto_out_txt = gr.Textbox(label="Closed-Loop Physics Result")
                auto_vid = gr.Video(label="Dynamic Physics Rollout")
                auto_btn.click(ui_autonomous_task, inputs=[auto_robot, auto_seed], outputs=[auto_vid, auto_out_txt])

            with gr.Column():
                gr.Markdown("### Goal-Conditioned Imitation Policy Trainer")
                pol_robot = gr.Dropdown(ROBOT_CHOICES, value="ur5e", label="Target Robot")
                pol_eps = gr.Slider(10, 50, value=35, step=5, label="Training Demonstrations")
                pol_btn = gr.Button("Train Policy & Evaluate on Unseen Poses", variant="primary")
                pol_out_txt = gr.Textbox(label="Autonomous Benchmark Score")
                pol_vid = gr.Video(label="Unseen Trial AI Rollout")
                pol_table = gr.Dataframe(label="Unseen Trial Breakdown")
                pol_btn.click(ui_train_policy, inputs=[pol_robot, pol_eps], outputs=[pol_vid, pol_out_txt, pol_table])

    with gr.Tab("3. Human-Video-to-Robot Pipeline"):
        with gr.Row():
            vid_in = gr.Video(label="Upload Hand MP4 (or leave blank to run built-in sample)")
            with gr.Column():
                vid_robot = gr.Dropdown(ROBOT_CHOICES, value="ur5e", label="Target Robot")
                vid_cams = gr.Checkbox(label="Render Synced Top & Side Camera Views", value=True)
                vid_btn = gr.Button("Extract 3D Hand Motion & Export Dataset", variant="primary")
                vid_status = gr.Textbox(label="Extraction & Physics Audit")
                vid_dl = gr.File(label="Download Multimodal Parquet Dataset")
        vid_btn.click(ui_human_video, inputs=[vid_in, vid_robot, vid_cams], outputs=[vid_status, vid_dl])

    with gr.Tab("4. Parquet Dataset Inspector"):
        pq_in = gr.File(label="Upload Any Exported .parquet File to Inspect")
        pq_btn = gr.Button("Inspect Dataset & Camera Frames", variant="primary")
        pq_summary = gr.Textbox(label="Dataset Schema & Tensor Summary")
        with gr.Row():
            pq_df = gr.Dataframe(label="First 12 Trajectory Frames")
            pq_img = gr.Image(label="Decoded Overhead Camera Frame (if rendered)")
        pq_btn.click(ui_inspect_parquet, inputs=[pq_in], outputs=[pq_summary, pq_df, pq_img])

demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, allowed_paths=[str(EXPORT_ROOT.resolve())])