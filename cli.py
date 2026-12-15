from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table
from rosetta.adapters import SUPPORTED_ROBOTS, load_robot_model
from rosetta.autonomy import run_closed_loop_autonomous_episode
from rosetta.pipeline import (
    generate_sample_source_dataset,
    run_translation_pipeline,
    run_video_to_robot_pipeline,
)
from rosetta.policy import train_and_evaluate_autonomous_policy
from rosetta.verifier import launch_side_by_side_replay, render_side_by_side_video

app = typer.Typer(help="RosettaBot v1.2: Autonomous Cross-Embodiment & Human-Video Robot Engine")
console = Console()

@app.command()
def list_robots():
    """Lists all built-in supported robot hardware models."""
    table = Table(title="Supported Built-In Robots")
    table.add_column("Robot Key", style="cyan")
    table.add_column("DOF", justify="center")
    table.add_column("End-Effector Body", style="green")
    table.add_column("Reach (m)", justify="right")

    for key, spec in SUPPORTED_ROBOTS.items():
        table.add_row(key, str(len(spec.joint_names)), spec.ee_body_name, f"{spec.workspace_radius:.3f}")
    console.print(table)

@app.command()
def init_demo(
    output: Path = typer.Option(Path("data/franka_demo.parquet"), help="Output path for sample dataset"),
    episodes: int = typer.Option(5, help="Number of demo episodes to generate"),
):
    """Generates a sample Franka Panda dataset for immediate local testing."""
    path = generate_sample_source_dataset(output, num_episodes=episodes)
    console.print(f"[bold green]Generated demo dataset:[/bold green] {path} ({episodes} episodes)")

@app.command()
def translate(
    input_uri: str = typer.Option(..., "--input", "-i", help="Local .parquet file or hf://dataset_id"),
    source_robot: str = typer.Option("franka_panda", "--source", "-s", help="Source robot key"),
    target_robot: str = typer.Option("ur5e", "--target", "-t", help="Target robot key"),
    output_dir: Path = typer.Option(Path("output"), "--output", "-o", help="Output directory"),
    custom_target_xml: Optional[Path] = typer.Option(None, "--custom-target-xml", help="Custom .urdf or .xml file"),
    custom_ee_body: Optional[str] = typer.Option(None, "--custom-ee-body", help="End-effector body name in XML/URDF"),
    max_episodes: Optional[int] = typer.Option(None, "--max-episodes", help="Limit number of episodes processed"),
    render_cameras: bool = typer.Option(False, "--render-cameras", help="Render synced top & side camera PNGs into dataset"),
    visualize: bool = typer.Option(False, "--visualize", "-v", help="Launch side-by-side 3D twin replay"),
    save_video: Optional[Path] = typer.Option(None, "--save-video", help="Export HD side-by-side MP4 video"),
):
    """Translates robot trajectories across hardware embodiments with full physics verification."""
    target_label = custom_target_xml.stem if custom_target_xml else target_robot
    console.print(f"[bold cyan]Translating[/bold cyan] {source_robot} -> {target_label}...")

    summary, sample_pair = run_translation_pipeline(
        input_uri=input_uri,
        source_robot=source_robot,
        target_robot=target_robot,
        output_dir=output_dir,
        custom_target_xml=custom_target_xml,
        custom_ee_body=custom_ee_body,
        max_episodes=max_episodes,
        render_cameras=render_cameras,
    )

    table = Table(title=f"RosettaBot Physics Audit ({source_robot} -> {target_label})")
    table.add_column("Ep", justify="center")
    table.add_column("Pos Err (mm)", justify="right")
    table.add_column("Rot Err (deg)", justify="right")
    table.add_column("Peak Vel (rad/s)", justify="right")
    table.add_column("Collisions", justify="center")
    table.add_column("Status", justify="center")

    for ep in summary["episodes"]:
        reasons = "; ".join(ep["failure_reasons"])
        status = "[green]PASS[/green]" if ep["passed"] else f"[red]FAIL ({reasons})[/red]"
        table.add_row(
            str(ep["episode_index"]),
            str(ep["mean_pos_error_mm"]),
            str(ep["mean_rot_error_deg"]),
            str(ep["peak_joint_vel_rad_s"]),
            str(ep["self_collisions"]),
            status,
        )

    console.print(table)
    verified = summary["verified_episodes"]
    total = summary["total_episodes"]
    pct = summary["yield_percent"]
    console.print(f"[bold green]Yield:[/bold green] {verified}/{total} ({pct}%) verified.")

    if summary["output_dataset"]:
        out_ds = summary["output_dataset"]
        console.print(f"[bold]Saved dataset:[/bold] [underline]{out_ds}[/underline]")

    if sample_pair is not None and (visualize or save_video is not None):
        _, _, src_spec = load_robot_model(source_robot)
        _, _, tgt_spec = load_robot_model(
            target_robot, custom_xml=custom_target_xml, custom_ee_body=custom_ee_body
        )
        src_traj, tgt_traj = sample_pair

        if save_video is not None:
            out_vid = render_side_by_side_video(src_spec, tgt_spec, src_traj, tgt_traj, str(save_video))
            console.print(f"[bold green]Video saved:[/bold green] {out_vid}")

        if visualize:
            launch_side_by_side_replay(src_spec, tgt_spec, src_traj, tgt_traj)

@app.command()
def from_video(
    video: Path = typer.Option(..., "--video", "-v", help="Path to human hand MP4 video"),
    target_robot: str = typer.Option("ur5e", "--target", "-t", help="Target robot key"),
    output_dir: Path = typer.Option(Path("output/video_run"), "--output", "-o", help="Output directory"),
    render_cameras: bool = typer.Option(False, "--render-cameras", help="Render synced robot camera views"),
    visualize: bool = typer.Option(False, "--visualize", help="Replay generated robot trajectory in 3D"),
):
    """Converts a human hand video (MP4) directly into a verified robot training dataset."""
    console.print(f"[bold cyan]Extracting 3D hand motion from[/bold cyan] {video} -> {target_robot}...")
    summary, tgt_traj = run_video_to_robot_pipeline(
        video_path=video,
        target_robot=target_robot,
        output_dir=output_dir,
        render_cameras=render_cameras,
    )

    ep = summary["episodes"][0]
    reasons = "; ".join(ep["failure_reasons"])
    status = "[green]PASS[/green]" if ep["passed"] else f"[red]FAIL ({reasons})[/red]"
    frames = summary["total_frames"]
    err = ep["mean_pos_error_mm"]
    console.print(f"Frames: {frames} | Pos Err: {err}mm | Status: {status}")

    if summary["output_dataset"]:
        out_ds = summary["output_dataset"]
        console.print(f"[bold green]Saved robot dataset:[/bold green] {out_ds}")

    if visualize and tgt_traj is not None:
        _, _, tgt_spec = load_robot_model(target_robot)
        launch_side_by_side_replay(tgt_spec, tgt_spec, tgt_traj, tgt_traj)

@app.command()
def autonomous_demo(
    target_robot: str = typer.Option("ur5e", "--target", "-t", help="Target robot key"),
    custom_target_xml: Optional[Path] = typer.Option(None, "--custom-target-xml", help="Custom .urdf or .xml robot file"),
    custom_ee_body: Optional[str] = typer.Option(None, "--custom-ee-body", help="End-effector link/body name"),
    seed: int = typer.Option(42, "--seed", help="Random seed for object & goal placement"),
    save_video: Optional[Path] = typer.Option(Path("autonomous_run.mp4"), "--save-video", help="Save closed-loop rollout MP4"),
):
    """Runs a closed-loop dynamic physics pick-and-place rollout with randomized objects & obstacle avoidance."""
    target_label = custom_target_xml.stem if custom_target_xml else target_robot
    console.print(f"[bold cyan]Running Closed-Loop Autonomous Task[/bold cyan] on {target_label} (seed={seed})...")
    result = run_closed_loop_autonomous_episode(
        target_robot=target_robot,
        custom_xml=custom_target_xml,
        custom_ee_body=custom_ee_body,
        seed=seed,
        save_video=str(save_video) if save_video else None,
    )
    status = "[bold green]SUCCESS[/bold green]" if result["task_success"] else "[bold red]FAILED[/bold red]"
    start_xy = result["cube_start_xy"]
    goal_xy = result["goal_target_xy"]
    lift = result["max_lift_height_mm"]
    err = result["final_goal_error_mm"]
    console.print(f"Object Start: {start_xy} -> Goal: {goal_xy} | Max Lift: {lift}mm | Goal Err: {err}mm | {status}")

    if result["video_path"]:
        vid_path = result["video_path"]
        console.print(f"[bold green]Saved closed-loop rollout video:[/bold green] {vid_path}")

@app.command()
def train_policy(
    target_robot: str = typer.Option("ur5e", "--target", "-t", help="Target robot key"),
    train_episodes: int = typer.Option(12, "--episodes", help="Number of training episodes"),
    eval_trials: int = typer.Option(3, "--trials", help="Number of unseen autonomous evaluation trials"),
    save_video: Optional[Path] = typer.Option(Path("policy_eval.mp4"), "--save-video", help="Save autonomous AI rollout video"),
):
    """Trains a Goal-Conditioned Imitation Policy & deploys it autonomously on unseen object positions."""
    console.print(f"[bold cyan]Training Neural Policy[/bold cyan] on {target_robot} ({train_episodes} episodes)...")
    report = train_and_evaluate_autonomous_policy(
        target_robot=target_robot,
        num_train_episodes=train_episodes,
        num_eval_trials=eval_trials,
        save_eval_video=str(save_video) if save_video else None,
    )
    mse = report["train_mse"]
    rate = report["autonomous_success_rate_percent"]
    console.print(f"[bold green]Training MSE:[/bold green] {mse} | [bold green]Autonomous AI Success Rate:[/bold green] {rate}%")

    for t in report["trials"]:
        tag = "[green]PASS[/green]" if t["success"] else "[red]FAIL[/red]"
        console.print(f"  Trial {t['trial']}: Max Lift {t['max_lift_mm']}mm | Goal Err {t['goal_error_mm']}mm | {tag}")

    if report["eval_video"]:
        vid = report["eval_video"]


        console.print(f"[bold green]Saved autonomous AI rollout video:[/bold green] {vid}")
app()