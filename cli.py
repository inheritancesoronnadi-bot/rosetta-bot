from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table
from rosetta.adapters import SUPPORTED_ROBOTS, load_robot_model
from rosetta.pipeline import (
    generate_sample_source_dataset,
    run_translation_pipeline,
    run_video_to_robot_pipeline,
)
from rosetta.verifier import launch_side_by_side_replay, render_side_by_side_video

app = typer.Typer(help="RosettaBot v1.1: Cross-Embodiment 6-DOF Robot & Human-Video Translator")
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
    console.print(f"[bold green]✓ Generated demo dataset:[/bold green] {path} ({episodes} episodes)")

@app.command()
def translate(
    input_uri: str = typer.Option(..., "--input", "-i", help="Local .parquet file or hf://dataset_id"),
    source_robot: str = typer.Option("franka_panda", "--source", "-s", help="Source robot key"),
    target_robot: str = typer.Option("ur5e", "--target", "-t", help="Target robot key"),
    output_dir: Path = typer.Option(Path("output"), "--output", "-o", help="Output directory"),
    custom_target_xml: Optional[Path] = typer.Option(None, "--custom-target-xml", help="Custom MJCF XML file"),
    custom_ee_body: Optional[str] = typer.Option(None, "--custom-ee-body", help="End-effector body name in XML"),
    max_episodes: Optional[int] = typer.Option(None, "--max-episodes", help="Limit number of episodes processed"),
    render_cameras: bool = typer.Option(False, "--render-cameras", help="Render synced top & side camera PNGs into dataset"),
    visualize: bool = typer.Option(False, "--visualize", "-v", help="Launch side-by-side 3D twin replay"),
    save_video: Optional[Path] = typer.Option(None, "--save-video", help="Export HD side-by-side MP4 video"),
):
    """Translates robot trajectories across hardware embodiments with full physics verification."""
    target_label = custom_target_xml.stem if custom_target_xml else target_robot
    console.print(f"[bold cyan]Translating[/bold cyan] {source_robot} ➔ {target_label}...")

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

    table = Table(title=f"RosettaBot Physics Audit ({source_robot} ➔ {target_label})")
    table.add_column("Ep", justify="center")
    table.add_column("Pos Err (mm)", justify="right")
    table.add_column("Rot Err (deg)", justify="right")
    table.add_column("Peak Vel (rad/s)", justify="right")
    table.add_column("Collisions", justify="center")
    table.add_column("Status", justify="center")

    for ep in summary["episodes"]:
        status = "[green]PASS[/green]" if ep["passed"] else f"[red]FAIL ({'; '.join(ep['failure_reasons'])})[/red]"
        table.add_row(
            str(ep["episode_index"]),
            str(ep["mean_pos_error_mm"]),
            str(ep["mean_rot_error_deg"]),
            str(ep["peak_joint_vel_rad_s"]),
            str(ep["self_collisions"]),
            status,
        )

    console.print(table)
    console.print(
        f"[bold green]Yield:[/bold green] {summary['verified_episodes']}/{summary['total_episodes']} "
        f"({summary['yield_percent']}%) verified."
    )
    if summary["output_dataset"]:
        console.print(f"[bold]Saved dataset:[/bold] [underline]{summary['output_dataset']}[/underline]")

    if sample_pair is not None and (visualize or save_video is not None):
        _, _, src_spec = load_robot_model(source_robot)
        _, _, tgt_spec = load_robot_model(
            target_robot, custom_xml=custom_target_xml, custom_ee_body=custom_ee_body
        )
        src_traj, tgt_traj = sample_pair

        if save_video is not None:
            console.print(f"[yellow]Rendering HD side-by-side video to {save_video}...[/yellow]")
            out_vid = render_side_by_side_video(src_spec, tgt_spec, src_traj, tgt_traj, str(save_video))
            console.print(f"[bold green]✓ Video saved:[/bold green] {out_vid}")

        if visualize:
            console.print("[yellow]Launching interactive 3D replay (close window to exit)...[/yellow]")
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
    console.print(f"[bold cyan]Extracting 3D hand motion from[/bold cyan] {video} ➔ {target_robot}...")
    summary, tgt_traj = run_video_to_robot_pipeline(
        video_path=video,
        target_robot=target_robot,
        output_dir=output_dir,
        render_cameras=render_cameras,
    )

    ep = summary["episodes"][0]
    status = "[green]PASS[/green]" if ep["passed"] else f"[red]FAIL ({'; '.join(ep['failure_reasons'])})[/red]"
    console.print(
        f"[bold]Frames:[/bold] {summary['total_frames']} | "
        f"[bold]Pos Err:[/bold] {ep['mean_pos_error_mm']}mm | "
        f"[bold]Status:[/bold] {status}"
    )
    if summary["output_dataset"]:
        console.print(f"[bold green]✓ Saved robot dataset:[/bold green] {summary['output_dataset']}")

    if visualize and tgt_traj is not None:
        _, _, tgt_spec = load_robot_model(target_robot)
        launch_side_by_side_replay(tgt_spec, tgt_spec, tgt_traj, tgt_traj)

if __name__ == "__main__":
    app()