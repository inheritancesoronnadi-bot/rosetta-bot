import os
from pathlib import Path
import shutil
import tempfile
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from rosetta.adapters import SUPPORTED_ROBOTS
from rosetta.pipeline import run_translation_pipeline, run_video_to_robot_pipeline

app = FastAPI(
    title="RosettaBot Cloud API",
    description="Cross-Embodiment 6-DOF Robot & Human-Video Trajectory Translation API",
    version="1.1.0",
)

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check():
    return {"status": "online", "version": "1.1.0", "supported_robots": list(SUPPORTED_ROBOTS.keys())}

@app.get("/v1/robots")
def list_supported_robots():
    """Returns all built-in supported robot hardware specifications."""
    return {
        key: {
            "dof": len(spec.joint_names),
            "ee_body": spec.ee_body_name,
            "workspace_radius_m": spec.workspace_radius,
        }
        for key, spec in SUPPORTED_ROBOTS.items()
    }

@app.post("/v1/translate/parquet")
async def translate_parquet_endpoint(
    file: UploadFile = File(...),
    source_robot: str = Form("franka_panda"),
    target_robot: str = Form("ur5e"),
    render_cameras: bool = Form(False),
    max_episodes: Optional[int] = Form(None),
):
    """Accepts a .parquet robot dataset, translates to target robot, and returns verified Parquet."""
    work_dir = Path(tempfile.mkdtemp(prefix="rosetta_api_"))
    input_path = work_dir / (file.filename or "input.parquet")
    with input_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        summary, _ = run_translation_pipeline(
            input_uri=str(input_path),
            source_robot=source_robot,
            target_robot=target_robot,
            output_dir=work_dir / "out",
            max_episodes=max_episodes,
            render_cameras=render_cameras,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not summary["output_dataset"]:
        raise HTTPException(status_code=422, detail={"message": "0 episodes passed physics audit", "report": summary})

    return FileResponse(
        path=summary["output_dataset"],
        filename=f"{target_robot}_verified.parquet",
        media_type="application/octet-stream",
        headers={"X-Rosetta-Yield-Percent": str(summary["yield_percent"])},
    )

@app.post("/v1/translate/video")
async def translate_video_endpoint(
    video: UploadFile = File(...),
    target_robot: str = Form("ur5e"),
    render_cameras: bool = Form(False),
):
    """Accepts a human hand MP4 video and returns a physics-verified robot Parquet dataset."""
    work_dir = Path(tempfile.mkdtemp(prefix="rosetta_vid_"))
    video_path = work_dir / (video.filename or "hand.mp4")
    with video_path.open("wb") as buffer:
        shutil.copyfileobj(video.file, buffer)

    try:
        summary, _ = run_video_to_robot_pipeline(
            video_path=video_path,
            target_robot=target_robot,
            output_dir=work_dir / "out",
            render_cameras=render_cameras,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not summary["output_dataset"]:
        raise HTTPException(status_code=422, detail={"message": "Trajectory failed physics safety check", "report": summary})

    return FileResponse(
        path=summary["output_dataset"],
        filename=f"{target_robot}_from_video.parquet",
        media_type="application/octet-stream",
    )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port)