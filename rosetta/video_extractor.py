from pathlib import Path
import urllib.request
import numpy as np

_HOST = "storage" + ".googleapis.com"
MODEL_URL = f"https://{_HOST}/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_CACHE_PATH = Path("data/models/hand_landmarker.task")

def _ensure_hand_model() -> bytes:
    """Downloads Google's lightweight MediaPipe HandLandmarker model once and returns raw bytes."""
    if not MODEL_CACHE_PATH.exists() or MODEL_CACHE_PATH.stat().st_size < 100_000:
        MODEL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        if MODEL_CACHE_PATH.exists():
            MODEL_CACHE_PATH.unlink()
        urllib.request.urlretrieve(MODEL_URL, MODEL_CACHE_PATH)
    return MODEL_CACHE_PATH.read_bytes()

def extract_human_hand_trajectory(
    video_path: Path,
    workspace_scale_m: float = 0.25,
    pinch_threshold: float = 0.06,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Extracts smoothed 3D wrist displacement deltas (T, 3) and binary gripper pinch commands (T,)
    from a plain smartphone/webcam MP4 video with edge-safe smoothing.
    """
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    model_bytes = _ensure_hand_model()

    base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0:
        fps = 30.0

    raw_xyz = []
    pinch_states = []
    last_xyz = None
    last_pinch = 0.0
    frame_idx = 0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((frame_idx * 1000.0) / fps)
            frame_idx += 1

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                wrist = lm[0]
                thumb = lm[4]
                index = lm[8]

                # Use X and Y screen motion cleanly (clamp noisy monocular Z depth)
                pos = np.array([
                    np.clip(-wrist.z * 0.4, -0.15, 0.15),
                    (wrist.x - 0.5),
                    -(wrist.y - 0.5),
                ])

                pinch_dist = float(np.linalg.norm([
                    thumb.x - index.x,
                    thumb.y - index.y,
                    thumb.z - index.z,
                ]))
                is_closed = 1.0 if pinch_dist < pinch_threshold else 0.0

                if last_xyz is not None:
                    # Clamp any sudden detection glitch to max 0.03 units per frame
                    step = np.clip(pos - last_xyz, -0.03, 0.03)
                    pos = last_xyz + step

                last_xyz = pos
                last_pinch = is_closed

            if last_xyz is not None:
                raw_xyz.append(last_xyz.copy())
                pinch_states.append(last_pinch)

    cap.release()

    if len(raw_xyz) < 5:
        raise ValueError("No human hand detected clearly in the video.")

    xyz_arr = np.array(raw_xyz)

    # Edge-padded smoothing (prevents zero-padding spikes at start/end of video)
    if len(xyz_arr) >= 5:
        padded = np.pad(xyz_arr, ((2, 2), (0, 0)), mode="edge")
        kernel = np.ones(5) / 5.0
        for axis in range(3):
            xyz_arr[:, axis] = np.convolve(padded[:, axis], kernel, mode="valid")

    deltas = xyz_arr - xyz_arr[0]
    max_span = float(np.max(np.linalg.norm(deltas, axis=1)))
    if max_span > 1e-6:
        deltas = (deltas / max_span) * workspace_scale_m

    return deltas, np.array(pinch_states), float(fps)